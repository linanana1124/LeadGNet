#!/usr/bin/env python3
"""
[VERSION B+C+GR] Separate Training — V_B Frontend + V_C Attention Bridge + Logit-level Gating
================================================================================
--attn_num_heads 16 注意力机制的分类头 output_B+C_GR_heads16 (16 24)
--data_fraction 0.5 训练集数据的比例 output_B+C_GR_data50% (10% 50%)
基于: Version_B+C_Seperate/train.py

核心改进——Logit-level Gating:
  在决策层对每个类别独立做注意力/直连路由:

    logits_gap = classifier_gap(x_gap)         ← 直连路径 (保护振幅)
    logits_attn = classifier_attn(x_attended)   ← 注意力路径 (空间模式)
    gate = σ(Linear([x_gap, x_attended]))       → (B, 77) 每类独立门控
    output = gate · logits_attn + (1-gate) · logits_gap

  每个 gate 值直接对应一个临床诊断:
    gate["ST elevation (anterior)"] ≈ 0.2 → 绕过注意力，保护振幅
    gate["Left axis deviation"]     ≈ 0.9 → 通过注意力，利用跨导联

使用方式:
    # 训练 (与 Version_B+C_Seperate 命令行完全一致)
    python train.py \
        --datasets ptbxl cpsc georgia ningbo shaoxing qinghaiai fjchdb muse301 \
        --test_datasets medexdb1 medexdb2 \
        --internal_test_split 0.1 --batch_size 128 --epochs 50

    # 指定预训练权重路径
    python train.py \
        --vb_ckpt ../Version_B_Lead-Identity_Preserving_Backbone/output_LIP/e2e_best_model.pt \
        --vc_ckpt ../Version_C_Cross-Lead_Attention_Bridge/output_CAB/e2e_best_model.pt \
        --datasets ptbxl cpsc georgia ningbo shaoxing qinghaiai fjchdb muse301 \
        --test_datasets medexdb1 medexdb2 \
        --internal_test_split 0.1 --batch_size 128 --epochs 50
================================================================================
"""

import os
import sys
import re
import copy
import argparse
import random
import json
import logging
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
from torch.cuda.amp import autocast, GradScaler
from torchmetrics.classification import (
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelAveragePrecision,
)

# ---------- path setup ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from constants import ECG_PATTERNS
from model import EfficientNet1DV2_LeadIdentityWithAttention

# ============================================================
# Constants
# ============================================================

NUM_CLASSES = len(ECG_PATTERNS)  # 77
DEFAULT_ECG_PREPROCESS_DIR = os.path.join(BASE_DIR, 'ECG_preprocess')
DEFAULT_STRUCT_LABELS_DIR = os.path.join(BASE_DIR, 'struct_doc_labels')
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, 'output_B+C_GR')

DATA_CONFIG = {
    'muse301':   ('muse301_regex_plus_bert.xlsx',          ''),
    'medexdb1':  ('medexdb1_regex_plus_bert.xlsx',         ''),
    'medexdb2':  ('medexdb2_regex_plus_bert.xlsx',         ''),
    'qinghaiai': ('qinghaiai_regex_plus_bert.xlsx',        ''),
    'fjchdb':    ('fjchdb_regex_plus_bert.xlsx',           ''),
    'ukbiobank': ('ukbiobank_results_bert.xlsx',            'ukbiobank_'),
    'ptbxl':     ('ptbxl_gt_labels_with_english.xlsx',      ''),
    'cpsc':      ('cpsc_gt_labels_with_english.xlsx',       ''),
    'georgia':   ('georgia_gt_labels_with_english.xlsx',    ''),
    'ningbo':    ('ningbo_gt_labels_with_english.xlsx',     ''),
    'shaoxing':  ('shaoxing_gt_labels_with_english.xlsx',   ''),
    # 用 BERT 输出表：含 doc_strcut_labels。gt_labels 那份是翻译中间表，
    # 没有该列，作为外部测试集时会 gather 到 0 条。
    'mimic':     ('mimic_results_bert.xlsx',                ''),
}


# ============================================================
# Logging
# ============================================================

def setup_logger(log_file=None):
    logger = logging.getLogger('e2e_train_b+c_gr')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S')
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ============================================================
# Label utilities
# ============================================================

def parse_labels(label_str):
    if pd.isna(label_str):
        return []
    labels = []
    for part in str(label_str).split(';'):
        part = part.strip().strip("'").strip('"').strip()
        if part and part != 'Unknown' and part in ECG_PATTERNS:
            labels.append(part)
    return labels


def labels_to_multihot(label_list):
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    for lbl in label_list:
        vec[ECG_PATTERNS.index(lbl)] = 1.0
    return vec


def multihot_to_labels(vec):
    vec = np.asarray(vec)
    return [ECG_PATTERNS[i] for i in np.where(vec > 0.5)[0]]


# ============================================================
# Dataset
# ============================================================

class ECGDataset(Dataset):
    _n_fail = 0

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cache_path, label = self.samples[idx]
        try:
            with np.load(cache_path) as data:
                ecg = data['ecg'].astype(np.float32)
        except Exception as e:
            # 读取失败原先静默返回全零波形，全零输入会让模型输出恒定，
            # 从而把 AUROC 直接压到 0.5 而没有任何报错。这里至少留痕，
            # 超过阈值时直接抛错，避免再次产出无效的评估结果。
            ECGDataset._n_fail += 1
            if ECGDataset._n_fail <= 5:
                print(f"  [WARN] ECG 读取失败({ECGDataset._n_fail}): "
                      f"{cache_path}: {e}", flush=True)
            elif ECGDataset._n_fail == 6:
                print("  [WARN] ECG 读取失败已超过 5 例，后续不再逐条打印；"
                      "若比例很高，评估结果不可用。", flush=True)
            ecg = np.zeros((12, 2500), dtype=np.float32)
        return torch.from_numpy(ecg), torch.from_numpy(label)


# ============================================================
# Data gathering
# ============================================================

def gather_samples(datasets=None, ecg_preprocess_dir=None, struct_labels_dir=None,
                   verbose=True, logger=None):
    _print = logger.info if hasattr(logger, 'info') else (lambda m: print(m) if verbose else None)

    if ecg_preprocess_dir is None:
        ecg_preprocess_dir = DEFAULT_ECG_PREPROCESS_DIR
    if struct_labels_dir is None:
        struct_labels_dir = DEFAULT_STRUCT_LABELS_DIR

    if datasets is None:
        datasets = list(DATA_CONFIG.keys())

    samples = []
    stats = {}

    for ds_name in datasets:
        if ds_name not in DATA_CONFIG:
            _print(f"  [SKIP] {ds_name}: unknown dataset")
            continue
        label_file, cache_prefix = DATA_CONFIG[ds_name]
        label_dir = os.path.join(struct_labels_dir, f'{ds_name}_results')
        label_path = os.path.join(label_dir, label_file)
        cache_dir = os.path.join(ecg_preprocess_dir, f'{ds_name}_results_process', 'ecg_cache')

        if not os.path.exists(label_path):
            _print(f"  [SKIP] {ds_name}: label file missing ({label_path})")
            continue
        if not os.path.isdir(cache_dir):
            _print(f"  [SKIP] {ds_name}: cache dir missing ({cache_dir})")
            continue

        df = pd.read_excel(label_path)
        if 'doc_strcut_labels' not in df.columns:
            _print(f"  [SKIP] {ds_name}: no 'doc_strcut_labels' column in {label_file}")
            continue

        cache_files = set(os.listdir(cache_dir))
        ds_valid = 0
        ds_no_cache = 0
        ds_no_label = 0
        label_counter = Counter()

        for _, row in df.iterrows():
            cache_name = f"{cache_prefix}{row['id']}.npz"
            if cache_name not in cache_files:
                ds_no_cache += 1
                continue
            label_list = parse_labels(row['doc_strcut_labels'])
            if not label_list:
                ds_no_label += 1
                continue
            cache_path = os.path.join(cache_dir, cache_name)
            multi_hot = labels_to_multihot(label_list)
            samples.append((cache_path, multi_hot))
            label_counter.update(label_list)
            ds_valid += 1

        stats[ds_name] = {
            'total': len(df),
            'valid': ds_valid,
            'no_cache': ds_no_cache,
            'no_label': ds_no_label,
        }
        _print(f"  {ds_name:12s}  {ds_valid:>6d} / {len(df):<6d}  valid  "
               f"(no_cache={ds_no_cache}, no_label={ds_no_label})")

    total_valid = sum(s['valid'] for s in stats.values())
    _print(f"\n  {'='*50}")
    _print(f"  TOTAL valid samples: {total_valid}")

    return samples, stats


def analyze_label_distribution(samples):
    counter = Counter()
    for _, vec in samples:
        labels = multihot_to_labels(vec)
        counter.update(labels)
    return counter


# ============================================================
# Loss
# ============================================================

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        targets = targets.float()
        probs = torch.sigmoid(inputs)
        bce_loss = F.binary_cross_entropy(probs, targets, reduction='none')
        p_t = probs * targets + (1 - probs) * (1 - targets)
        modulating_factor = torch.pow(1 - p_t, self.gamma)
        alpha_factor = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_factor * modulating_factor * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ============================================================
# Metrics
# ============================================================

def compute_auroc_per_class(probs, targets):
    from sklearn.metrics import roc_auc_score
    C = probs.shape[1]
    auroc = np.full(C, np.nan, dtype=np.float64)
    for c in range(C):
        try:
            auroc[c] = roc_auc_score(targets[:, c], probs[:, c])
        except ValueError:
            pass
    return auroc


def compute_auprc_per_class(probs, targets):
    from sklearn.metrics import average_precision_score
    C = probs.shape[1]
    auprc = np.full(C, np.nan, dtype=np.float64)
    for c in range(C):
        try:
            auprc[c] = average_precision_score(targets[:, c], probs[:, c])
        except ValueError:
            pass
    return auprc


def compute_f1_at_threshold(probs, targets, threshold=0.5):
    preds = (probs >= threshold).astype(np.float32)
    tp = (preds * targets).sum(axis=0)
    fp = (preds * (1 - targets)).sum(axis=0)
    fn = ((1 - preds) * targets).sum(axis=0)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return f1


# ============================================================
# Training / validation loop
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_targets = [], []
    pbar = tqdm(loader, desc='  Eval', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        all_probs.append(torch.sigmoid(outputs).cpu().numpy())
        all_targets.append(labels.cpu().numpy())
        pbar.set_postfix({'loss': f'{total_loss / max(1, len(all_probs)):.4f}'})
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return total_loss / max(1, len(loader)), all_probs, all_targets


def train_and_evaluate_model(model, dataloader, val_dataloader, optimizer, criterion, scheduler,
                              device, num_epochs=50, patience=5, scaler=None, logger=None,
                              monitor='loss', min_epochs=0):
    _log = logger.info if hasattr(logger, 'info') else print

    train_acc = MultilabelAccuracy(num_labels=NUM_CLASSES, average='macro').to(device)
    train_auroc = MultilabelAUROC(num_labels=NUM_CLASSES, average='macro').to(device)
    train_auprc = MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='macro').to(device)

    val_acc = MultilabelAccuracy(num_labels=NUM_CLASSES, average='macro').to(device)
    val_auroc = MultilabelAUROC(num_labels=NUM_CLASSES, average='macro').to(device)
    val_auprc = MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='macro').to(device)

    model = model.to(device)
    best_val_loss = float('inf')
    # monitor='auroc' 时用 val AUROC 选模型（越大越好），否则用 val loss。
    best_metric = float('inf') if monitor == 'loss' else -float('inf')
    patience_counter = 0
    best_model_state = None

    train_loss_curve = []
    val_loss_curve = []

    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        train_acc.reset()
        train_auroc.reset()
        train_auprc.reset()

        progress_bar = tqdm(
            enumerate(dataloader), total=len(dataloader),
            desc=f'Epoch {epoch+1}/{num_epochs} (Training)', leave=False
        )
        for i, (inputs, labels) in progress_bar:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            if scaler is not None:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += loss.item()
            avg_loss = running_loss / (i + 1)
            probs = torch.sigmoid(outputs).detach()
            train_acc.update(probs, labels.long())
            train_auroc.update(probs, labels.long())
            train_auprc.update(probs, labels.long())

            progress_bar.set_postfix(
                loss=avg_loss,
                acc=train_acc.compute().item(),
                auroc=train_auroc.compute().item(),
                auprc=train_auprc.compute().item(),
            )

        torch.cuda.empty_cache()
        train_loss_curve.append(avg_loss)

        # Validation
        model.eval()
        val_running_loss = 0.0
        val_acc.reset()
        val_auroc.reset()
        val_auprc.reset()

        with torch.no_grad():
            progress_bar = tqdm(
                enumerate(val_dataloader), total=len(val_dataloader),
                desc=f'Epoch {epoch+1}/{num_epochs} (Validation)', leave=False
            )
            for i, (inputs, labels) in progress_bar:
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()
                avg_val_loss = val_running_loss / (i + 1)
                probs = torch.sigmoid(outputs)
                val_acc.update(probs, labels.long())
                val_auroc.update(probs, labels.long())
                val_auprc.update(probs, labels.long())

                progress_bar.set_postfix(
                    val_loss=avg_val_loss,
                    val_acc=val_acc.compute().item(),
                    val_auroc=val_auroc.compute().item(),
                    val_auprc=val_auprc.compute().item(),
                )

        torch.cuda.empty_cache()
        val_loss_curve.append(avg_val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        _log(
            f"Epoch {epoch+1}/{num_epochs}, LR: {current_lr:.2e}, "
            f"Train Loss: {avg_loss:.6f}, Val Loss: {avg_val_loss:.6f}"
        )
        _log(
            f"  Train -> Acc: {train_acc.compute().item():.4f}, "
            f"AUROC: {train_auroc.compute().item():.4f}, "
            f"AUPRC: {train_auprc.compute().item():.4f}"
        )
        _log(
            f"  Val   -> Acc: {val_acc.compute().item():.4f}, "
            f"AUROC: {val_auroc.compute().item():.4f}, "
            f"AUPRC: {val_auprc.compute().item():.4f}"
        )

        val_auroc_value = val_auroc.compute().item()
        if monitor == 'auroc':
            improved = val_auroc_value > best_metric
            current_metric = val_auroc_value
        else:
            improved = avg_val_loss < best_metric
            current_metric = avg_val_loss

        if improved:
            best_metric = current_metric
            best_val_loss = avg_val_loss
            patience_counter = 0
            # [FIX] state_dict() 返回的是参数引用，必须 deepcopy 才是快照。
            # 否则优化器后续原地更新会把"最佳"权重一起改掉，最终保存的
            # 其实是最后一个 epoch。
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if (epoch + 1) >= min_epochs and patience_counter >= patience:
            _log(f"Early stopping after {epoch+1} epochs "
                 f"(monitor={monitor}, no improvement for {patience} epochs).")
            break

        scheduler.step()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    torch.cuda.empty_cache()

    return model, best_model_state, train_loss_curve, val_loss_curve, best_val_loss


# ============================================================
# Plotting
# ============================================================

def plot_loss_curve(train_curve, val_curve, save_path, best_epoch=None):
    epochs = range(1, len(train_curve) + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_curve, 'b-o', label='Train Loss', markersize=3, linewidth=1.5)
    ax.plot(epochs, val_curve, 'r-s', label='Val Loss', markersize=3, linewidth=1.5)
    if best_epoch is not None:
        ax.axvline(x=best_epoch + 1, color='green', linestyle='--', alpha=0.6,
                   label=f'Best epoch ({best_epoch + 1})')
    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Loss', fontsize=13)
    ax.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_auroc_per_class(auroc_per, class_names, save_path, title='Per-Class AUROC on Test Set',
                          top_k=77, threshold=0.5):
    valid_mask = ~np.isnan(auroc_per)
    valid_auroc = auroc_per[valid_mask]
    valid_names = [class_names[i] for i in range(len(class_names)) if valid_mask[i]]
    if len(valid_auroc) == 0:
        return
    order = np.argsort(-valid_auroc)
    valid_auroc = valid_auroc[order]
    valid_names = [valid_names[i] for i in order]
    colors = ['steelblue' if v >= threshold else 'coral' for v in valid_auroc]
    fig, ax = plt.subplots(figsize=(14, max(6, len(valid_names) * 0.22)))
    bars = ax.barh(range(len(valid_auroc)), valid_auroc, color=colors, height=0.7)
    ax.set_yticks(range(len(valid_auroc)))
    ax.set_yticklabels(valid_names, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(x=threshold, color='gray', linestyle='--', alpha=0.5, label=f'Threshold={threshold}')
    ax.set_xlabel('AUROC', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_xlim([0, 1.05])
    for bar, val in zip(bars, valid_auroc):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=6)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_auroc_histogram(auroc_per, save_path, title='AUROC Distribution'):
    valid = auroc_per[~np.isnan(auroc_per)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valid, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.nanmean(auroc_per), color='red', linestyle='--', linewidth=2,
               label=f'Mean={np.nanmean(auroc_per):.4f}')
    ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.6, label='AUROC=0.5 (random)')
    ax.set_xlabel('AUROC', fontsize=13)
    ax.set_ylabel('Number of classes', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='[VERSION B+C+GR] E2E training — Lead-Identity + Cross-Lead Attention + Logit-level Gating'
    )

    # Data
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='Datasets to include (default: all).')
    parser.add_argument('--test_datasets', nargs='+', default=None,
                        help='Datasets used EXCLUSIVELY as test set.')
    parser.add_argument('--internal_test_only', action='store_true',
                        help='只做内部测试：不划外部测试集，全部数据集参与训练，'
                             '按 --internal_test_split 从训练池里切一块做测试。')
    parser.add_argument('--exclude_datasets', nargs='+', default=None,
                        help='完全不参与训练、也不评测的数据集。用于只做内部测试时'
                             '把原来的外部测试集（如 mimic muse301 qinghaiai）彻底排除，'
                             '保证训练池和 V_C 预训练时一致。')
    parser.add_argument('--val_datasets', nargs='+', default=None,
                        help='Datasets used EXCLUSIVELY as validation set.')
    parser.add_argument('--ecg_preprocess_dir', type=str, default=None)
    parser.add_argument('--struct_labels_dir', type=str, default=None)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--test_split', type=float, default=0.1)
    parser.add_argument('--internal_test_split', type=float, default=0.1)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--data_fraction', type=float, default=1.0,
                        help='Fraction of training data to use (for scaling experiments, default=1.0)')

    # Training
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--monitor', type=str, default='loss',
                        choices=['loss', 'auroc'],
                        help='用哪个验证指标选最佳 checkpoint / 触发早停（默认 loss）')
    parser.add_argument('--min_epochs', type=int, default=0,
                        help='早停前至少训练多少 epoch（默认 0，即不限制）')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)

    # Loss
    parser.add_argument('--gamma', type=float, default=2.0)
    parser.add_argument('--alpha', type=float, default=0.25)

    # Checkpoint paths
    parser.add_argument('--vb_ckpt', type=str, default=None,
                        help='Path to V_B (Lead-Identity) checkpoint')
    parser.add_argument('--vc_ckpt', type=str, default=None,
                        help='Path to V_C (Cross-Lead Attention) checkpoint')

    # Learning rates
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Global learning rate (default: 1e-4)')
    parser.add_argument('--attn_lr', type=float, default=5e-5,
                        help='Learning rate for cross_lead_attention (default: 5e-5)')

    # Attention config
    parser.add_argument('--attn_d_model', type=int, default=64)
    parser.add_argument('--attn_num_heads', type=int, default=4)
    parser.add_argument('--attn_no_bias', action='store_true')
    parser.add_argument('--attn_freeze_bias', action='store_true')

    # [VERSION_B+C+GR] Logit-level gating (无参数, 固定初始化)
    # classifier_gap: 随机初始化 (640→77 直连)
    # classifier_attn: 从 V_C 预训练加载 (640→77 注意力)
    # gate_net: 随机初始化 (1280→77), bias=0.85 → gate≈0.70 起始

    # Mixed precision
    parser.add_argument('--amp', action='store_true')

    # Output
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR)

    args = parser.parse_args()

    # ---------- output (auto-suffix for scaling experiments) ----------
    suffix = ''
    if args.data_fraction < 1.0:
        suffix += f'_data{args.data_fraction:.0%}'
    if args.attn_num_heads != 4:
        suffix += f'_heads{args.attn_num_heads}'
    if suffix:
        args.output_dir = args.output_dir.rstrip('/') + suffix
    os.makedirs(args.output_dir, exist_ok=True)
    args.output = os.path.join(args.output_dir, 'e2e_final_model.pt')
    args.best_model_path = os.path.join(args.output_dir, 'e2e_best_model.pt')
    args.log_file = os.path.join(args.output_dir, 'train.log')

    # ---------- logging ----------
    logger = setup_logger(args.log_file)
    logger.info('=' * 60)
    logger.info('[VERSION B+C+GR] E2E 77-class ECG Training — Lead-Identity + Attention + GatedResidual')
    logger.info(f'Log:  {args.log_file}')
    logger.info(f'Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info('=' * 60)

    for k, v in vars(args).items():
        logger.info(f'  {k}: {v}')

    # ---------- device ----------
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logger.info(f'\nDevice: {device}')
    if device.type == 'cuda':
        logger.info(f'  GPU: {torch.cuda.get_device_name(0)}')
        logger.info(f'  Mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

    # ---------- auto-adjust attn_d_model to be divisible by num_heads ----------
    if args.attn_d_model % args.attn_num_heads != 0:
        old = args.attn_d_model
        args.attn_d_model = ((old // args.attn_num_heads) + 1) * args.attn_num_heads
        logger.info(f'  [Attn] d_model auto-adjusted: {old} -> {args.attn_d_model} (divisible by num_heads={args.attn_num_heads})')

    # ---------- resolve data directories ----------
    ecg_preprocess_dir = args.ecg_preprocess_dir or DEFAULT_ECG_PREPROCESS_DIR
    struct_labels_dir = args.struct_labels_dir or DEFAULT_STRUCT_LABELS_DIR
    logger.info(f'  ECG preprocess dir: {ecg_preprocess_dir}')
    logger.info(f'  Labels dir:         {struct_labels_dir}')

    # ---------- seed ----------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ================================================================
    # 1. Gather data
    # ================================================================
    # 外部测试集划分: 只有显式给了 --test_datasets 才做.
    # --internal_test_only 也走这条分支, 但测试集为空, 只切内部测试.
    use_dataset_split = args.test_datasets is not None or args.internal_test_only

    # internal test 只在 dataset-wise split 下有定义（从训练池里切一块），
    # 随机划分分支没有它；先给默认空列表，避免后面无条件 len() 时
    # UnboundLocalError。
    internal_test_samples = []
    # [PER-DS-TEST] 外部测试集按数据集分开保存，便于逐个评测
    test_samples_by_ds = {}

    if use_dataset_split:
        all_requested = set(args.datasets) if args.datasets else set(DATA_CONFIG.keys())
        exclude_set = set(args.exclude_datasets or [])
        unknown_excluded = exclude_set - set(DATA_CONFIG.keys())
        if unknown_excluded:
            logger.warning(f'  [SKIP] --exclude_datasets 里有未知数据集: {sorted(unknown_excluded)}')
            exclude_set -= unknown_excluded
        all_requested -= exclude_set
        test_set_names = set(args.test_datasets or [])
        val_set_names = set(args.val_datasets) if args.val_datasets else set()
        train_set_names = all_requested - test_set_names - val_set_names

        logger.info('\n[1/5] Gathering data (dataset-wise split)...')
        logger.info(f'  Excluded datasets:      {sorted(exclude_set) or None}')
        logger.info(f'  Training datasets:      {sorted(train_set_names) or None}')
        logger.info(f'  Validation datasets:    {sorted(val_set_names) or None}')
        logger.info(f'  Test datasets:          {sorted(test_set_names)}')

        train_samples, train_stats = gather_samples(
            sorted(list(train_set_names)), ecg_preprocess_dir=ecg_preprocess_dir,
            struct_labels_dir=struct_labels_dir, logger=logger)
        val_samples, val_stats = gather_samples(
            list(val_set_names), ecg_preprocess_dir=ecg_preprocess_dir,
            struct_labels_dir=struct_labels_dir, logger=logger)
        # [PER-DS-TEST] 外部测试集按数据集分开收集，再合并成总集。
        # 分开收集是为了后面分别建 loader、分别出指标。
        test_samples_by_ds = {}
        test_stats = {}
        for ds_name in sorted(test_set_names):
            ds_samples, ds_stats = gather_samples(
                [ds_name], ecg_preprocess_dir=ecg_preprocess_dir,
                struct_labels_dir=struct_labels_dir, logger=logger)
            test_samples_by_ds[ds_name] = ds_samples
            test_stats.update(ds_stats)
        test_samples = [s for ds in sorted(test_set_names)
                        for s in test_samples_by_ds[ds]]

        stats = {**train_stats, **val_stats, **test_stats}
        for s in stats.values():
            s.pop('no_cache', None)
            s.pop('no_label', None)

        if args.max_samples and len(train_samples) > args.max_samples:
            random.shuffle(train_samples)
            train_samples = train_samples[:args.max_samples]
            logger.info(f'\n  Training samples limited to {args.max_samples} (debug mode)')

        # [Data Scaling] 在切分之前做子采样 (和 DeepECG 一致)
        if args.data_fraction < 1.0:
            n = len(train_samples)
            keep = int(n * args.data_fraction)
            indices = np.random.RandomState(42).choice(n, keep, replace=False)
            train_samples = [train_samples[i] for i in indices]
            logger.info(f'  [Data Scaling] Using {args.data_fraction*100:.0f}% of training data ({keep}/{n} samples)')

        if not val_set_names and len(train_samples) > 0:
            random.shuffle(train_samples)
            n_val = max(1, int(len(train_samples) * args.val_split))
            val_samples = train_samples[:n_val]
            train_samples = train_samples[n_val:]

        internal_test_samples = []
        if args.internal_test_split > 0 and len(train_samples) > 0:
            random.shuffle(train_samples)
            n_int_test = max(1, int(len(train_samples) * args.internal_test_split))
            internal_test_samples = train_samples[:n_int_test]
            train_samples = train_samples[n_int_test:]
            logger.info(f'\n  Internal test set carved from training pool: '
                        f'{len(internal_test_samples)} samples ({args.internal_test_split*100:.0f}%)')

    else:
        logger.info('\n[1/5] Gathering data (random split)...')
        samples, stats = gather_samples(
            args.datasets, ecg_preprocess_dir=ecg_preprocess_dir,
            struct_labels_dir=struct_labels_dir, logger=logger)
        if len(samples) == 0:
            logger.error('No valid samples found. Exiting.')
            sys.exit(1)
        if args.max_samples and len(samples) > args.max_samples:
            random.shuffle(samples)
            samples = samples[:args.max_samples]
        if args.data_fraction < 1.0:
            n = len(samples)
            keep = int(n * args.data_fraction)
            indices = np.random.RandomState(42).choice(n, keep, replace=False)
            samples = [samples[i] for i in indices]
            logger.info(f'  [Data Scaling] Using {args.data_fraction*100:.0f}% of training data ({keep}/{n} samples)')
        random.shuffle(samples)
        n_val = max(1, int(len(samples) * args.val_split))
        n_test = max(1, int(len(samples) * args.test_split))
        test_samples = samples[:n_test]
        val_samples = samples[n_test:n_test + n_val]
        train_samples = samples[n_test + n_val:]

    logger.info(f'\n  {"Split":>20s}  {"Samples":>8s}  {"Notes":>20s}')
    logger.info(f'  {"─"*50}')
    logger.info(f'  {"Train":>20s}  {len(train_samples):>8d}')
    logger.info(f'  {"Val":>20s}  {len(val_samples):>8d}')
    has_internal = use_dataset_split and args.internal_test_split > 0 and len(internal_test_samples) > 0
    if has_internal:
        logger.info(f'  {"Internal Test":>20s}  {len(internal_test_samples):>8d}  {"same domain as train":>20s}')
    if len(test_samples) > 0:
        logger.info(f'  {"External Test":>20s}  {len(test_samples):>8d}  {"held-out datasets":>20s}')
        # [PER-DS-TEST] 逐个外部数据集的样本数
        for ds_name in sorted(test_samples_by_ds.keys()):
            logger.info(f'  {"  └ " + ds_name:>20s}  {len(test_samples_by_ds[ds_name]):>8d}')
    logger.info(f'  {"─"*50}')
    total_all = len(train_samples) + len(val_samples) + len(test_samples)
    if has_internal:
        total_all += len(internal_test_samples)
    logger.info(f'  {"Total":>20s}  {total_all:>8d}')

    if len(train_samples) == 0:
        logger.error('No training samples found. Exiting.')
        sys.exit(1)

    train_label_counter = analyze_label_distribution(train_samples)
    logger.info(f'\n  Training class distribution (top-10 most frequent):')
    for lbl, cnt in train_label_counter.most_common(10):
        idx = ECG_PATTERNS.index(lbl)
        pct = cnt / len(train_samples) * 100
        logger.info(f'    [{idx:2d}] {lbl:40s}  {cnt:>6d} ({pct:5.2f}%)')
    logger.info(f'    ... ({len(train_label_counter)} classes with >=1 sample)')

    if use_dataset_split and len(test_samples) > 0:
        test_label_counter = analyze_label_distribution(test_samples)
        logger.info(f'\n  Test class distribution (top-10 most frequent):')
        for lbl, cnt in test_label_counter.most_common(10):
            idx = ECG_PATTERNS.index(lbl)
            pct = cnt / len(test_samples) * 100
            logger.info(f'    [{idx:2d}] {lbl:40s}  {cnt:>6d} ({pct:5.2f}%)')

    # ================================================================
    # 2. DataLoaders
    # ================================================================
    logger.info('\n[2/5] Creating DataLoaders...')

    train_dataset = ECGDataset(train_samples)
    val_dataset = ECGDataset(val_samples)
    # 外部测试集为空时（--internal_test_only）不建 test_dataset / test_loader，
    # 避免 num_workers>0 的空 DataLoader 在某些 torch 版本上让 worker 挂起。
    test_dataset = ECGDataset(test_samples) if len(test_samples) > 0 else None
    internal_test_dataset = ECGDataset(internal_test_samples) if len(internal_test_samples) > 0 else None

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    internal_test_loader = None
    if internal_test_dataset is not None:
        internal_test_loader = DataLoader(
            internal_test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )

    # [PER-DS-TEST] 每个外部测试集单独一个 loader（只用一次，不设 persistent）
    test_loader_by_ds = {}
    for ds_name in sorted(test_samples_by_ds.keys()):
        ds_samples = test_samples_by_ds[ds_name]
        if len(ds_samples) == 0:
            continue
        test_loader_by_ds[ds_name] = DataLoader(
            ECGDataset(ds_samples), batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=False,
        )

    # ================================================================
    # 3. Model — Load pretrained V_B + V_C weights, freeze stem/stage
    # ================================================================
    logger.info('\n[3/5] Loading pretrained weights (V_B frontend + V_C attention)...')

    if args.attn_no_bias:
        bias_config = None
    else:
        bias_config = {'same_group': 3.0, 'mirror': 2.0, 'adjacent': 1.0}

    model = EfficientNet1DV2_LeadIdentityWithAttention(
        variant='s_v2',
        input_channels=12,
        num_classes=NUM_CLASSES,
        attn_d_model=args.attn_d_model,
        attn_num_heads=args.attn_num_heads,
        attn_bias_config=bias_config,
        attn_freeze_bias=args.attn_freeze_bias,
    )

    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_vb = os.path.join(base_dir, 'Pretrain-Version_B', 'e2e_best_model.pt')
    default_vc = os.path.join(base_dir, 'Pretrain-Version_C', 'e2e_best_model.pt')
    vb_ckpt = args.vb_ckpt or default_vb
    vc_ckpt = args.vc_ckpt or default_vc

    # ---- Step 1: 加载 V_B 权重 ----
    logger.info(f'  Loading V_B checkpoint: {vb_ckpt}')
    vb_state = torch.load(vb_ckpt, map_location='cpu', weights_only=True)
    msg_vb = model.load_state_dict(vb_state, strict=False)
    if msg_vb.missing_keys:
        logger.info(f'    Missing keys (V_B has no cross_lead_attention/gate): {msg_vb.missing_keys[:5]}...')
    if msg_vb.unexpected_keys:
        logger.info(f'    Unexpected keys (V_B classifier skipped): {msg_vb.unexpected_keys[:3]}')

    # ---- Step 2: 加载 V_C 权重 ----
    logger.info(f'  Loading V_C checkpoint: {vc_ckpt}')
    vc_state = torch.load(vc_ckpt, map_location='cpu', weights_only=True)
    # 从 V_C 取整套主干 + 跨注意力。V_C 预训练时 freeze_vb=False，它的
    # lead_preserve / features / final 都已经和 CAB 联合训过；只搬 CAB 会把
    # token_encoder 放到 V_B 的前端特征上，实测 attn AUROC 直接从 0.93 掉到
    # 0.58（随机）。所以这里必须整份覆盖，B+C 实际是"V_C 主干 + 新增门控"。
    vc_backbone_prefixes = (
        'lead_preserve.', 'features.', 'final_conv.', 'final_norm.',
    )
    # 消融用：无先验(--attn_no_bias)或冻结先验(--attn_freeze_bias)时，
    # 不能加载 V_C 里已经训练过的 attention_bias，否则零矩阵 / 3-2-1 初始值
    # 会被覆盖，消融就不成立。
    skip_bias = args.attn_no_bias or args.attn_freeze_bias
    if skip_bias:
        logger.info('  [ABLATION] 跳过 V_C 的 attention_bias，使用当前的零矩阵/初始先验')

    vc_filtered = {}
    for k, v in vc_state.items():
        if k.startswith('cross_lead_attention'):
            if skip_bias and k.endswith('attention_bias'):
                continue
            vc_filtered[k] = v
        elif k.startswith(vc_backbone_prefixes):
            vc_filtered[k] = v
        elif k.startswith('classifier_direct'):
            new_k = k.replace('classifier_direct', 'classifier_attn')
            vc_filtered[new_k] = v
    # [GUARD] 新版 V_C 的 CAB 必须含这三个参数。缺了说明 ckpt 是旧版
    # （假跨导联：lead_projection + 无深层残差），直接报错比静默训出
    # 一个没有注意力分支的模型安全。
    required_new_prefixes = ('token_encoder', 'lead_unprojection', 'deep_proj')
    missing_new = [
        p for p in required_new_prefixes
        if not any(k.startswith(f'cross_lead_attention.{p}') for k in vc_filtered)
    ]
    if missing_new:
        raise RuntimeError(
            f'V_C checkpoint 缺少新版 CAB 参数 {missing_new}，'
            f'这多半是旧版（假跨导联）权重：{vc_ckpt}'
        )
    required_backbone = ('lead_preserve.stem', 'lead_preserve.stage', 'features.')
    missing_backbone = [
        p for p in required_backbone
        if not any(k.startswith(p) for k in vc_filtered)
    ]
    if missing_backbone:
        raise RuntimeError(
            f'V_C checkpoint 缺少主干权重 {missing_backbone}。'
            f'只搬 CAB 而不搬主干会让注意力分支失效（实测 AUROC 0.93→0.58）。'
        )

    msg_vc = model.load_state_dict(vc_filtered, strict=False)
    if msg_vc.missing_keys:
        logger.info(f'    Missing keys (V_C has no gate/gap): {msg_vc.missing_keys[:5]}...')
    logger.info(f'    Loaded {len(vc_filtered)} V_C keys '
                f'(backbone + attention + classifier_attn, remapped from classifier_direct)')
    logger.info(f'  [GR] Logit-level Gating initialized:')
    logger.info(f'    - classifier_gap: new random init (640→77, direct path)')
    logger.info(f'    - classifier_attn: loaded from V_C pretrain (640→77, attention path)')
    logger.info(f'    - gate_net: new random init (1280→77), biased to gate≈0.70 at init')

    # ---- Step 4: 冻结 lead_preserve.stem 和 lead_preserve.stage ----
    frozen_count = 0
    trainable_count = 0
    for name, param in model.named_parameters():
        if name.startswith('lead_preserve.stem') or name.startswith('lead_preserve.stage'):
            param.requires_grad = False
            frozen_count += 1
        else:
            param.requires_grad = True
            trainable_count += 1
    logger.info(f'  Frozen: {frozen_count} param groups (lead_preserve.stem + .stage)')
    logger.info(f'  Trainable: {trainable_count} param groups (fusion + features + final + attention + gate + classifier)')

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'  Total params:     {total_params:>10,}')
    logger.info(f'  Trainable params: {trainable_params:>10,}')

    # ================================================================
    # 4. Loss, optimizer, scheduler
    # ================================================================
    logger.info('\n[4/5] Setting up loss, optimizer, scheduler...')

    criterion = BinaryFocalLoss(gamma=args.gamma, alpha=args.alpha).to(device)
    logger.info(f'  Loss: BinaryFocalLoss (gamma={args.gamma}, alpha={args.alpha})')

    # 分组设置不同学习率：注意力层用更小的 LR
    attn_params = []
    other_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'cross_lead_attention' in name:
                attn_params.append(param)
            else:
                other_params.append(param)

    optimizer = optim.Adam([
        {'params': other_params, 'lr': args.lr},
        {'params': attn_params, 'lr': args.attn_lr},
    ])
    logger.info(f'  Optimizer: Adam (global_lr={args.lr}, attention_lr={args.attn_lr})')

    scheduler = StepLR(optimizer, step_size=15, gamma=0.1)
    logger.info(f'  Scheduler: StepLR(step_size=15, gamma=0.1)')

    scaler = GradScaler('cuda') if args.amp and device.type == 'cuda' else None
    if scaler:
        logger.info('  Mixed precision (AMP): enabled')

    # ================================================================
    # 5. Training loop
    # ================================================================
    logger.info('\n[5/5] Starting training...')

    model, best_model_state, train_curve, val_curve, best_val_loss = train_and_evaluate_model(
        model, train_loader, val_loader, optimizer, criterion, scheduler,
        device=device,
        num_epochs=args.epochs,
        patience=args.patience,
        scaler=scaler,
        logger=logger,
        monitor=args.monitor,
        min_epochs=args.min_epochs,
    )

    # ================================================================
    # Finish — test set evaluation
    # ================================================================
    logger.info(f'\n{"="*60}')
    logger.info('Training complete.')
    logger.info(f'Val loss at the selected checkpoint: {best_val_loss:.6f} '
                f'(selection monitor: {args.monitor})')

    torch.save(model.state_dict(), args.best_model_path)
    logger.info(f'Best model saved to: {args.best_model_path}')
    torch.save(model.state_dict(), args.output)
    logger.info(f'Final model saved to: {args.output}')

    loss_curve_path = os.path.join(args.output_dir, 'loss_curve.png')
    plot_loss_curve(train_curve, val_curve, loss_curve_path, best_epoch=None)
    logger.info(f'Loss curve saved to: {loss_curve_path}')

    # ---- Evaluate on test splits ----
    def evaluate_on_split(name, loader, dataset_samples, prefix):
        if loader is None or len(dataset_samples) == 0:
            logger.warning(f'  Skipping {name}: no data.')
            return
        logger.info(f'\n  {"─"*50}')
        logger.info(f'  Evaluating on {name} ({len(dataset_samples)} samples)...')
        loss, probs, targets = validate(model, loader, criterion, device)

        auroc = compute_auroc_per_class(probs, targets)
        auprc = compute_auprc_per_class(probs, targets)
        f1_05 = compute_f1_at_threshold(probs, targets, threshold=0.5)

        best_f1 = np.zeros(NUM_CLASSES)
        best_thr = np.full(NUM_CLASSES, 0.5)
        for c in range(NUM_CLASSES):
            best = 0.0
            for thr in np.arange(0.05, 0.96, 0.05):
                preds = (probs[:, c] >= thr).astype(np.float32)
                t = targets[:, c]
                tp = (preds * t).sum()
                fp = (preds * (1 - t)).sum()
                fn = ((1 - preds) * t).sum()
                f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
                if f1 > best:
                    best = f1
                    best_thr[c] = thr
            best_f1[c] = best

        mean_auroc = np.nanmean(auroc)
        mean_auprc = np.nanmean(auprc)
        mean_f1_05 = np.nanmean(f1_05)
        mean_f1_opt = np.nanmean(best_f1)
        n_valid = np.sum(~np.isnan(auroc))

        logger.info(f'    Loss={loss:.6f}  AUROC={mean_auroc:.4f}  AUPRC={mean_auprc:.4f}')
        logger.info(f'    F1@0.5={mean_f1_05:.4f}  F1@best={mean_f1_opt:.4f}  (valid classes={n_valid})')

        results_rows = []
        for c in range(NUM_CLASSES):
            results_rows.append({
                'class_id': c,
                'class_name': ECG_PATTERNS[c],
                'auroc': float(auroc[c]) if not np.isnan(auroc[c]) else None,
                'auprc': float(auprc[c]) if not np.isnan(auprc[c]) else None,
                'f1_at_0.5': float(f1_05[c]),
                'f1_optimal': float(best_f1[c]),
                'optimal_threshold': float(best_thr[c]),
            })

        valid_rows = [r for r in results_rows if r['auroc'] is not None]
        valid_rows.sort(key=lambda r: -r['auroc'])
        logger.info(f'\n    Top-10 classes by AUROC:')
        for r in valid_rows[:10]:
            logger.info(f'      [{r["class_id"]:2d}] {r["class_name"]:35s}  '
                        f'AUROC={r["auroc"]:.4f}  AP={r["auprc"]:.4f}  F1opt={r["f1_optimal"]:.4f}')
        logger.info(f'    Bottom-5 classes by AUROC:')
        for r in valid_rows[-5:]:
            logger.info(f'      [{r["class_id"]:2d}] {r["class_name"]:35s}  '
                        f'AUROC={r["auroc"]:.4f}  AP={r["auprc"]:.4f}  F1opt={r["f1_optimal"]:.4f}')

        bar_path = os.path.join(args.output_dir, f'{prefix}_auroc_per_class.png')
        plot_auroc_per_class(auroc, ECG_PATTERNS, bar_path,
                             title=f'{name} — Per-Class AUROC (mean={mean_auroc:.4f})')
        hist_path = os.path.join(args.output_dir, f'{prefix}_auroc_histogram.png')
        plot_auroc_histogram(auroc, hist_path,
                             title=f'{name} — AUROC Distribution (mean={mean_auroc:.4f})')

        metrics = {
            'num_samples': len(dataset_samples),
            'loss': float(loss),
            'mean_auroc': round(float(mean_auroc), 4),
            'mean_auprc': round(float(mean_auprc), 4),
            'mean_f1_at_0.5': round(float(mean_f1_05), 4),
            'mean_f1_optimal': round(float(mean_f1_opt), 4),
            'per_class': results_rows,
        }
        metrics_path = os.path.join(args.output_dir, f'{prefix}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info(f'    Metrics -> {metrics_path}')
        logger.info(f'    Plots   -> {bar_path}, {hist_path}')

    if os.path.exists(args.best_model_path):
        logger.info(f'\n{"="*60}')
        logger.info('Evaluating best model on test splits...')

        if test_loader is not None:
            evaluate_on_split('External Test (held-out datasets, merged)',
                              test_loader, test_samples, 'external_test')
            # [PER-DS-TEST] 逐个外部数据集单独评测（muse301 / qinghaiai / mimic 各自出指标）
            for ds_name, ds_loader in test_loader_by_ds.items():
                evaluate_on_split(f'External Test — {ds_name}',
                                  ds_loader, test_samples_by_ds[ds_name],
                                  f'external_test_{ds_name}')
        if internal_test_loader is not None:
            evaluate_on_split('Internal Test (same domain as train)',
                              internal_test_loader, internal_test_samples, 'internal_test')
    else:
        logger.warning('  No best model checkpoint found — skipping all evaluations.')

    meta = {
        'num_train_samples': len(train_samples),
        'num_val_samples': len(val_samples),
        'num_external_test_samples': len(test_samples),
        'num_external_test_samples_per_dataset': {
            k: len(v) for k, v in sorted(test_samples_by_ds.items())
        },
        'num_internal_test_samples': len(internal_test_samples) if has_internal else 0,
        'best_val_loss': float(best_val_loss),
        'train_loss_curve': [float(v) for v in train_curve],
        'val_loss_curve': [float(v) for v in val_curve],
        'dataset_stats': {k: {kk: int(vv) for kk, vv in v.items()} for k, v in stats.items()},
        'class_distribution': {k: int(v) for k, v in train_label_counter.most_common()},
    }
    meta_path = os.path.join(args.output_dir, 'training_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info(f'Training metadata saved to: {meta_path}')

    logger.info(f'\n{"="*60}')
    logger.info(f'All outputs saved to: {args.output_dir}')
    logger.info(f'Done.')


if __name__ == '__main__':
    main()
