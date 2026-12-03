#!/usr/bin/env python3
"""
[VERSION B+C+GR] Inference — Lead-Identity + Cross-Lead Attention + GatedResidual
======================================================================
两种模式:
  1. 批量评估 (默认): 对各数据集评估，输出 per-class AUROC/AUPRC/F1 + 图表
     python inference.py --datasets medexdb1 medexdb2

  2. 单样本直接预测: 对一条 ECG 直接推理出疾病 (带概率)
     python inference.py --predict path/to/ecg.npz
     注意 阈值根据你选取的来换 比如 青海
     python inference.py --predict ECG_preprocess/qinghaiai_results_process/ecg_cache/qinghaiai_0a0a78a9a8bc82573.npz --thresholds_file inference_results/qinghaiai_metrics.json

模型类: EfficientNet1DV2_LeadIdentityWithAttention (VERSION B+C+GR)
        V_B: Lead-Identity Preserving Backbone
        V_C: Cross-Lead Attention Bridge
        GR:  GatedResidual (可微分门控路由)
"""

import os
import sys

import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from constants import ECG_PATTERNS
from model import EfficientNet1DV2_LeadIdentityWithAttention

NUM_CLASSES = len(ECG_PATTERNS)
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'output_B+C_GR', 'e2e_best_model.pt')
# 统一使用 Version_C 目录下的完整数据副本（其他版本目录里的 ECG_preprocess 为空）
_VM = os.path.dirname(BASE_DIR)
_VC = os.path.join(_VM, 'Version_C_Cross-Lead_Attention_Bridge')
_BC = os.path.join(_VM, 'Version_B+C_Seperate_gate_residual')
DATA_ROOT = _VC if os.path.isdir(os.path.join(_VC, 'ECG_preprocess')) else _BC
DEFAULT_ECG_PREPROCESS_DIR = os.path.join(DATA_ROOT, 'ECG_preprocess')
DEFAULT_STRUCT_LABELS_DIR = os.path.join(DATA_ROOT, 'struct_doc_labels')
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, 'inference_results')

def parse_labels(label_str):
    if pd.isna(label_str): return []
    labels = []
    for part in str(label_str).split(';'):
        part = part.strip().strip("'").strip('"').strip()
        if part and part != 'Unknown' and part in ECG_PATTERNS: labels.append(part)
    return labels


def labels_to_multihot(label_list):
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    for lbl in label_list: vec[ECG_PATTERNS.index(lbl)] = 1.0
    return vec


class ECGDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        cache_path, label = self.samples[idx]
        try:
            data = np.load(cache_path); ecg = data['ecg'].astype(np.float32)
        except Exception:
            ecg = np.zeros((12, 2500), dtype=np.float32)
        return torch.from_numpy(ecg), torch.from_numpy(label)


def gather_samples(datasets, ecg_preprocess_dir, struct_labels_dir):
    DATA_CONFIG = {
        'medexdb1':  ('medexdb1_regex_plus_bert.xlsx', ''),
        'medexdb2':  ('medexdb2_regex_plus_bert.xlsx', ''),
        'muse301':   ('muse301_regex_plus_bert.xlsx',  ''),
        'qinghaiai': ('qinghaiai_regex_plus_bert.xlsx',''),
        'fjchdb':    ('fjchdb_regex_plus_bert.xlsx',   ''),
        'ukbiobank': ('ukbiobank_results_bert.xlsx',    'ukbiobank_'),
        'ptbxl':     ('ptbxl_gt_labels_with_english.xlsx',''),
        'cpsc':      ('cpsc_gt_labels_with_english.xlsx',''),
        'georgia':   ('georgia_gt_labels_with_english.xlsx',''),
        'ningbo':    ('ningbo_gt_labels_with_english.xlsx',''),
        'shaoxing':  ('shaoxing_gt_labels_with_english.xlsx',''),
        'mimic':     ('mimic_results_bert.xlsx',''),
    }
    all_samples = []
    for ds_name in datasets:
        if ds_name not in DATA_CONFIG: continue
        label_file, cache_prefix = DATA_CONFIG[ds_name]
        label_path = os.path.join(struct_labels_dir, f'{ds_name}_results', label_file)
        cache_dir = os.path.join(ecg_preprocess_dir, f'{ds_name}_results_process', 'ecg_cache')
        if not os.path.exists(label_path) or not os.path.isdir(cache_dir):
            print(f"  [SKIP] {ds_name}"); continue
        df = pd.read_excel(label_path)
        if 'doc_strcut_labels' not in df.columns: continue
        cache_files = set(os.listdir(cache_dir))
        ds_valid = 0
        for _, row in df.iterrows():
            cache_name = f"{cache_prefix}{row['id']}.npz"
            if cache_name not in cache_files: continue
            label_list = parse_labels(row['doc_strcut_labels'])
            if not label_list: continue
            all_samples.append((os.path.join(cache_dir, cache_name), labels_to_multihot(label_list)))
            ds_valid += 1
        print(f"  {ds_name:12s}  {ds_valid:>6d} / {len(df):<6d}  valid")
    print(f"\n  TOTAL: {len(all_samples)} samples")
    return all_samples


def compute_auroc_per_class(probs, targets):
    from sklearn.metrics import roc_auc_score
    C = probs.shape[1]; auroc = np.full(C, np.nan)
    for c in range(C):
        try: auroc[c] = roc_auc_score(targets[:, c], probs[:, c])
        except ValueError: pass
    return auroc


def compute_auprc_per_class(probs, targets):
    from sklearn.metrics import average_precision_score
    C = probs.shape[1]; auprc = np.full(C, np.nan)
    for c in range(C):
        try: auprc[c] = average_precision_score(targets[:, c], probs[:, c])
        except ValueError: pass
    return auprc


def compute_f1_at_threshold(probs, targets, threshold=0.5):
    preds = (probs >= threshold).astype(np.float32)
    tp = (preds * targets).sum(axis=0); fp = (preds * (1-targets)).sum(axis=0)
    fn = ((1-preds) * targets).sum(axis=0); tn = ((1-preds) * (1-targets)).sum(axis=0)
    precision = tp / (tp + fp + 1e-8); recall = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return f1, precision, recall, specificity


def plot_auroc_per_class(auroc_per, class_names, save_path, title='Per-Class AUROC', threshold=0.5):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid_mask = ~np.isnan(auroc_per)
    valid_auroc, valid_names = auroc_per[valid_mask], [class_names[i] for i in range(len(class_names)) if valid_mask[i]]
    if not len(valid_auroc): return
    order = np.argsort(-valid_auroc); valid_auroc, valid_names = valid_auroc[order], [valid_names[i] for i in order]
    colors = ['steelblue' if v >= threshold else 'coral' for v in valid_auroc]
    fig, ax = plt.subplots(figsize=(14, max(6, len(valid_names)*0.22)))
    bars = ax.barh(range(len(valid_auroc)), valid_auroc, color=colors, height=0.7)
    ax.set_yticks(range(len(valid_auroc))); ax.set_yticklabels(valid_names, fontsize=7); ax.invert_yaxis()
    ax.axvline(x=threshold, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('AUROC'); ax.set_title(title)
    for bar, val in zip(bars, valid_auroc):
        ax.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2, f'{val:.3f}', va='center', fontsize=6)
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


def plot_auroc_histogram(auroc_per, save_path, title='AUROC Distribution'):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid = auroc_per[~np.isnan(auroc_per)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valid, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.nanmean(auroc_per), color='red', linestyle='--', linewidth=2, label=f'Mean={np.nanmean(auroc_per):.4f}')
    ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.6)
    ax.set_xlabel('AUROC'); ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_targets = [], []
    for inputs, labels in tqdm(loader, desc='  Inference', leave=False):
        inputs = inputs.to(device, non_blocking=True)
        outputs = model(inputs)
        all_probs.append(torch.sigmoid(outputs).cpu().numpy())
        all_targets.append(labels.cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets)


def run_evaluation(dataset_name, samples, model, device, output_dir, batch_size=256, num_workers=8):
    print(f"\n{'='*60}\nEvaluating on {dataset_name} ({len(samples)} samples)")
    dataset = ECGDataset(samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True,
                        persistent_workers=num_workers > 0)
    probs, targets = evaluate(model, loader, device)

    auroc = compute_auroc_per_class(probs, targets)
    auprc = compute_auprc_per_class(probs, targets)
    f1_05, prec_05, rec_05, spec_05 = compute_f1_at_threshold(probs, targets, threshold=0.5)

    best_f1 = np.zeros(NUM_CLASSES); best_thr = np.full(NUM_CLASSES, 0.5)
    best_prec = np.zeros(NUM_CLASSES); best_rec = np.zeros(NUM_CLASSES); best_spec = np.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        best = 0.0
        for thr in np.arange(0.05, 0.96, 0.05):
            preds = (probs[:, c] >= thr).astype(np.float32)
            t = targets[:, c]; tp = (preds*t).sum(); fp = (preds*(1-t)).sum(); fn = ((1-preds)*t).sum(); tn = ((1-preds)*(1-t)).sum()
            f1 = 2*tp/(2*tp+fp+fn+1e-8)
            if f1 > best:
                best = f1; best_thr[c] = thr
                best_prec[c] = tp/(tp+fp+1e-8); best_rec[c] = tp/(tp+fn+1e-8); best_spec[c] = tn/(tn+fp+1e-8)
        best_f1[c] = best

    mean_auroc = np.nanmean(auroc); mean_auprc = np.nanmean(auprc)
    mean_f1_05 = np.nanmean(f1_05); mean_f1_opt = np.nanmean(best_f1)
    mean_prec_05 = np.nanmean(prec_05); mean_rec_05 = np.nanmean(rec_05)
    mean_prec_opt = np.nanmean(best_prec); mean_rec_opt = np.nanmean(best_rec)
    n_valid = np.sum(~np.isnan(auroc))

    print(f"  Samples: {len(samples)}")
    print(f"  Mean AUROC:   {mean_auroc:.4f}  (valid: {n_valid}/{NUM_CLASSES})")
    print(f"  Mean AUPRC:   {mean_auprc:.4f}")
    print(f"  Mean F1@0.5:  {mean_f1_05:.4f}  (P={mean_prec_05:.4f} R={mean_rec_05:.4f})")
    print(f"  Mean F1@best: {mean_f1_opt:.4f}  (P={mean_prec_opt:.4f} R={mean_rec_opt:.4f})")

    results_rows = []
    for c in range(NUM_CLASSES):
        results_rows.append({'class_id': c, 'class_name': ECG_PATTERNS[c],
            'auroc': float(auroc[c]) if not np.isnan(auroc[c]) else None,
            'auprc': float(auprc[c]) if not np.isnan(auprc[c]) else None,
            'f1_at_0.5': float(f1_05[c]), 'precision_at_0.5': float(prec_05[c]),
            'recall_at_0.5': float(rec_05[c]), 'specificity_at_0.5': float(spec_05[c]),
            'f1_optimal': float(best_f1[c]), 'optimal_threshold': float(best_thr[c]),
            'precision_optimal': float(best_prec[c]), 'recall_optimal': float(best_rec[c]),
            'specificity_optimal': float(best_spec[c])})

    valid_rows = [r for r in results_rows if r['auroc'] is not None]
    valid_rows.sort(key=lambda r: -r['auroc'])
    print(f"\n  Top-10 by AUROC:")
    for r in valid_rows[:10]:
        print(f"    [{r['class_id']:2d}] {r['class_name']:40s}  AUROC={r['auroc']:.4f}  AUPRC={r['auprc']:.4f}  F1opt={r['f1_optimal']:.4f}")

    prefix = os.path.join(output_dir, dataset_name)
    metrics = {'dataset': dataset_name, 'num_samples': len(samples),
        'mean_auroc': round(float(mean_auroc), 4), 'mean_auprc': round(float(mean_auprc), 4),
        'mean_f1_at_0.5': round(float(mean_f1_05), 4),
        'mean_precision_at_0.5': round(float(mean_prec_05), 4),
        'mean_recall_at_0.5': round(float(mean_rec_05), 4),
        'mean_f1_optimal': round(float(mean_f1_opt), 4),
        'mean_precision_optimal': round(float(mean_prec_opt), 4),
        'mean_recall_optimal': round(float(mean_rec_opt), 4),
        'per_class': results_rows}
    with open(f'{prefix}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  Metrics -> {prefix}_metrics.json")

    plot_auroc_per_class(auroc, ECG_PATTERNS, f'{prefix}_auroc_per_class.png',
                         title=f'{dataset_name} — Per-Class AUROC (mean={mean_auroc:.4f})')
    plot_auroc_histogram(auroc, f'{prefix}_auroc_histogram.png',
                         title=f'{dataset_name} — AUROC Distribution (mean={mean_auroc:.4f})')
    print(f"  Plots   -> {prefix}_auroc_*.png")
    return metrics


def load_ecg(path):
    """加载单条 ECG: 支持 .npz (含 'ecg' 键) 或纯 numpy 数组"""
    data = np.load(path)
    if 'ecg' in data:
        ecg = data['ecg'].astype(np.float32)
    else:
        # 尝试第一个数组
        key = list(data.keys())[0]
        ecg = data[key].astype(np.float32)
    if ecg.ndim == 1:
        # 单导联 → 扩展为 12 导联（其余置零）
        ecg = np.tile(ecg, (12, 1))
    if ecg.ndim == 3:
        ecg = ecg.squeeze(0)
    # 归一化/长度对齐到 2500
    if ecg.shape[1] != 2500:
        from scipy import signal
        ecg = signal.resample(ecg, 2500, axis=1)
    return torch.from_numpy(ecg).unsqueeze(0)  # (1, 12, 2500)


@torch.no_grad()
def load_optimal_thresholds(metrics_path):
    """
    从 metrics JSON 加载每个类的最优阈值。
    返回: {class_name: optimal_threshold} (不在文件里的类用 0.5)
    """
    thresholds = {name: 0.5 for name in ECG_PATTERNS}
    if not metrics_path or not os.path.exists(metrics_path):
        print(f"  [WARN] Thresholds file not found: {metrics_path}, using default 0.5")
        return thresholds
    with open(metrics_path) as f:
        data = json.load(f)
    for pc in data.get('per_class', []):
        name = pc.get('class_name')
        thr = pc.get('optimal_threshold')
        if name in thresholds and thr is not None:
            thresholds[name] = float(thr)
    n_loaded = sum(1 for n in thresholds if thresholds[n] != 0.5)
    print(f"  [Thresholds] Loaded {n_loaded} optimal thresholds from {os.path.basename(metrics_path)}")
    return thresholds


def predict_single(model, ecg_tensor, device, top_k=10, thresholds=None):
    """
    对单条 ECG 预测疾病，使用逐类最优阈值。
    thresholds: {class_name: threshold} 来自 metrics JSON。
    返回: (positive, top_k_list, probs)
    """
    model.eval()
    ecg_tensor = ecg_tensor.to(device)
    probs = torch.sigmoid(model(ecg_tensor)).squeeze(0).detach().cpu().numpy()  # (77,)

    if thresholds is None:
        thresholds = {name: 0.5 for name in ECG_PATTERNS}

    # 全部阳性预测 (概率 >= 该类的最优阈值)
    positive = []
    for i in range(NUM_CLASSES):
        name = ECG_PATTERNS[i]
        if probs[i] >= thresholds.get(name, 0.5):
            positive.append((name, float(probs[i])))
    positive.sort(key=lambda x: -x[1])

    # 全局 top-k (不管阈值)
    all_sorted = [(ECG_PATTERNS[i], float(probs[i])) for i in range(NUM_CLASSES)]
    all_sorted.sort(key=lambda x: -x[1])
    top_k_list = all_sorted[:top_k]

    return positive, top_k_list, probs


def run_single_prediction(model, device, ecg_path, top_k=10, thresholds=None, threshold=0.5):
    """单样本直接推理: 加载 → 预测 → 打印 → 保存"""
    print(f"\n{'='*60}")
    print(f"[单样本直接推理] {os.path.basename(ecg_path)}")
    print(f"{'='*60}")

    ecg_tensor = load_ecg(ecg_path)
    print(f"  ECG shape: {tuple(ecg_tensor.shape)}")

    if thresholds is None:
        # 无阈值文件时, 所有类用统一 threshold
        thresholds = {name: threshold for name in ECG_PATTERNS}
        thr_desc = f"统一阈值 {threshold}"
    else:
        thr_desc = "逐类最优阈值 (来自 metrics)"

    positive, top_k_list, probs = predict_single(
        model, ecg_tensor, device, top_k=top_k, thresholds=thresholds)

    # 打印命中疾病 (概率 >= 该类阈值)
    print(f"\n  ▶ 检测到的疾病 ({thr_desc}):")
    if positive:
        for name, p in positive:
            bar = '█' * int(p * 20)
            thr = thresholds.get(name, 0.5)
            print(f"    {name:45s}  {p:.4f}  (≥ {thr:.2f})  {bar}")
    else:
        print(f"    (无疾病概率超过对应阈值)")

    # 打印全局 top-k
    print(f"\n  ▶ 概率最高的 {top_k} 类:")
    for i, (name, p) in enumerate(top_k_list, 1):
        bar = '█' * int(p * 20)
        thr = thresholds.get(name, 0.5)
        print(f"    {i:2d}. {name:45s}  {p:.4f}  (阈值 {thr:.2f})  {bar}")

    # 保存结果
    result = {
        'ecg_file': os.path.basename(ecg_path),
        'detected_diseases': [
            {'disease': n, 'probability': round(p, 4), 'threshold': round(thresholds.get(n, 0.5), 4)}
            for n, p in positive],
        'top_k': [{'rank': i+1, 'disease': n, 'probability': round(p, 4),
                   'threshold': round(thresholds.get(n, 0.5), 4)}
                  for i, (n, p) in enumerate(top_k_list)],
        'all_probabilities': {ECG_PATTERNS[i]: round(float(probs[i]), 4) for i in range(NUM_CLASSES)},
        'threshold_source': thr_desc,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description='[B+C+GR] Inference on trained model')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--datasets', nargs='+', default=['medexdb1', 'medexdb2'])
    parser.add_argument('--predict', type=str, default=None,
                        help='Single-ECG path for direct disease prediction (e.g., *.npz)')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top classes to show in single prediction')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Fallback threshold when no thresholds file (default: 0.5)')
    parser.add_argument('--thresholds_file', type=str, default=None,
                        help='Metrics JSON containing per-class optimal thresholds '
                             '(default: use inference_results/{dataset}_metrics.json)')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--ecg_preprocess_dir', type=str, default=DEFAULT_ECG_PREPROCESS_DIR)
    parser.add_argument('--struct_labels_dir', type=str, default=DEFAULT_STRUCT_LABELS_DIR)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda:1',
                        help='默认用 GPU 1（GPU 0 通常被训练占用）；显式 --device cuda:0 可覆盖')
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
        # 若指定了不可见的 GPU（例如 CUDA_VISIBLE_DEVICES=1 时进程内只有 cuda:0），
        # 回退到第一块可见卡，避免 torch.device('cuda:1') 报 invalid device ordinal。
        if device.type == 'cuda' and device.index is not None:
            n_visible = torch.cuda.device_count()
            if device.index >= n_visible:
                fallback = torch.device('cuda:0')
                print(f"[WARN] {args.device} 不可用（可见 GPU 数={n_visible}），改用 {fallback}")
                device = fallback
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(device)}")

    print(f"\nLoading model from: {args.model}")
    model = EfficientNet1DV2_LeadIdentityWithAttention(variant='s_v2', input_channels=12, num_classes=NUM_CLASSES)
    state_dict = torch.load(args.model, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"  Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── 单样本直接推理模式 ──
    if args.predict:
        if not os.path.exists(args.predict):
            print(f"  [ERROR] ECG file not found: {args.predict}")
            sys.exit(1)
        # 加载逐类最优阈值 (默认找 inference_results/*_metrics.json)
        thresholds = None
        if args.thresholds_file:
            thresholds = load_optimal_thresholds(args.thresholds_file)
        else:
            # 自动搜索默认的 metrics 文件
            for ds in ['muse301', 'qinghaiai', 'mimic']:
                cand = os.path.join(BASE_DIR, 'inference_results', f'{ds}_metrics.json')
                if os.path.exists(cand):
                    thresholds = load_optimal_thresholds(cand)
                    break
        result = run_single_prediction(model, device, args.predict,
                                       top_k=args.top_k, thresholds=thresholds,
                                       threshold=args.threshold)
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, 'single_prediction.json')
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n  Result -> {out_path}")
        return

    all_metrics = {}
    for ds_name in args.datasets:
        print(f"\n{'='*60}\nGathering samples for: {ds_name}")
        samples = gather_samples([ds_name], ecg_preprocess_dir=args.ecg_preprocess_dir,
                                 struct_labels_dir=args.struct_labels_dir)
        if not samples:
            print(f"  WARNING: No valid samples found for {ds_name}, skipping.")
            continue
        metrics = run_evaluation(ds_name, samples, model, device, output_dir,
                                 batch_size=args.batch_size, num_workers=args.num_workers)
        all_metrics[ds_name] = metrics

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for ds_name, m in all_metrics.items():
        print(f"  {ds_name:12s}  n={m['num_samples']:>6d}  "
              f"AUROC={m['mean_auroc']:.4f}  AUPRC={m['mean_auprc']:.4f}  "
              f"F1@0.5={m['mean_f1_at_0.5']:.4f}  F1@best={m['mean_f1_optimal']:.4f}")

    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        summary = {k: {kk: vv for kk, vv in v.items() if kk != 'per_class'} for k, v in all_metrics.items()}
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSummary -> {output_dir}/summary.json")
    print(f"All results -> {output_dir}/")
    print("Done.")


if __name__ == '__main__':
    main()
