# LeadGNet

LeadGNet is a physiology-informed deep model for 12-lead ECG multi-label
diagnosis. It takes a 10 s, 12-lead recording sampled at 250 Hz
(`12 x 2500`) and predicts 77 diagnostic labels.

The design follows the clinical reading workflow: read each lead first,
then analyse anatomical lead groups, and finally compare across groups.
LeadGNet maps these three steps onto three modules:

| Clinical step | Module | Implementation |
|---|---|---|
| Per-lead morphology | **LIP** (Lead-Identity-Preserving front-end) | grouped 1-D convolutions; each lead owns its own channels |
| Anatomical group analysis | **CAB** (Cross-Lead Attention Bridge) | 12 lead tokens + 4-head self-attention with a 12x12 anatomical prior bias |
| Cross-lead confirmation and decision routing | **CGF** (Class-wise Gated Fusion) | per-class gate between the direct-path logits and the attention-path logits |

The gate is class-specific: a low gate means the diagnosis relies mainly on
the direct path, which preserves local amplitude and timing; a high gate
means it relies mainly on the attention path, which models inter-lead
relations. The model is trained in stages (V_B -> V_C -> B+C -> B+C+CGF),
because joint training from random initialisation does not learn the
intended division of labour.

## Repository layout

```
LeadGNet/
├── model.py                  # EfficientNetV2-1D backbone + LIP + CAB + CGF
├── constants.py              # 77 label names, anatomical lead groups, thresholds
├── train.py                  # training / validation, staged initialisation, checkpointing
├── inference.py              # batched external evaluation and single-ECG prediction
├── output_B+C_GR/            # final model: checkpoint, training meta, internal metrics/plots
├── Pretrain-Version_B/       # stage-1 LIP checkpoint
├── Pretrain-Version_C/       # stage-2 CAB checkpoint
├── inference_results/        # per-class metrics and plots on the four external sets
├── .gitignore
└── README.md
```

`output_B+C_GR/e2e_best_model.pt` is the checkpoint used in the paper;
`training_meta.json` records the selected epoch and training settings.

## Requirements

- Python 3.9
- PyTorch 2.5.1 (CUDA 12.4 build in our environment)
- NumPy, pandas, scikit-learn, matplotlib, tqdm, openpyxl

The code was trained and evaluated on NVIDIA Quadro P6000 GPUs.

## Data layout

Patient data and labels are **not** included in this repository. To run the
code, place the preprocessed ECG cache and structured labels under the
following layout (or pass the corresponding command-line arguments):

```
ECG_preprocess/<dataset>_results_process/ecg_cache/<id>.npz
struct_doc_labels/<dataset>_results/<dataset>_*.xlsx
```

Each cache file stores one `ecg` array of shape `12 x 2500`.

## Training

A typical internal-test-only run:

```bash
python train.py \
  --internal_test_only \
  --exclude_datasets mimic muse301 qinghaiai ptbxl \
  --internal_test_split 0.1 --val_split 0.1 --seed 42 \
  --epochs 150 --batch_size 128 --lr 1e-4 --attn_lr 5e-5 \
  --patience 20 --monitor auroc --min_epochs 15 \
  --output_dir output_B+C_GR
```

Important options:

| Option | Meaning |
|---|---|
| `--lr`, `--attn_lr` | global and cross-attention learning rates |
| `--monitor` | checkpoint/early-stopping metric (`loss` or `auroc`) |
| `--attn_no_bias` | zero the anatomical prior (ablation) |
| `--attn_freeze_bias` | freeze the anatomical prior |
| `--amp` | mixed precision (off by default) |

## Evaluation

Evaluate the released checkpoint on the four external sets:

```bash
python inference.py \
  --model output_B+C_GR/e2e_best_model.pt \
  --datasets muse301 qinghaiai mimic ptbxl \
  --output_dir inference_results --device cuda:1
```

Single-record prediction:

```bash
python inference.py \
  --model output_B+C_GR/e2e_best_model.pt \
  --predict path/to/ecg.npz \
  --thresholds_file inference_results/muse301_metrics.json
```

## Results

With 2.68 M parameters and about 240 k training records, LeadGNet reaches a
mean AUROC of **0.9704** on the internal test set and
**0.8990 / 0.9127 / 0.8025 / 0.8214** on MUSE301, QinghaiAI, MIMIC and
PTB-XL, respectively. Per-class metrics are in `inference_results/`.

## Notes

- The data directories are ignored by `.gitignore`; do not commit patient
  data, labels, or raw caches.
- The default paths in the scripts are relative to this repository. When the
  data live elsewhere, pass `--ecg_preprocess_dir` and
  `--struct_labels_dir` explicitly.
- The final checkpoint is selected on validation AUROC and saved with
  `copy.deepcopy`, so it is the actual best epoch rather than the last one.
