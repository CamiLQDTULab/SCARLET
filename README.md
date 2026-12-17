# SCARLET: Single Cell Attentive Rare-celL Ensemble Tagger

**SCARLET** is an ensemble framework for malignant-cell annotation in Spatial Transcriptomics (ST) that combines:
1. A **post-sigmoid `FeatureMaskLayer`** ($w_g = \sigma(m_g) \in (0, 1)$ with $L_1$ sparsity regularization) for gene-level importance learning,
2. A **deep spatial MLP–GCN branch** over a symmetric normalized spatial $k$-NN graph ($D^{-1/2} A_{\text{sym}} D^{-1/2}$) trained with class-balanced **Focal Loss**, and
3. A **LightGBM** gradient-boosted decision tree branch, fused via validation-tuned probability weighting $p_i = \alpha p_i^{\text{deep}} + (1 - \alpha) p_i^{\text{lgbm}}$ and validation-tuned decision threshold $\tau$.

All preprocessing, feature selection, early stopping, fusion weighting ($\alpha$), and decision thresholding ($\tau$) are performed strictly **without test-set leakage** using **$4\times 4$ spatial-block validation** on the training section.

---

## Project Structure

```text
SCARLET/
├── data/
│   └── README.md                        # Dataset origins, sample independence, label & QC audit
├── docs/
│   ├── methodology.md                   # Complete architecture, math, validation & explainability spec
│   ├── label_and_split_audit.md         # Verified cross-patient vs within-patient & label audit
│   ├── SCARLET_Revision_Report_VN.tex   # Vietnamese scientific revision report (LaTeX source)
│   └── SCARLET_Revision_Report_VN.pdf   # Compiled Vietnamese scientific revision report (PDF)
├── experiments/
│   ├── ablation/run_ablation.py         # 7-config leakage-free ablation runner
│   ├── baseline/                        # Baseline comparison utilities
│   └── rare_cell/                       # Controlled imbalance & rare-cell utilities
├── notebooks/                           # Self-contained, reproducible 5-phase Colab GPU pipeline
│   ├── 01_audit_and_preprocess_raw_datasets.ipynb
│   ├── 02_scarlet_ablation_and_spatial_controls.ipynb
│   ├── 03_baselines_st_multimodal_and_cancer.ipynb
│   ├── 04_controlled_imbalance_and_loss_ablation.ipynb
│   └── 05_explainability_shap_and_pathways.ipynb
├── scripts/
│   ├── preprocess_data.py               # Zero-leakage preprocessing helper
│   ├── train_scarlet.py                 # End-to-end CLI training & evaluation script
│   └── test_scarlet.py                  # Standalone inference script
├── src/
│   ├── evaluation/metrics.py            # Validation-only (alpha, tau) tuning & full metric suite
│   ├── inference/predict.py             # Configurable probability fusion (alpha)
│   ├── model/
│   │   ├── feature_mask.py              # Post-sigmoid FeatureMaskLayer + L1 penalty
│   │   ├── encoder.py                   # MLP encoder with proper nn.Dropout
│   │   ├── gcn.py                       # Sparse GCN layer
│   │   └── scarlet.py                   # Unified SCARLETNet(use_mask, use_gcn)
│   ├── training/
│   │   ├── losses.py                    # Exact unweighted-pt FocalLoss + Weighted CE / CE
│   │   └── train.py                     # Dedicated mask_lr, early stopping & LightGBM trainer
│   └── utils/
│       ├── preprocessing.py             # Symmetric normalized k-NN graph & zero-leakage scalers
│       └── splits.py                    # 4x4 spatial-block & stratified validation splitters
├── environment.yml                      # Conda environment specification
└── requirements.txt                     # Pip requirements specification
```

---

## Environment Setup

### Option A: `pip` (Recommended for Python 3.10–3.13 / Google Colab)
```bash
pip install -r requirements.txt
```

### Option B: Conda
```bash
conda env create -f environment.yml
conda activate scarlet_env
```

*(Optional baseline packages used in Notebook 03 — `pytorch-tabnet`, `GraphST`, `POT`, `steamboat-bio`, `SpaHDmap`, `ikarus` — are installed automatically inside [03_baselines_st_multimodal_and_cancer.ipynb](notebooks/03_baselines_st_multimodal_and_cancer.ipynb).)*

---

## Reproducible 5-Phase Experimental Pipeline

All benchmark, ablation, spatial control, imbalance, and explainability experiments can be reproduced end-to-end via the five self-contained notebooks in `notebooks/` (tested on Google Colab Tesla T4 GPU with auto-resume checkpointing):

| Phase | Notebook | Description |
| :---: | :--- | :--- |
| **1** | [`01_audit_and_preprocess_raw_datasets.ipynb`](notebooks/01_audit_and_preprocess_raw_datasets.ipynb) | Audits raw `.h5ad` files, donor independence, CRC pathologist H&E concordance, and generates zero-leakage preprocessed train/test pairs from raw integer counts. |
| **2** | [`02_scarlet_ablation_and_spatial_controls.ipynb`](notebooks/02_scarlet_ablation_and_spatial_controls.ipynb) | 7-configuration ablation (10 paired seeds × 5 datasets = 350 runs), 8 spatial controls (`k ∈ {3,5,10,15}`, asymmetric graph, shuffled coordinates, tumor boundary vs core = 200 runs), paired Wilcoxon tests, and 10-seed post-sigmoid `FeatureMaskLayer` weights. |
| **3** | [`03_baselines_st_multimodal_and_cancer.ipynb`](notebooks/03_baselines_st_multimodal_and_cancer.ipynb) | Matched-protocol comparison against 8 baselines: `PCA+MLP`, `SIMS (TabNet)`, `scBalance`, `GraphST+MLP` (CRC), `SparseGraphST+MLP`, `Steamboat+MLP`, `SpaHDmap+MLP` (multimodal H&E+Visium on CRC), and `ikarus`. |
| **4** | [`04_controlled_imbalance_and_loss_ablation.ipynb`](notebooks/04_controlled_imbalance_and_loss_ablation.ipynb) | Controlled test-prevalence sweep (1%–95%), train-prevalence sweep (5%–20% & original), and loss ablation (`Focal` vs `Weighted CE` vs `CE`). |
| **5** | [`05_explainability_shap_and_pathways.ipynb`](notebooks/05_explainability_shap_and_pathways.ipynb) | 10-seed `FeatureMask` rank stability (Spearman & Top-20/50 Jaccard), LightGBM Gain/Split + `TreeSHAP`, Full SCARLET Ensemble Attribution, Branch Spatial Rescue Matrix, and `Enrichr` pathway enrichment (`GO BP`, `Reactome`, `MSigDB Hallmarks`). |

---

## Running SCARLET from the Command Line

### 1. End-to-End Training & Evaluation (Zero-Leakage Protocol)
```bash
python scripts/train_scarlet.py \
    --train_path "data/Lung_A_train.h5ad" \
    --test_path "data/Lung_A_test.h5ad" \
    --cancer_cell_types "tumor" "malignant cell" \
    --seed 42 \
    --epochs 100
```

### 2. Running the 7-Configuration Ablation Study
```bash
python experiments/ablation/run_ablation.py \
    --train_path "data/CRC_train.h5ad" \
    --test_path "data/CRC_test.h5ad" \
    --out_dir "results/ablation"
```

---

## Python API Guide (Zero-Leakage Usage)

```python
import numpy as np
from src.model.scarlet import SCARLETNet
from src.utils.preprocessing import build_graph
from src.utils.splits import make_spatial_block_split
from src.training.train import train_scarlet, train_lgb
from src.inference.predict import predict_deep_prob, ensemble_prob
from src.evaluation.metrics import tune_fusion_and_threshold, compute_full_metrics

# 1. Split training section via 4x4 spatial-block validation (no test leakage)
tr_idx, val_idx = make_spatial_block_split(coords_train, y_train, seed=42)

# 2. Build symmetric normalized spatial k-NN graphs
A_tr = build_graph(coords_train[tr_idx], k=5, symmetric=True)
A_val = build_graph(coords_train[val_idx], k=5, symmetric=True)
A_test = build_graph(coords_test, k=5, symmetric=True)

# 3. Train deep spatial branch & LightGBM on train_sub and tune (alpha, threshold) on val
deep_val_model = SCARLETNet(n_genes=X_train.shape[1], use_mask=True, use_gcn=True)
deep_val_model = train_scarlet(deep_val_model, X_train[tr_idx], y_train[tr_idx], A_tr, epochs=100, seed=42)
lgb_val_model = train_lgb(X_train_df.iloc[tr_idx], y_train[tr_idx], seed=42)

p_deep_val = predict_deep_prob(deep_val_model, X_train[val_idx], A_val)
p_lgb_val = lgb_val_model.predict_proba(X_train_df.iloc[val_idx])
best_alpha, best_thr, val_macro_f1 = tune_fusion_and_threshold(p_deep_val, p_lgb_val, y_train[val_idx])

# 4. Refit on full training section and evaluate strictly on held-out test section
A_full = build_graph(coords_train, k=5, symmetric=True)
deep_full = train_scarlet(SCARLETNet(X_train.shape[1]), X_train, y_train, A_full, epochs=100, seed=42)
lgb_full = train_lgb(X_train_df, y_train, seed=42)

p_test = ensemble_prob(deep_full, lgb_full, X_test, X_test_df, A_test, alpha=best_alpha)
metrics = compute_full_metrics(y_test, p_test, threshold=best_thr)
print(metrics)
```

---

## Documentation

- **Methodology & Hyperparameters:** [`docs/methodology.md`](docs/methodology.md)
- **Dataset & Label Independence Audit:** [`data/README.md`](data/README.md) and [`docs/label_and_split_audit.md`](docs/label_and_split_audit.md)
- **Full Revision Report (Vietnamese):** [`docs/SCARLET_Revision_Report_VN.pdf`](docs/SCARLET_Revision_Report_VN.pdf)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
