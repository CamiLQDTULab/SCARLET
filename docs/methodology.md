# SCARLET Methodology & Experimental Protocol

This document provides the complete technical specification of the **SCARLET** architecture, loss formulation, spatial graph construction, zero-leakage validation protocol, statistical testing, and explainability framework.

---

## 1. Model Architecture

Given an input gene expression matrix $X \in \mathbb{R}^{N \times G}$ and 2D spatial coordinates $C \in \mathbb{R}^{N \times 2}$ for $N$ cells/spots and $G$ genes, SCARLET combines two complementary branches:

### 1.1 Deep Spatial Branch (`SCARLETNet`)
1. **Post-Sigmoid `FeatureMaskLayer` (`src/model/feature_mask.py`):**
   - Learnable gene logits $m \in \mathbb{R}^G$ initialized at $m = \mathbf{0}$ so initial weights are $w_g = \sigma(m_g) = 0.5$.
   - Input gating: $\tilde{X}_{:, g} = X_{:, g} \cdot \sigma(m_g)$.
   - Trained with a dedicated learning rate (`mask_lr = 2e-2`) and post-sigmoid $L_1$ sparsity penalty $\mathcal{L}_{\text{mask}} = \lambda_{\text{L1}} \frac{1}{G} \sum_{g=1}^G \sigma(m_g)$ (`l1_lambda = 5e-2`).
2. **MLP Feature Encoder (`src/model/encoder.py`):**
   - Three fully connected layers ($G \to 1024 \to 512 \to 128$) with ReLU activations and `nn.Dropout(0.3)` (active strictly during training, deterministic at `eval()`).
3. **Two-Layer Sparse Graph Convolutional Network (`src/model/gcn.py`, `src/model/scarlet.py`):**
   - Two sparse message-passing layers ($128 \to 128 \to 128$) with ReLU and `nn.Dropout(0.2)`, followed by a linear classification head ($128 \to 2$).

### 1.2 Symmetric Normalized Spatial Graph (`src/utils/preprocessing.py`)
- Construct directed $k$-nearest neighbor adjacency $A$ in Euclidean coordinate space (`k = 5` default; sensitivity tested at `k ∈ {3, 5, 10, 15}`).
- Symmetrize and add self-loops: $A_{\text{sym}} = \max(A, A^\top) + I_N$.
- Apply symmetric degree normalization: $\hat{A} = D^{-1/2} A_{\text{sym}} D^{-1/2}$, stored as a `torch.sparse_coo_tensor` ($O(Nk)$ memory).
- Supports explicit negative-control modes: `symmetric=False` (asymmetric directed graph) and `shuffle_coords=True` (randomly permuted coordinates).

### 1.3 Corrected Class-Balanced Focal Loss (`src/training/losses.py`)
For each sample $i$ with target class $y_i \in \{0, 1\}$:
1. Compute unweighted cross-entropy $\text{CE}_i = -\log p_{i, y_i}$ and $p_{t, i} = \exp(-\text{CE}_i)$ clamped to $[10^{-7}, 1]$.
2. Multiply by the modulating factor and inverse-frequency class weight $\alpha_{y_i}$:
   $$\mathcal{L}_{\text{focal}} = \frac{1}{N} \sum_{i=1}^N \alpha_{y_i} (1 - p_{t, i})^\gamma \text{CE}_i, \qquad \gamma = 2.0$$
3. Total deep-branch objective: $\mathcal{L} = \mathcal{L}_{\text{focal}} + \lambda_{\text{L1}} \mathcal{L}_{\text{mask}}$.

### 1.4 Gradient Boosting Branch & Adaptive Probability Fusion (`src/training/train.py`, `src/inference/predict.py`)
- **LightGBM:** `n_estimators=500`, `learning_rate=0.05`, `num_leaves=128`, `subsample=0.8`, `colsample_bytree=0.8`, `class_weight="balanced"`, paired `random_state=seed`.
- **Fusion:** $p_i = \alpha \, p_i^{\text{deep}} + (1 - \alpha) \, p_i^{\text{lgbm}}$, with binary prediction $\hat{y}_i = \mathbb{I}(p_i \ge \tau)$.

---

## 2. Zero-Leakage Validation & Hyperparameter Selection

| Component | Protocol |
| :--- | :--- |
| **Train/Validation Split** | **$4\times 4$ Spatial-Block Validation** (`src/utils/splits.py`): partitions training coordinates into a $4\times 4$ spatial grid and holds out contiguous blocks (~20% of training cells, class-prevalence balanced over 200 random block draws) to prevent spatial autocorrelation leakage. |
| **Early Stopping** | Best deep-branch checkpoint selected by validation loss (`copy.deepcopy(state_dict)`). |
| **Joint $(\alpha, \tau)$ Tuning** | Grid search over $\alpha \in \{0.0, 0.1, \dots, 1.0\}$ and $\tau \in [0.05, 0.95]$ (step $0.01$) maximizing validation **Macro-F1** strictly on `val_idx`, then frozen for test evaluation. |
| **Refit & Test Evaluation** | Both branches are refitted on the full training section with the selected hyperparameters and evaluated once on the held-out test section. |

---

## 3. Evaluation Metrics & Statistical Testing (`src/evaluation/metrics.py`)

Every run enforces confusion-matrix conservation ($TN + FP + FN + TP = N_{\text{test}}$) and reports:
- **Thresholded metrics:** Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, Malignant-class Precision/Recall/F1, Specificity, and raw confusion counts (`TN, FP, FN, TP`).
- **Threshold-free & calibration metrics:** PR-AUC (`average_precision_score`), ROC-AUC, Brier Score, and 10-bin Expected Calibration Error (ECE).
- **Statistical significance:** Two-sided **paired Wilcoxon signed-rank test** across paired random seeds (10 seeds for ablation, 5 seeds for baselines and spatial controls).

---

## 4. Explainability & Biological Validation (`notebooks/05_explainability_shap_and_pathways.ipynb`)

1. **`FeatureMaskLayer` Cross-Seed Stability:** Pairwise Spearman correlation and Top-20 / Top-50 Jaccard overlap of post-sigmoid weights $w_g = \sigma(m_g)$ across 10 independent seeds.
2. **LightGBM Importance & TreeSHAP:** Gain/Split importance and exact `shap.TreeExplainer` values on held-out test cells.
3. **Ensemble-Level Attribution:** Exact linear decomposition matching the probability fusion rule: $\phi_g^{\text{ens}} = \alpha \, |\nabla_{x_g} p^{\text{deep}} \cdot x_g| + (1 - \alpha) \, |\phi_g^{\text{TreeSHAP}}|$.
4. **Branch Spatial Rescue Matrix:** Direct cell-level accounting of errors made by standalone LightGBM that are corrected by SCARLET's spatial branch (and vice versa).
5. **Pathway Enrichment:** `gseapy` Enrichr (`MSigDB_Hallmark_2020`, `GO_Biological_Process_2023`, `Reactome_2022`, FDR $< 0.05$) on top-50 stable ensemble genes.
