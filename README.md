# SCARLET (Spatial Transcriptomics Cancer Prediction)

SCARLET is a powerful ensemble framework that combines Deep Graph Convolutional Networks (GCN) with Gradient Boosting (LightGBM) to accurately predict cancer cell types from Spatial Transcriptomics data.

## Project Structure

```text
SCARLET/
├── configs/                  # Configuration files
├── data/                     # Raw and processed datasets (.h5ad)
├── docs/                     # Documentation and methodology notes
├── experiments/              # Advanced experiments and benchmarks
│   ├── ablation/             # Ablation studies (GCN vs Non-GCN)
│   ├── baseline/             # Benchmark against SIMS and scBalance
│   └── rare_cell/            # Scripts for downsampling cancer cells
├── notebooks/                # Jupyter Notebooks for exploration
├── results/                  # Outputs (CSVs, figures, metrics)
├── scripts/                  # Executable scripts for running SCARLET
│   ├── preprocess_data.py    # Data preparation workflow
│   ├── train_scarlet.py      # Main end-to-end training pipeline
│   └── test_scarlet.py       # Independent inference script
└── src/                      # Core modularized source code
    ├── evaluation/           # Evaluation metrics and thresholds
    ├── inference/            # Prediction and ensemble logic
    ├── model/                # Architecture definitions (GCN, Encoder, etc.)
    ├── training/             # Training loops and loss functions
    └── utils/                # Seed setting, data extraction, graph building
```

## Environment Setup

To ensure reproducibility, we provide an `environment.yml` file to create a consistent Conda environment.

```bash
# Create the environment
conda env create -f environment.yml

# Activate the environment
conda activate scarlet_env
```

## Running SCARLET

### 1. Training the Main Model
Use the `scripts/train_scarlet.py` file to train and evaluate the model from the command line:

```bash
python scripts/train_scarlet.py \
    --train_path "data/processed_train.h5ad" \
    --test_path "data/processed_test.h5ad" \
    --cancer_cell_types "tumor" "malignant cell" "Epithelial" "EMT" \
    --seed 42 \
    --epochs 100
```
This script handles graph construction, simultaneous training of GCN and LightGBM branches, dynamic thresholding, and evaluation.

### 2. Running Baselines
To compare SCARLET against SIMS and scBalance models:

```bash
python experiments/baseline/run_baselines.py \
    --train_path "data/processed_train.h5ad" \
    --test_path "data/processed_test.h5ad" \
    --out_dir "results/baselines" \
    --runs 5
```

### 3. Running Ablation Study
To evaluate the contribution of individual components (GCN vs Non-GCN vs LightGBM):

```bash
python experiments/ablation/run_ablation.py \
    --train_path "data/processed_train.h5ad" \
    --test_path "data/processed_test.h5ad" \
    --out_dir "results/ablation"
```

### 4. Rare Cell / Imbalanced Data Experiment
To artificially reduce the percentage of cancer cells in a sample (e.g. down to 5%) and visualize the distribution:

```bash
python experiments/rare_cell/reduce_rare_cells.py \
    --file_name "lung9_rep2.h5ad" \
    --base_path "data/" \
    --reduction_target 0.05 \
    --grid_bins 30 \
    --iterations 10
```

---

## Reusing the Model Core in Python (API Guide)

For researchers who wish to integrate SCARLET into their own custom data pipelines, notebooks, or scripts, the architecture is fully modularized.

### Model Initialization
```python
import numpy as np
from src.model.scarlet import SCARLET_GCN

# Initialize SCARLET GCN
model = SCARLET_GCN(n_genes=X_train.shape[1], n_classes=2)
```

### Building the Spatial Graph
```python
from src.utils.preprocessing import build_graph
# adata must have spatial coordinates in adata.obsm['spatial']
A_train = build_graph(adata_train, k=5)
```

### Training the Ensemble
```python
from src.training.train import train_scarlet, train_lgb

gcn_model = train_scarlet(model, X_train, y_train, A_train, epochs=100)
lgb_model = train_lgb(X_train_df, y_train)
```

### Inference & Evaluation
```python
from src.inference.predict import ensemble_prob
from src.evaluation.metrics import tune_threshold_balanced

prob = ensemble_prob(gcn_model, lgb_model, X_test_np, X_test_df, A_test)
best_threshold = tune_threshold_balanced(prob, y_test, min_recall_cancer=0.90)
predictions = (prob[:, 1] > best_threshold).astype(int)
```

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
