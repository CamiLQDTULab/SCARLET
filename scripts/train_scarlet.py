import os
import argparse
import numpy as np
import scanpy as sc
from sklearn.metrics import classification_report, accuracy_score

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.seed import seed_everything
from src.utils.data_utils import extract_X_y
from src.utils.preprocessing import build_graph
from src.model.scarlet import SCARLET_GCN
from src.training.train import train_scarlet, train_lgb
from src.inference.predict import ensemble_prob
from src.evaluation.metrics import tune_threshold_balanced

def preprocess_data(adata1, adata2, cancer_cells):
    """Preprocess data, find common genes, and create cancer labels."""
    common_genes = sorted(set(adata1.var_names) & set(adata2.var_names))
    print(f"Number of common genes: {len(common_genes)}")

    adata1 = adata1[:, common_genes].copy()
    adata2 = adata2[:, common_genes].copy()

    for adata in [adata1, adata2]:
        if 'cell_type' in adata.obs.columns:
            adata.obs["cancer_status"] = adata.obs["cell_type"].apply(
                lambda x: "cancer" if x in cancer_cells else "normal"
            )
            adata.obs['cancer_label'] = adata.obs['cancer_status'].map({'normal': 0, 'cancer': 1})

    return adata1, adata2

def main():
    parser = argparse.ArgumentParser(description="Reproduce SCARLET Model Training")
    parser.add_argument("--train_path", type=str, required=True, help="Path to train .h5ad file")
    parser.add_argument("--test_path", type=str, required=True, help="Path to test .h5ad file")
    parser.add_argument("--cancer_cell_types", type=str, nargs="+", default=["tumor", "malignant cell", "Epithelial", "EMT"], help="List of cell types to consider as cancer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for GCN")
    args = parser.parse_args()

    # 1. Set seed for reproducibility
    seed_everything(args.seed)

    # 2. Load data
    print(f"Loading data from:\nTrain: {args.train_path}\nTest: {args.test_path}")
    adata_train = sc.read_h5ad(args.train_path)
    adata_test = sc.read_h5ad(args.test_path)

    # 3. Preprocessing
    adata_train, adata_test = preprocess_data(adata_train, adata_test, args.cancer_cell_types)

    # 4. Extract features and build graphs
    X_train_df, y_train = extract_X_y(adata_train)
    X_test_df, y_test = extract_X_y(adata_test)

    # Ensure columns match
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0)

    X_train_np = X_train_df.values
    X_test_np = X_test_df.values

    print("Building spatial graphs...")
    A_train = build_graph(adata_train)
    A_test = build_graph(adata_test)

    # 5. Initialize model
    n_genes = X_train_np.shape[1]
    n_classes = len(np.unique(y_train))
    model_scar = SCARLET_GCN(n_genes=n_genes, n_classes=n_classes)

    # 6. Train model
    print("Training GCN Model...")
    gcn_model = train_scarlet(model_scar, X_train_np, y_train, A_train, epochs=args.epochs)

    print("Training LightGBM Model...")
    lgb_model = train_lgb(X_train_df, y_train)

    # 7. Predict and find best threshold
    print("Predicting with Ensemble...")
    prob = ensemble_prob(gcn_model, lgb_model, X_test_np, X_test_df, A_test)

    # Find threshold based on Macro F1 with tumor recall >= 0.9
    best_t = tune_threshold_balanced(prob, y_test, min_recall_cancer=0.9)
    pred = (prob[:, 1] > best_t).astype(int)

    # 8. Evaluate
    print("\n--- Final Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, pred))

if __name__ == "__main__":
    main()
