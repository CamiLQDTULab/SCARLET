import os
import sys
import json
import argparse
import numpy as np
import scanpy as sc

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.utils.seed import seed_everything
from src.utils.data_utils import extract_X_y
from src.utils.preprocessing import build_graph
from src.utils.splits import make_spatial_block_split, make_stratified_split
from src.model.scarlet import SCARLETNet
from src.training.train import train_scarlet, train_lgb
from src.inference.predict import predict_deep_proba, predict_lgb_proba, fuse_probabilities
from src.evaluation.metrics import tune_fusion_and_threshold, compute_full_metrics


def assign_binary_labels(adata, cancer_cell_types):
    if "cancer_label" not in adata.obs.columns:
        if "cell_type" not in adata.obs.columns:
            raise ValueError("AnnData must contain either 'cancer_label' or 'cell_type' in .obs")
        adata.obs["cancer_status"] = adata.obs["cell_type"].apply(
            lambda x: "cancer" if x in cancer_cell_types else "normal"
        )
        adata.obs["cancer_label"] = adata.obs["cancer_status"].map({"normal": 0, "cancer": 1}).astype(int)
    return adata


def main():
    parser = argparse.ArgumentParser(description="Leakage-Free SCARLET Training & Evaluation")
    parser.add_argument("--train_path", type=str, required=True, help="Path to processed train .h5ad")
    parser.add_argument("--test_path", type=str, required=True, help="Path to processed test .h5ad")
    parser.add_argument("--cancer_cell_types", type=str, nargs="+", default=["tumor", "malignant cell"])
    parser.add_argument("--val_split", type=str, choices=["spatial_block", "stratified"], default="spatial_block")
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--k_neighbors", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mask_lr", type=float, default=2e-2)
    parser.add_argument("--l1_lambda", type=float, default=5e-2)
    parser.add_argument("--objective", type=str, choices=["macro_f1", "cancer_f1", "balanced_accuracy"], default="macro_f1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)

    adata_train = assign_binary_labels(sc.read_h5ad(args.train_path), args.cancer_cell_types)
    adata_test = assign_binary_labels(sc.read_h5ad(args.test_path), args.cancer_cell_types)

    common_genes = sorted(set(adata_train.var_names) & set(adata_test.var_names))
    adata_train = adata_train[:, common_genes].copy()
    adata_test = adata_test[:, common_genes].copy()

    X_train_full_df, y_train_full = extract_X_y(adata_train)
    X_test_df, y_test = extract_X_y(adata_test)
    X_test_df = X_test_df.reindex(columns=X_train_full_df.columns, fill_value=0.0)

    # 1. Leakage-free internal train/val split on the training section ONLY
    if args.val_split == "spatial_block" and "spatial" in adata_train.obsm:
        tr_idx, val_idx = make_spatial_block_split(
            adata_train.obsm["spatial"], y_train_full, val_frac=args.val_frac, seed=args.seed
        )
    else:
        tr_idx, val_idx = make_stratified_split(y_train_full, val_frac=args.val_frac, seed=args.seed)

    print(
        f"Split ({args.val_split}): train_sub={len(tr_idx)} (pos={y_train_full[tr_idx].mean():.3f}), "
        f"val={len(val_idx)} (pos={y_train_full[val_idx].mean():.3f}), "
        f"held-out test={len(y_test)} (pos={y_test.mean():.3f})"
    )

    # Inductive spatial graphs (ZERO edges between train_sub, val, and test)
    A_tr = build_graph(adata_train.obsm["spatial"][tr_idx], k=args.k_neighbors, symmetric=True)
    A_val = build_graph(adata_train.obsm["spatial"][val_idx], k=args.k_neighbors, symmetric=True)
    A_train_full = build_graph(adata_train.obsm["spatial"], k=args.k_neighbors, symmetric=True)
    A_test = build_graph(adata_test.obsm["spatial"], k=args.k_neighbors, symmetric=True)

    X_tr_df, y_tr = X_train_full_df.iloc[tr_idx], y_train_full[tr_idx]
    X_val_df, y_val = X_train_full_df.iloc[val_idx], y_train_full[val_idx]

    # 2. Fit both branches on train_sub and tune (alpha, threshold) STRICTLY on val
    n_genes = X_tr_df.shape[1]
    deep_val_model = SCARLETNet(n_genes=n_genes, n_classes=2, use_mask=True, use_gcn=True)
    deep_val_model = train_scarlet(
        deep_val_model,
        X_tr_df.values,
        y_tr,
        A_tr,
        epochs=args.epochs,
        lr=args.lr,
        mask_lr=args.mask_lr,
        l1_lambda=args.l1_lambda,
        val_data=(X_val_df.values, y_val, A_val),
        patience=20,
        verbose=True,
    )
    lgb_val_model = train_lgb(X_tr_df, y_tr, X_val=X_val_df, y_val=y_val, seed=args.seed)

    deep_val_prob = predict_deep_proba(deep_val_model, X_val_df.values, A=A_val)
    lgb_val_prob = predict_lgb_proba(lgb_val_model, X_val_df)

    best_alpha, best_t, best_val_score = tune_fusion_and_threshold(
        deep_val_prob, lgb_val_prob, y_val, objective=args.objective
    )
    print(f"Validation-selected alpha={best_alpha:.2f}, threshold={best_t:.2f} (val {args.objective}={best_val_score:.4f})")

    # 3. Retrain on full training section using validation-selected hyperparameters
    seed_everything(args.seed)
    deep_final = SCARLETNet(n_genes=n_genes, n_classes=2, use_mask=True, use_gcn=True)
    deep_final = train_scarlet(
        deep_final,
        X_train_full_df.values,
        y_train_full,
        A_train_full,
        epochs=args.epochs,
        lr=args.lr,
        mask_lr=args.mask_lr,
        l1_lambda=args.l1_lambda,
        verbose=False,
    )
    best_lgb_iters = getattr(lgb_val_model, "best_iteration_", None) or 500
    lgb_final = train_lgb(X_train_full_df, y_train_full, seed=args.seed, n_estimators=best_lgb_iters)

    # 4. Single untouched evaluation on held-out test section
    deep_test_prob = predict_deep_proba(deep_final, X_test_df.values, A=A_test)
    lgb_test_prob = predict_lgb_proba(lgb_final, X_test_df)
    fused_test_prob = fuse_probabilities(deep_test_prob, lgb_test_prob, alpha=best_alpha)

    metrics = compute_full_metrics(y_test, fused_test_prob, threshold=best_t)
    metrics["Fusion_Alpha"] = best_alpha
    metrics["Val_Objective_Score"] = best_val_score

    print("\n--- Held-Out Test Evaluation (Zero Leakage) ---")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}" if isinstance(v, float) else f"  {k:20s}: {v}")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {args.out_json}")


if __name__ == "__main__":
    main()
