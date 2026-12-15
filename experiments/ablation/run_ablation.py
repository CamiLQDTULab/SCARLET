import os
import sys
import gc
import time
import argparse
import numpy as np
import pandas as pd
import torch
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.utils.seed import seed_everything
from src.utils.data_utils import extract_X_y
from src.utils.preprocessing import build_graph
from src.utils.splits import make_spatial_block_split, make_stratified_split
from src.model.scarlet import SCARLETNet
from src.training.train import train_scarlet, train_lgb
from src.inference.predict import predict_deep_proba, predict_lgb_proba, fuse_probabilities
from src.evaluation.metrics import (
    tune_threshold,
    tune_fusion_and_threshold,
    compute_full_metrics,
)

# 7 core ablation configurations (TODO #4 & Reviewer 1 Major #3)
ABLATION_CONFIGS = [
    "MLP",
    "MLP_Mask",
    "MLP_GCN",
    "LightGBM",
    "MLP_LightGBM",
    "MLP_GCN_LightGBM",
    "Full_SCARLET",
]


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def identify_boundary_mask(coords: np.ndarray, y: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Flag cells/spots located at tumor boundaries / heterogeneous microenvironments
    (where at least 1 of the k nearest spatial neighbors has the opposite class label).
    """
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(y))).fit(coords)
    _, idx = nn.kneighbors(coords)
    neigh_labels = y[idx[:, 1:]]  # exclude self
    frac_diff = (neigh_labels != y[:, None]).mean(axis=1)
    return frac_diff > 0.0


def evaluate_config_once(
    config_name: str,
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    coords_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    coords_test: np.ndarray,
    seed: int = 42,
    val_split: str = "spatial_block",
    val_frac: float = 0.2,
    k_neighbors: int = 5,
    symmetric_graph: bool = True,
    shuffle_graph: bool = False,
    epochs: int = 100,
    lr: float = 5e-4,
    mask_lr: float = 2e-2,
    l1_lambda: float = 5e-2,
    objective: str = "macro_f1",
    patience: int = 20,
):
    """
    Leakage-free single-seed execution for any of the 7 SCARLET ablation configs.
    1. Splits training section into (train_sub, val) with zero test involvement.
    2. Tunes threshold (and fusion weight alpha for ensemble configs) STRICTLY on val.
    3. Retrains on the full training section with val-selected early-stopping budget / alpha / threshold.
    4. Evaluates once on the untouched held-out test section (overall + boundary vs core).
    """
    seed_everything(seed)
    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()

    # Internal validation split strictly on training section
    if val_split == "spatial_block":
        tr_idx, val_idx = make_spatial_block_split(coords_train, y_train, val_frac=val_frac, seed=seed)
    else:
        tr_idx, val_idx = make_stratified_split(y_train, val_frac=val_frac, seed=seed)

    X_tr_df, y_tr = X_train_df.iloc[tr_idx], y_train[tr_idx]
    X_val_df, y_val = X_train_df.iloc[val_idx], y_train[val_idx]
    n_genes = X_train_df.shape[1]

    needs_deep = config_name != "LightGBM"
    needs_lgb = config_name in ("LightGBM", "MLP_LightGBM", "MLP_GCN_LightGBM", "Full_SCARLET")
    use_mask = config_name in ("MLP_Mask", "Full_SCARLET")
    use_gcn = config_name in ("MLP_GCN", "MLP_GCN_LightGBM", "Full_SCARLET")

    A_tr = A_val = A_full = A_test = None
    if use_gcn:
        A_tr = build_graph(coords_train[tr_idx], k=k_neighbors, symmetric=symmetric_graph, shuffle_coords=shuffle_graph, seed=seed)
        A_val = build_graph(coords_train[val_idx], k=k_neighbors, symmetric=symmetric_graph, shuffle_coords=shuffle_graph, seed=seed + 1000)
        A_full = build_graph(coords_train, k=k_neighbors, symmetric=symmetric_graph, shuffle_coords=shuffle_graph, seed=seed)
        A_test = build_graph(coords_test, k=k_neighbors, symmetric=symmetric_graph, shuffle_coords=shuffle_graph, seed=seed + 2000)

    # --- Step 1: Validation fit for hyperparameter / fusion / threshold selection ---
    deep_val_prob = lgb_val_prob = None
    best_lgb_iters = 500

    if needs_deep:
        seed_everything(seed)
        deep_val_m = SCARLETNet(n_genes=n_genes, n_classes=2, use_mask=use_mask, use_gcn=use_gcn)
        deep_val_m = train_scarlet(
            deep_val_m,
            X_tr_df.values,
            y_tr,
            A_tr,
            epochs=epochs,
            lr=lr,
            mask_lr=mask_lr,
            l1_lambda=l1_lambda,
            val_data=(X_val_df.values, y_val, A_val),
            patience=patience,
        )
        deep_val_prob = predict_deep_proba(deep_val_m, X_val_df.values, A=A_val)
        del deep_val_m
        clear_memory()

    if needs_lgb:
        lgb_val_m = train_lgb(X_tr_df, y_tr, X_val=X_val_df, y_val=y_val, seed=seed)
        best_lgb_iters = int(getattr(lgb_val_m, "best_iteration_", None) or 500)
        lgb_val_prob = predict_lgb_proba(lgb_val_m, X_val_df)
        del lgb_val_m

    if needs_deep and needs_lgb:
        best_alpha, best_t, best_val_score = tune_fusion_and_threshold(
            deep_val_prob, lgb_val_prob, y_val, objective=objective
        )
    elif needs_deep:
        best_alpha = 1.0
        best_t, best_val_score = tune_threshold(deep_val_prob, y_val, objective=objective)
    else:
        best_alpha = 0.0
        best_t, best_val_score = tune_threshold(lgb_val_prob, y_val, objective=objective)

    # --- Step 2: Retrain on FULL training section ---
    deep_final = lgb_final = None
    mask_weights = None

    if needs_deep:
        seed_everything(seed)
        deep_final = SCARLETNet(n_genes=n_genes, n_classes=2, use_mask=use_mask, use_gcn=use_gcn)
        deep_final = train_scarlet(
            deep_final,
            X_train_df.values,
            y_train,
            A_full,
            epochs=epochs,
            lr=lr,
            mask_lr=mask_lr,
            l1_lambda=l1_lambda,
        )
        mask_weights = deep_final.get_feature_weights()

    if needs_lgb:
        lgb_final = train_lgb(X_train_df, y_train, seed=seed, n_estimators=best_lgb_iters)

    train_time = time.perf_counter() - t0
    peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    # --- Step 3: Held-out test evaluation ---
    t_inf0 = time.perf_counter()
    if needs_deep and needs_lgb:
        deep_test_prob = predict_deep_proba(deep_final, X_test_df.values, A=A_test)
        lgb_test_prob = predict_lgb_proba(lgb_final, X_test_df)
        test_prob = fuse_probabilities(deep_test_prob, lgb_test_prob, alpha=best_alpha)
    elif needs_deep:
        test_prob = predict_deep_proba(deep_final, X_test_df.values, A=A_test)
    else:
        test_prob = predict_lgb_proba(lgb_final, X_test_df)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_time = time.perf_counter() - t_inf0

    metrics = compute_full_metrics(y_test, test_prob, threshold=best_t)
    metrics.update(
        {
            "Config": config_name,
            "Seed": seed,
            "Val_Split": val_split,
            "k_neighbors": k_neighbors,
            "Symmetric_Graph": symmetric_graph,
            "Shuffled_Graph": shuffle_graph,
            "Fusion_Alpha": best_alpha,
            "Val_Score": best_val_score,
            "LGB_Best_Iters": best_lgb_iters if needs_lgb else np.nan,
            "Train_Time_s": train_time,
            "Infer_Time_s": inf_time,
            "Peak_GPU_MB": peak_gpu_mb,
        }
    )

    # Boundary vs Core stratification (TODO #8)
    bmask = identify_boundary_mask(coords_test, y_test, k=10)
    if bmask.sum() > 10 and (~bmask).sum() > 10:
        b_met = compute_full_metrics(y_test[bmask], test_prob[bmask], threshold=best_t)
        c_met = compute_full_metrics(y_test[~bmask], test_prob[~bmask], threshold=best_t)
        metrics["Boundary_Macro_F1"] = b_met["Macro_F1"]
        metrics["Boundary_PR_AUC"] = b_met["PR_AUC"]
        metrics["Core_Macro_F1"] = c_met["Macro_F1"]
        metrics["Core_PR_AUC"] = c_met["PR_AUC"]
    else:
        metrics["Boundary_Macro_F1"] = np.nan
        metrics["Boundary_PR_AUC"] = np.nan
        metrics["Core_Macro_F1"] = np.nan
        metrics["Core_PR_AUC"] = np.nan

    del deep_final, lgb_final
    clear_memory()
    return metrics, test_prob, mask_weights


def main():
    parser = argparse.ArgumentParser(description="SCARLET 7-Variant Leakage-Free Ablation Study")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="results/ablation_v2")
    parser.add_argument("--num_runs", type=int, default=10)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--val_split", type=str, default="spatial_block", choices=["spatial_block", "stratified"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--k_neighbors", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    adata_tr = sc.read_h5ad(args.train_path)
    adata_te = sc.read_h5ad(args.test_path)

    X_train_df, y_train = extract_X_y(adata_tr)
    X_test_df, y_test = extract_X_y(adata_te)
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0.0)
    coords_train = np.asarray(adata_tr.obsm["spatial"], dtype=np.float32)
    coords_test = np.asarray(adata_te.obsm["spatial"], dtype=np.float32)

    raw_csv = os.path.join(args.out_dir, f"{args.dataset_name}_ablation_raw.csv")
    rows = pd.read_csv(raw_csv).to_dict("records") if os.path.exists(raw_csv) else []
    done_keys = {(r["Config"], int(r["Seed"])) for r in rows}

    for run_idx in range(args.num_runs):
        seed = args.base_seed + run_idx
        for cfg in ABLATION_CONFIGS:
            if (cfg, seed) in done_keys:
                print(f"[SKIP] {args.dataset_name} | {cfg} | seed={seed} already completed.")
                continue
            print(f"\n>>> Running {args.dataset_name} | {cfg} | seed={seed}")
            met, _, _ = evaluate_config_once(
                config_name=cfg,
                X_train_df=X_train_df,
                y_train=y_train,
                coords_train=coords_train,
                X_test_df=X_test_df,
                y_test=y_test,
                coords_test=coords_test,
                seed=seed,
                val_split=args.val_split,
                k_neighbors=args.k_neighbors,
                epochs=args.epochs,
            )
            met["Dataset"] = args.dataset_name
            rows.append(met)
            done_keys.add((cfg, seed))
            pd.DataFrame(rows).to_csv(raw_csv, index=False)
            print(
                f"    Acc={met['Accuracy']:.4f} | MacroF1={met['Macro_F1']:.4f} | "
                f"CancerF1={met['Cancer_F1']:.4f} | PRAUC={met['PR_AUC']:.4f} | "
                f"alpha={met['Fusion_Alpha']:.2f} | t={met['Threshold']:.2f}"
            )

    df = pd.DataFrame(rows)
    summary_cols = [
        "Accuracy", "Balanced_Accuracy", "Macro_F1",
        "Cancer_Precision", "Cancer_Recall", "Cancer_F1",
        "Specificity", "PR_AUC", "ROC_AUC", "ECE",
        "Boundary_Macro_F1", "Core_Macro_F1", "Fusion_Alpha", "Threshold",
    ]
    summary = df.groupby("Config")[summary_cols].agg(["mean", "std"])
    summary.to_csv(os.path.join(args.out_dir, f"{args.dataset_name}_ablation_summary.csv"))
    print(f"\nSaved summary to {args.out_dir}")


if __name__ == "__main__":
    main()
