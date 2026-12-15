import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import kneighbors_graph


def build_graph(
    adata_or_coords,
    k: int = 5,
    symmetric: bool = True,
    add_self_loops: bool = True,
    shuffle_coords: bool = False,
    seed: int = 42,
) -> torch.Tensor:
    """
    Construct normalized spatial kNN adjacency matrix as a PyTorch sparse COO tensor.

    Matches Methods Eq. (9)-(11) when symmetric=True and add_self_loops=True:
      A_ij = 1 if j in N_k(i) or i in N_k(j)  (k nearest *other* neighbors, OR-symmetrized)
      A_bar = A + I_N
      A_tilde = D_bar^{-1/2} A_bar D_bar^{-1/2}

    Set symmetric=False for legacy directed kNN ablation; set shuffle_coords=True
    for randomized spatial topology control (TODO #8).
    """
    if hasattr(adata_or_coords, "obsm"):
        coords = np.asarray(adata_or_coords.obsm["spatial"], dtype=np.float32)
    else:
        coords = np.asarray(adata_or_coords, dtype=np.float32)

    n_obs = coords.shape[0]
    if n_obs == 0:
        raise ValueError("Cannot build spatial graph for empty coordinates.")

    if shuffle_coords:
        rng = np.random.default_rng(seed)
        coords = coords[rng.permutation(n_obs)]

    eff_k = min(k, max(1, n_obs - 1))

    if symmetric:
        # k nearest *other* neighbors, then OR-symmetrize, then add self-loops
        A = kneighbors_graph(
            coords,
            n_neighbors=eff_k,
            mode="connectivity",
            include_self=False,
        ).astype(np.float32)
        A = A.maximum(A.T)
        if add_self_loops:
            A = A + sp.eye(n_obs, dtype=np.float32, format="csr")
    else:
        # Legacy asymmetric mode: include_self=True with k total neighbors
        A = kneighbors_graph(
            coords,
            n_neighbors=min(k, n_obs),
            mode="connectivity",
            include_self=add_self_loops,
        ).astype(np.float32)

    # Symmetric degree normalization: D^{-1/2} A D^{-1/2}
    rowsum = np.asarray(A.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(rowsum + 1e-8, -0.5).astype(np.float32)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    A_norm = (D_inv_sqrt @ A @ D_inv_sqrt).tocoo()

    indices = torch.tensor(
        np.vstack((A_norm.row, A_norm.col)),
        dtype=torch.long,
    )
    values = torch.tensor(A_norm.data, dtype=torch.float32)
    A_sparse = torch.sparse_coo_tensor(indices, values, A_norm.shape).coalesce()
    return A_sparse


def get_raw_counts_matrix(adata):
    """
    Safely retrieve raw counts from AnnData, avoiding double log1p.
    Prefers adata.layers['counts'] if available, otherwise adata.raw.X, otherwise adata.X.
    Returns (matrix, source_name, is_integer_like).
    """
    if "counts" in adata.layers:
        X = adata.layers["counts"]
        src = "layers['counts']"
    elif adata.raw is not None and adata.raw.shape == adata.shape:
        X = adata.raw.X
        src = "adata.raw.X"
    else:
        X = adata.X
        src = "adata.X"

    sample = X[: min(200, X.shape[0])]
    if sp.issparse(sample):
        vals = sample.data
    else:
        vals = np.asarray(sample).ravel()
    is_int_like = bool(vals.size > 0 and np.allclose(vals, np.round(vals), atol=1e-4) and vals.min() >= 0)
    return X, src, is_int_like


def fit_standard_scaler(X: np.ndarray, clip_percentile: float = 99.9):
    """Fit zero-leakage z-score scaler strictly on training expression matrix."""
    X = np.asarray(X, dtype=np.float32)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds < 1e-8] = 1.0
    X_scaled = (X - means) / stds
    max_val = float(np.percentile(np.abs(X_scaled), clip_percentile)) if clip_percentile is not None else None
    return means, stds, max_val


def transform_standard_scaler(X: np.ndarray, means: np.ndarray, stds: np.ndarray, max_val: float = None) -> np.ndarray:
    """Apply train-fitted z-score scaler to any matrix (train, val, or test)."""
    X = np.asarray(X, dtype=np.float32)
    X_scaled = (X - means) / stds
    if max_val is not None:
        X_scaled = np.clip(X_scaled, -max_val, max_val)
    return X_scaled.astype(np.float32)


def preprocess_train_test_clean(
    adata_train,
    adata_test,
    target_sum: float = 1e4,
    is_targeted_panel: bool = False,
    n_top_genes: int = 2000,
    min_genes_per_cell: int = 10,
    min_cells_per_gene: int = 10,
    clip_percentile: float = 99.9,
):
    """
    Zero-leakage preprocessing pipeline starting from raw counts:
      1. Extract raw counts cleanly (prevents double log1p on NicheCompass files).
      2. Align to shared gene vocabulary BEFORE any statistical filtering.
      3. Filter cells with < min_genes_per_cell independently per slide (no cross-slide leakage).
      4. Filter genes with >= min_cells_per_gene strictly on TRAIN, then apply to TEST.
      5. Apply normalize_total(target_sum) + log1p independently per cell (only if raw counts).
      6. If not a targeted panel, select top n_top_genes HVGs strictly on TRAIN, then apply to TEST.
      7. Fit StandardScaler + clipping strictly on TRAIN, then transform both TRAIN and TEST.

    Returns (adata_tr_proc, adata_te_proc, prep_metadata).
    """
    import scanpy as sc

    tr = adata_train.copy()
    te = adata_test.copy()

    # 1. Recover raw counts if available
    X_tr, src_tr, int_tr = get_raw_counts_matrix(tr)
    X_te, src_te, int_te = get_raw_counts_matrix(te)
    tr.X = X_tr.copy()
    te.X = X_te.copy()

    # 2. Restrict to shared gene vocabulary (e.g., identical panel / genome annotation)
    shared_genes = tr.var_names.intersection(te.var_names)
    tr = tr[:, shared_genes].copy()
    te = te[:, shared_genes].copy()

    # 3. Basic cell QC (per-cell threshold, no distribution leakage)
    if min_genes_per_cell > 0:
        sc.pp.filter_cells(tr, min_genes=min_genes_per_cell)
        sc.pp.filter_cells(te, min_genes=min_genes_per_cell)

    # 4. Gene QC strictly on TRAIN
    if min_cells_per_gene > 0:
        gene_counts = np.asarray((tr.X > 0).sum(axis=0)).ravel()
        keep_genes = tr.var_names[gene_counts >= min_cells_per_gene]
        tr = tr[:, keep_genes].copy()
        te = te[:, keep_genes].copy()

    # 5. Library-size normalization + log1p (only if raw count data)
    did_norm_log = False
    if int_tr and int_te:
        sc.pp.normalize_total(tr, target_sum=target_sum)
        sc.pp.log1p(tr)
        sc.pp.normalize_total(te, target_sum=target_sum)
        sc.pp.log1p(te)
        did_norm_log = True

    # Store unscaled log-normalized expression in layer for baselines needing log1p counts
    tr.layers["log1p"] = tr.X.copy()
    te.layers["log1p"] = te.X.copy()

    # 6. HVG selection strictly on TRAIN for whole-transcriptome platforms
    if (not is_targeted_panel) and (n_top_genes is not None) and (tr.n_vars > n_top_genes):
        sc.pp.highly_variable_genes(tr, n_top_genes=n_top_genes, flavor="seurat")
        hvg_genes = tr.var_names[tr.var["highly_variable"]]
        tr = tr[:, hvg_genes].copy()
        te = te[:, hvg_genes].copy()

    # 7. Z-score scaling fitted strictly on TRAIN
    X_tr_dense = tr.X.toarray() if sp.issparse(tr.X) else np.asarray(tr.X)
    X_te_dense = te.X.toarray() if sp.issparse(te.X) else np.asarray(te.X)
    means, stds, max_val = fit_standard_scaler(X_tr_dense, clip_percentile=clip_percentile)
    tr.X = transform_standard_scaler(X_tr_dense, means, stds, max_val)
    te.X = transform_standard_scaler(X_te_dense, means, stds, max_val)

    meta = {
        "raw_source_train": src_tr,
        "raw_source_test": src_te,
        "was_integer_counts": bool(int_tr and int_te),
        "applied_normalize_total_log1p": did_norm_log,
        "is_targeted_panel": is_targeted_panel,
        "n_genes_final": int(tr.n_vars),
        "n_train_cells": int(tr.n_obs),
        "n_test_cells": int(te.n_obs),
        "scaler_clip_max": max_val,
    }
    return tr, te, meta
