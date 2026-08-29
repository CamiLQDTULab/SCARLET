import numpy as np
import scipy.sparse as sp
import torch
import matplotlib.pyplot as plt
from sklearn.neighbors import kneighbors_graph
from kneed import KneeLocator

def build_graph(adata, k=5):
    coords = adata.obsm["spatial"]

    A = kneighbors_graph(
        coords,
        n_neighbors=k,
        mode='connectivity',
        include_self=True
    )

    # Normalize sparse matrix
    A = A.astype(np.float32)

    rowsum = np.array(A.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum + 1e-8, -0.5)
    D_inv_sqrt = sp.diags(d_inv_sqrt)

    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    # Convert into torch sparse tensor
    A_coo = A_norm.tocoo()

    indices = torch.tensor(
        np.vstack((A_coo.row, A_coo.col)),
        dtype=torch.long
    )

    values = torch.tensor(A_coo.data, dtype=torch.float32)

    A_sparse = torch.sparse_coo_tensor(indices, values, A_coo.shape)

    return A_sparse

def auto_thresholds_qc(adata, exclude_patterns=None, plot=False, percent_fallback=0.01, max_knee_frac=0.20):
    """
    Automatically determines QC thresholds for min_genes and min_cells using the Knee Point method.
    Returns: (min_genes, min_cells)
    """
    n_obs = adata.n_obs

    # 1. Calculate min_genes (per cell)
    if sp.issparse(adata.X):
        n_genes = np.array((adata.X > 0).sum(axis=1)).flatten()
    else:
        n_genes = np.array((adata.X > 0).sum(axis=1)).flatten()

    n_genes_sorted = np.sort(n_genes)
    x = np.arange(len(n_genes_sorted))

    try:
        kl = KneeLocator(x, n_genes_sorted, curve='convex', direction='increasing')
        min_genes_knee = int(n_genes_sorted[kl.knee]) if kl.knee is not None else None
    except Exception:
        min_genes_knee = None

    min_genes_pct = int(np.percentile(n_genes, 5)) # Fallback to 5th percentile
    min_genes = min_genes_knee if (min_genes_knee is not None and min_genes_knee > 0) else min_genes_pct
    min_genes = max(1, int(min_genes))

    # 2. Calculate min_cells (per gene)
    if exclude_patterns:
        keep_idx = []
        var_names = np.array(adata.var_names)
        for i, name in enumerate(var_names):
            keep = True
            for p in exclude_patterns:
                if p in str(name):
                    keep = False
                    break
            if keep:
                keep_idx.append(i)
        
        if len(keep_idx) == 0:
            n_cells = (adata.X > 0).sum(axis=0)
        else:
            n_cells = (adata.X[:, keep_idx] > 0).sum(axis=0)
    else:
        n_cells = (adata.X > 0).sum(axis=0)

    if sp.issparse(n_cells):
        n_cells = np.asarray(n_cells).flatten()
    else:
        n_cells = np.array(n_cells).flatten()

    # Sort descending
    n_cells_sorted = np.sort(n_cells)[::-1]
    x2 = np.arange(len(n_cells_sorted))

    try:
        kl2 = KneeLocator(x2, n_cells_sorted, curve='convex', direction='decreasing')
        candidate = int(n_cells_sorted[kl2.knee]) if kl2.knee is not None else None
    except Exception:
        candidate = None

    fallback = max(3, int(np.ceil(percent_fallback * n_obs)))
    if candidate is None or candidate <= 0 or candidate > max_knee_frac * n_obs:
        min_cells = fallback
        use_knee = False
    else:
        min_cells = max(fallback, int(candidate))
        use_knee = True

    if plot:
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))

        axs[0].hist(n_genes, bins=80)
        axs[0].axvline(min_genes, color='red', linestyle='--', label=f'suggested={min_genes}')
        axs[0].set_title(f"n_genes per cell - suggested min_genes = {min_genes}")
        axs[0].set_xlabel("n_genes per cell")
        axs[0].legend()

        axs[1].hist(n_cells, bins=80)
        axs[1].set_yscale('log')
        axs[1].axvline(min_cells, color='red', linestyle='--', label=f'suggested={min_cells}')
        if candidate is not None and use_knee:
            axs[1].axvline(candidate, color='orange', linestyle=':', label=f'knee_candidate={candidate}')
        axs[1].set_title(f"n_cells per gene - suggested min_cells = {min_cells}")
        axs[1].set_xlabel("n_cells per gene")
        axs[1].legend()

        plt.tight_layout()
        plt.show()

    return int(min_genes), int(min_cells)
