import argparse
import numpy as np
import scanpy as sc
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.utils.preprocessing import auto_thresholds_qc

def get_thresholds(series, lower_percentile=1, upper_percentile=99):
    """Calculates thresholds based on percentiles to filter out outliers."""
    lower = np.percentile(series, lower_percentile)
    upper = np.percentile(series, upper_percentile)
    return lower, upper

def fit_scaler(adata, hvgs_only=True, clip_percentile=99.9):
    """Calculate mean, std and max clipping value for scaling."""
    if hvgs_only and 'highly_variable' in adata.var.columns:
        X = adata[:, adata.var['highly_variable']].X
    else:
        X = adata.X

    if hasattr(X, "toarray"):
        X = X.toarray()

    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1

    X_scaled = (X - means) / stds
    max_value = np.percentile(np.abs(X_scaled), clip_percentile)
    return means, stds, max_value

def apply_scaler(adata, means, stds, max_value, hvgs_only=False):
    """Apply standard scaling with clipping to AnnData."""
    if hvgs_only and 'highly_variable' in adata.var.columns:
        X = adata[:, adata.var['highly_variable']].X
    else:
        X = adata.X

    if hasattr(X, "toarray"):
        X = X.toarray()

    X_scaled = (X - means) / stds
    X_scaled = np.clip(X_scaled, -max_value, max_value)

    if hvgs_only and 'highly_variable' in adata.var.columns:
        adata[:, adata.var['highly_variable']].X = X_scaled
    else:
        adata.X = X_scaled

    return adata

def main():
    parser = argparse.ArgumentParser(description="Standardized Data Preprocessing Workflow")
    parser.add_argument("--train_in", type=str, required=True, help="Path to raw train .h5ad")
    parser.add_argument("--test_in", type=str, required=True, help="Path to raw test .h5ad")
    parser.add_argument("--train_out", type=str, required=True, help="Path to save processed train .h5ad")
    parser.add_argument("--test_out", type=str, required=True, help="Path to save processed test .h5ad")
    args = parser.parse_args()

    print("Loading data...")
    adata_train = sc.read_h5ad(args.train_in)
    adata_test = sc.read_h5ad(args.test_in)

    # 1. Quality Control & Filtering
    print("\n--- 1. Quality Control ---")
    exclude_patterns = ["Add-on", "control", "probe", "control_probe", "codeword"]
    
    print("Calculating automated thresholds (Knee Point)...")
    min_genes_tr, min_cells_tr = auto_thresholds_qc(adata_train, exclude_patterns=exclude_patterns, plot=False)
    sc.pp.filter_cells(adata_train, min_genes=min_genes_tr)
    sc.pp.filter_genes(adata_train, min_cells=min_cells_tr)

    min_genes_te, min_cells_te = auto_thresholds_qc(adata_test, exclude_patterns=exclude_patterns, plot=False)
    sc.pp.filter_cells(adata_test, min_genes=min_genes_te)
    sc.pp.filter_genes(adata_test, min_cells=min_cells_te)

    # Calculate QC metrics
    print("Calculating QC metrics...")
    for adata in [adata_train, adata_test]:
        adata.var['mt'] = adata.var_names.str.upper().str.startswith('MT-')
        sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

    # Filter out outlier cells based on total genes (1st to 99th percentile)
    for name, adata in [("Train", adata_train), ("Test", adata_test)]:
        g_low, g_high = get_thresholds(adata.obs['n_genes_by_counts'], 1, 99)
        filtered = adata[(adata.obs['n_genes_by_counts'] >= g_low) & (adata.obs['n_genes_by_counts'] <= g_high)].copy()
        if name == "Train":
            adata_train = filtered
        else:
            adata_test = filtered

    # 2. Normalization & Log Transformation
    print("\n--- 2. Log Transformation ---")
    sc.pp.log1p(adata_train)
    sc.pp.log1p(adata_test)

    # 3. Highly Variable Genes (HVG)
    print("\n--- 3. Highly Variable Genes ---")
    common_genes = adata_train.var_names.intersection(adata_test.var_names)
    adata_train = adata_train[:, common_genes].copy()
    adata_test = adata_test[:, common_genes].copy()

    # Find HVGs using custom thresholding based on the scratch notebook
    sc.pp.highly_variable_genes(adata_train, min_mean=0, max_mean=0.045, min_disp=0.001)
    
    hvg = adata_train.var_names[adata_train.var["highly_variable"]]
    hvg_common = hvg.intersection(adata_test.var_names)
    
    print(f"Number of common highly variable genes: {len(hvg_common)}")
    adata_train = adata_train[:, hvg_common].copy()
    adata_test = adata_test[:, hvg_common].copy()

    # 4. Scaling
    print("\n--- 4. Scaling Data ---")
    means, stds, max_val = fit_scaler(adata_train, hvgs_only=False)
    adata_train = apply_scaler(adata_train, means, stds, max_val, hvgs_only=False)
    adata_test = apply_scaler(adata_test, means, stds, max_val, hvgs_only=False)

    # 5. Dimensionality Reduction (PCA, UMAP, Clustering)
    print("\n--- 5. Dimensionality Reduction ---")
    sc.tl.pca(adata_train, svd_solver='randomized', n_comps=50)
    sc.pp.neighbors(adata_train, n_neighbors=20, n_pcs=50)
    sc.tl.umap(adata_train)
    sc.tl.leiden(adata_train, resolution=0.5, key_added='leiden')

    # Project Test Set onto PCA Space
    components = adata_train.varm['PCs']
    mean_val = adata_train.X.mean(axis=0)
    
    X_test = adata_test.X.toarray() if hasattr(adata_test.X, "toarray") else adata_test.X
    X_test_centered = X_test - mean_val
    adata_test.obsm['X_pca'] = np.dot(X_test_centered, components)

    # 6. Saving
    print(f"\nSaving processed data to:\n- {args.train_out}\n- {args.test_out}")
    adata_train.write(args.train_out)
    adata_test.write(args.test_out)
    print("Done!")

if __name__ == "__main__":
    main()
