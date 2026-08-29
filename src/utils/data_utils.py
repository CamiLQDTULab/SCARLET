import numpy as np
import pandas as pd
import torch
from scipy import sparse

def compute_class_weights(labels):
    unique, counts = np.unique(labels, return_counts=True)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(unique)  # normalize
    return torch.tensor(weights, dtype=torch.float32)

def extract_X_y(adata):
    X = adata.X

    if sparse.issparse(X):
        X = X.toarray()

    X = X.astype(np.float32)

    # Convert to DataFrame to keep gene names
    X = pd.DataFrame(
        X,
        columns=adata.var_names,
        index=adata.obs_names
    )

    y = adata.obs["cancer_label"].values.astype(np.int64)

    return X, y
