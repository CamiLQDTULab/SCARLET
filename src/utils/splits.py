import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def make_stratified_split(y: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    """Stratified random train/validation split on the training section."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, val_idx = next(sss.split(np.zeros(len(y)), y))
    return np.sort(tr_idx), np.sort(val_idx)


def make_spatial_block_split(
    coords: np.ndarray,
    y: np.ndarray,
    n_blocks_x: int = 4,
    n_blocks_y: int = 4,
    val_frac: float = 0.2,
    seed: int = 42,
    max_trials: int = 200,
):
    """
    Spatially block-aware train/validation split on the training tissue section.

    Divides the spatial bounding box into an (n_blocks_x x n_blocks_y) grid of
    non-overlapping spatial tiles and assigns a subset of tiles to validation so that:
      1. Validation cells are spatially contiguous (minimizing spatial leakage across
         the train/val boundary compared with cell-level random splits), and
      2. Both classes are represented in train and validation with class prevalence
         as close as possible to the overall training section.

    Falls back to make_stratified_split only if spatial tiling cannot preserve both classes.
    """
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n_obs = len(y)

    x_edges = np.linspace(coords[:, 0].min(), coords[:, 0].max() + 1e-6, n_blocks_x + 1)
    y_edges = np.linspace(coords[:, 1].min(), coords[:, 1].max() + 1e-6, n_blocks_y + 1)

    bx = np.clip(np.digitize(coords[:, 0], x_edges) - 1, 0, n_blocks_x - 1)
    by = np.clip(np.digitize(coords[:, 1], y_edges) - 1, 0, n_blocks_y - 1)
    block_ids = bx * n_blocks_y + by

    non_empty = [b for b in np.unique(block_ids) if np.sum(block_ids == b) > 0]
    if len(non_empty) < 3:
        return make_stratified_split(y, val_frac=val_frac, seed=seed)

    target_val_n = int(round(n_obs * val_frac))
    overall_pos_rate = float(y.mean())
    rng = np.random.default_rng(seed)

    best_score = float("inf")
    best_val_mask = None

    for _ in range(max_trials):
        perm = rng.permutation(non_empty)
        chosen = []
        acc = 0
        for b in perm:
            cnt = int(np.sum(block_ids == b))
            if acc + cnt <= target_val_n * 1.35 or len(chosen) == 0:
                chosen.append(b)
                acc += cnt
            if acc >= target_val_n * 0.85:
                break

        val_mask = np.isin(block_ids, chosen)
        tr_mask = ~val_mask
        if tr_mask.sum() < 10 or val_mask.sum() < 10:
            continue
        if len(np.unique(y[tr_mask])) < 2 or len(np.unique(y[val_mask])) < 2:
            continue

        frac_err = abs(val_mask.mean() - val_frac)
        prev_err = abs(y[val_mask].mean() - overall_pos_rate)
        score = frac_err + 1.5 * prev_err
        if score < best_score:
            best_score = score
            best_val_mask = val_mask

    if best_val_mask is None:
        return make_stratified_split(y, val_frac=val_frac, seed=seed)

    tr_idx = np.where(~best_val_mask)[0]
    val_idx = np.where(best_val_mask)[0]
    return tr_idx, val_idx
