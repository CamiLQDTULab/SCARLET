import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, prob_pos: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniformly spaced probability bins."""
    y_true = np.asarray(y_true, dtype=np.int64)
    prob_pos = np.asarray(prob_pos, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (prob_pos >= lo) & (prob_pos <= hi)
        else:
            mask = (prob_pos >= lo) & (prob_pos < hi)
        if np.any(mask):
            acc_bin = y_true[mask].mean()
            conf_bin = prob_pos[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_full_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """
    Compute the complete, internally consistent metric suite required by Reviewers 1 & 2.

    Every thresholded metric (accuracy, balanced_accuracy, macro/per-class P/R/F1,
    specificity, and 2x2 confusion matrix) is derived from the EXACT same binary
    prediction vector `pred = (p_pos >= threshold)`, with mathematical consistency checks.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    prob_pos = prob[:, 1] if prob.ndim == 2 else prob
    pred = (prob_pos >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    assert tn + fp + fn + tp == len(y_true), "Confusion matrix counts do not sum to N!"

    acc = float(accuracy_score(y_true, pred))
    assert abs(acc - (tp + tn) / len(y_true)) < 1e-12, "Accuracy mismatch vs confusion matrix!"

    bal_acc = float(balanced_accuracy_score(y_true, pred))
    macro_p = float(precision_score(y_true, pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, pred, average="macro", zero_division=0))

    cancer_p = float(precision_score(y_true, pred, pos_label=1, zero_division=0))
    cancer_r = float(recall_score(y_true, pred, pos_label=1, zero_division=0))
    cancer_f1 = float(f1_score(y_true, pred, pos_label=1, zero_division=0))

    normal_p = float(precision_score(y_true, pred, pos_label=0, zero_division=0))
    normal_r = float(recall_score(y_true, pred, pos_label=0, zero_division=0))
    normal_f1 = float(f1_score(y_true, pred, pos_label=0, zero_division=0))

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, prob_pos)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_true, prob_pos)) if has_both else float("nan")
    brier = float(brier_score_loss(y_true, prob_pos))
    ece = expected_calibration_error(y_true, prob_pos, n_bins=10)

    return {
        "Accuracy": acc,
        "Balanced_Accuracy": bal_acc,
        "Macro_Precision": macro_p,
        "Macro_Recall": macro_r,
        "Macro_F1": macro_f1,
        "Cancer_Precision": cancer_p,
        "Cancer_Recall": cancer_r,
        "Cancer_F1": cancer_f1,
        "Normal_Precision": normal_p,
        "Specificity": normal_r,
        "Normal_F1": normal_f1,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Brier_Score": brier,
        "ECE": ece,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Threshold": float(threshold),
    }


def tune_threshold(
    prob,
    y_val,
    objective: str = "macro_f1",
    min_recall_cancer: float = None,
    grid: np.ndarray = None,
) -> tuple:
    """
    Tune binary decision threshold STRICTLY on validation predictions (NEVER y_test!).
    Returns (best_threshold, best_val_score).
    """
    y_val = np.asarray(y_val, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    prob_pos = prob[:, 1] if prob.ndim == 2 else prob

    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)

    best_t = 0.5
    best_score = -1.0

    for t in grid:
        pred = (prob_pos >= t).astype(np.int64)
        if min_recall_cancer is not None:
            rec_c = recall_score(y_val, pred, pos_label=1, zero_division=0)
            if rec_c < min_recall_cancer:
                continue

        if objective == "macro_f1":
            score = f1_score(y_val, pred, average="macro", zero_division=0)
        elif objective == "cancer_f1":
            score = f1_score(y_val, pred, pos_label=1, zero_division=0)
        elif objective == "balanced_accuracy":
            score = balanced_accuracy_score(y_val, pred)
        else:
            raise ValueError(f"Unknown objective: {objective}")

        if score > best_score:
            best_score = float(score)
            best_t = float(t)

    # Fallback if min_recall_cancer constraint was infeasible on validation
    if best_score < 0 and min_recall_cancer is not None:
        return tune_threshold(prob, y_val, objective=objective, min_recall_cancer=None, grid=grid)

    return best_t, best_score


def tune_fusion_and_threshold(
    deep_val_prob,
    lgb_val_prob,
    y_val,
    alphas: np.ndarray = None,
    objective: str = "macro_f1",
    min_recall_cancer: float = None,
    threshold_grid: np.ndarray = None,
) -> tuple:
    """
    Jointly select fusion weight alpha in [0, 1] and decision threshold tau
    STRICTLY on validation data, matching Methods Eq. (20)-(21).

    Returns (best_alpha, best_threshold, best_val_score).
    """
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 21)

    best_alpha = 0.5
    best_t = 0.5
    best_score = -1.0

    for alpha in alphas:
        fused = float(alpha) * np.asarray(deep_val_prob, dtype=np.float64) + (
            1.0 - float(alpha)
        ) * np.asarray(lgb_val_prob, dtype=np.float64)
        t, score = tune_threshold(
            fused,
            y_val,
            objective=objective,
            min_recall_cancer=min_recall_cancer,
            grid=threshold_grid,
        )
        if score > best_score:
            best_score = float(score)
            best_alpha = float(alpha)
            best_t = float(t)

    return best_alpha, best_t, best_score


def tune_threshold_balanced(prob, y_val, min_recall_cancer: float = 0.9) -> float:
    """Backwards-compatible wrapper for validation-only threshold tuning."""
    best_t, best_score = tune_threshold(
        prob, y_val, objective="macro_f1", min_recall_cancer=min_recall_cancer
    )
    print(f"Best validation threshold: {best_t:.2f} | Best validation Macro-F1: {best_score:.4f}")
    return best_t
