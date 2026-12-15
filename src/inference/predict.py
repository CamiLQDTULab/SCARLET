import numpy as np
import torch


def predict_deep_proba(deep_model, X_np, A=None, device=None) -> np.ndarray:
    """Predict class probabilities from the SCARLET deep branch with eval mode enforced."""
    if device is None:
        device = next(deep_model.parameters()).device

    deep_model.eval()
    X_t = torch.tensor(np.asarray(X_np, dtype=np.float32), dtype=torch.float32, device=device)
    A_t = A.to(device) if (A is not None and getattr(deep_model, "use_gcn", True)) else None

    with torch.no_grad():
        logits, _ = deep_model(X_t, A_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def predict_lgb_proba(lgb_model, X_df) -> np.ndarray:
    """Predict class probabilities from the LightGBM branch."""
    return np.asarray(lgb_model.predict_proba(X_df), dtype=np.float64)


def fuse_probabilities(deep_prob: np.ndarray, lgb_prob: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Soft probability fusion: p = alpha * p_deep + (1 - alpha) * p_lgbm (Methods Eq. 20)."""
    return float(alpha) * np.asarray(deep_prob, dtype=np.float64) + (1.0 - float(alpha)) * np.asarray(lgb_prob, dtype=np.float64)


def ensemble_prob(deep_model, lgb_model, X_np, X_df, A=None, alpha: float = 0.5) -> np.ndarray:
    """Compute fused probability matrix for SCARLET ensemble."""
    deep_prob = predict_deep_proba(deep_model, X_np, A=A)
    lgb_prob = predict_lgb_proba(lgb_model, X_df)
    return fuse_probabilities(deep_prob, lgb_prob, alpha=alpha)


def ensemble_predict(deep_model, lgb_model, X_np, X_df, A=None, alpha: float = 0.5, threshold: float = 0.5) -> np.ndarray:
    """Compute binary predictions at a specified fusion weight alpha and decision threshold."""
    final_prob = ensemble_prob(deep_model, lgb_model, X_np, X_df, A=A, alpha=alpha)
    return (final_prob[:, 1] >= threshold).astype(int)
