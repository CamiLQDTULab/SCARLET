import copy
import numpy as np
import torch
import torch.nn as nn
from .losses import FocalLoss
from ..utils.data_utils import compute_class_weights


def train_scarlet(
    model,
    X,
    y,
    A=None,
    epochs: int = 100,
    lr: float = 5e-4,
    mask_lr: float = 2e-2,
    l1_lambda: float = 5e-2,
    gamma: float = 2.0,
    loss_type: str = "focal",
    val_data=None,
    patience: int = 20,
    verbose: bool = False,
):
    """
    Train SCARLET deep branch (or any SCARLETNet ablation variant).

    Fixes applied relative to original codebase:
      - Separate learning rate `mask_lr` for FeatureMaskLayer so post-sigmoid
        weights w = sigmoid(m) meaningfully sparsify within 100 epochs.
      - L1 penalty applied to post-sigmoid weights w = sigmoid(m) (Eq. 16).
      - Corrected unweighted-pt class-weighted FocalLoss (Eq. 14-15), plus
        support for `loss_type` in {"focal", "weighted_ce", "ce"} for TODO #6.
      - Optional leakage-free validation early stopping with `copy.deepcopy`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32, device=device)
    y_t = torch.tensor(np.asarray(y, dtype=np.int64), dtype=torch.long, device=device)
    A_t = A.to(device) if (A is not None and getattr(model, "use_gcn", True)) else None

    model = model.to(device)

    weights = compute_class_weights(np.asarray(y, dtype=np.int64)).to(device)
    if loss_type == "focal":
        criterion = FocalLoss(gamma=gamma, weight=weights)
    elif loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=weights)
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    # Parameter groups: dedicated LR for mask_layer if present
    mask_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "mask_layer" in name:
            mask_params.append(p)
        else:
            other_params.append(p)

    param_groups = [{"params": other_params, "lr": lr}]
    if mask_params:
        param_groups.append({"params": mask_params, "lr": mask_lr})
    optimizer = torch.optim.Adam(param_groups)

    # Prepare validation tensors if provided
    has_val = val_data is not None
    if has_val:
        X_val, y_val, A_val = val_data
        X_val_t = torch.tensor(np.asarray(X_val, dtype=np.float32), dtype=torch.float32, device=device)
        y_val_t = torch.tensor(np.asarray(y_val, dtype=np.int64), dtype=torch.long, device=device)
        A_val_t = A_val.to(device) if (A_val is not None and getattr(model, "use_gcn", True)) else None
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

    for epoch in range(epochs):
        model.train()
        logits, _ = model(X_t, A_t)
        loss = criterion(logits, y_t)

        if getattr(model, "use_mask", False) and model.mask_layer is not None and l1_lambda > 0:
            loss = loss + l1_lambda * model.mask_layer.l1_loss(normalize=True)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(X_val_t, A_val_t)
                val_loss = criterion(val_logits, y_val_t).item()

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
                print(f"Epoch {epoch + 1:3d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}")

            if patience is not None and no_improve >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1} (best val loss: {best_val_loss:.4f})")
                break
        else:
            if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
                print(f"Epoch {epoch + 1:3d} | Train Loss: {loss.item():.4f}")

    if has_val:
        model.load_state_dict(best_state)

    return model


def train_lgb(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    seed: int = 42,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    num_leaves: int = 128,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    class_weight="balanced",
    early_stopping_rounds: int = 50,
):
    """
    Train LightGBM boosting branch with proper seed propagation and optional
    validation early stopping (fixing the hardcoded random_state=42 bug).
    """
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        subsample=subsample,
        subsample_freq=1,
        colsample_bytree=colsample_bytree,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    if X_val is not None and y_val is not None:
        callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
    else:
        model.fit(X_train, y_train)

    return model
