import torch
import lightgbm as lgb
from .losses import FocalLoss
from ..utils.data_utils import compute_class_weights

def train_scarlet(model, X, y, A, epochs=100, lr=5e-4, l1_lambda=1e-4):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = torch.tensor(X, dtype=torch.float32).to(device)
    y = torch.tensor(y, dtype=torch.long).to(device)
    A = A.to(device)

    model.to(device)

    weights = compute_class_weights(y.cpu().numpy()).to(device)
    criterion = FocalLoss(gamma=2, weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()

        logits, _ = model(X, A)

        loss = criterion(logits, y)

        # L1 mask regularization
        loss += l1_lambda * torch.norm(model.mask_layer.mask, 1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

    return model

def train_lgb(X_train, y_train):
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=128,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model
