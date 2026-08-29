import torch
import numpy as np

def ensemble_prob(deep_model, lgb_model, X_np, X_df, A):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    deep_model.eval()
    with torch.no_grad():
        logits, _ = deep_model(
            torch.tensor(X_np, dtype=torch.float32).to(device),
            A.to(device)
        )
        deep_prob = torch.softmax(logits, dim=1).cpu().numpy()

    lgb_prob = lgb_model.predict_proba(X_df)

    final_prob = 0.5 * deep_prob + 0.5 * lgb_prob

    return final_prob

def ensemble_predict(deep_model, lgb_model, X_np, X_df, A):
    final_prob = ensemble_prob(deep_model, lgb_model, X_np, X_df, A)
    return np.argmax(final_prob, axis=1)
