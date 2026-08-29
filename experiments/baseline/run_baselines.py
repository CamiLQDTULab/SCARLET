import os
import time
import io
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import scanpy as sc
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.utils.seed import seed_everything
from src.utils.data_utils import extract_X_y
from models import SIMSModel, scBalanceModel
from train import train_sims, train_scBalance

def get_model_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / (1024**2)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    return total

def predict_baseline(model, X):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    
    if torch.cuda.is_available(): torch.cuda.synchronize()
    start = time.perf_counter()
    
    with torch.no_grad():
        logits = model(X_tensor)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        
    if torch.cuda.is_available(): torch.cuda.synchronize()
    inference_time = time.perf_counter() - start
    
    return preds.cpu().numpy(), probs.cpu().numpy(), inference_time

def evaluate_metrics(y_true, preds):
    return {
        "Accuracy": accuracy_score(y_true, preds),
        "Precision": precision_score(y_true, preds, zero_division=0),
        "Recall": recall_score(y_true, preds, zero_division=0),
        "F1-Score": f1_score(y_true, preds, zero_division=0),
        "Macro F1-Score": f1_score(y_true, preds, average="macro", zero_division=0),
        "Recall (Cancer)": recall_score(y_true, preds, pos_label=1, zero_division=0)
    }

def main():
    parser = argparse.ArgumentParser(description="Baseline Models (SIMS, scBalance) Comparison")
    parser.add_argument("--train_path", type=str, required=True, help="Path to train .h5ad")
    parser.add_argument("--test_path", type=str, required=True, help="Path to test .h5ad")
    parser.add_argument("--out_dir", type=str, default="results/baselines", help="Output dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=5, help="Number of runs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Loading data from {args.train_path} and {args.test_path}...")
    adata1 = sc.read_h5ad(args.train_path)
    adata2 = sc.read_h5ad(args.test_path)
    
    X_train, y_train = extract_X_y(adata1)
    X_test, y_test = extract_X_y(adata2)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    
    X_train_np = X_train.values
    X_test_np = X_test.values
    
    n_genes = X_train_np.shape[1]
    n_classes = len(np.unique(y_train))
    
    all_results = []
    
    for run_idx in range(args.runs):
        seed = args.seed + run_idx
        print(f"\n{'#'*60}\n# RUN {run_idx+1}/{args.runs} (Seed: {seed})\n{'#'*60}")
        
        # 1. SIMS
        print("\n--- Training SIMS ---")
        seed_everything(seed)
        model_sims = SIMSModel(input_dim=n_genes, hidden_dim=128, num_classes=n_classes)
        model_sims, train_time_sims, ram_sims, gpu_sims = train_sims(model_sims, X_train_np, y_train)
        
        preds_sims, probs_sims, inf_time_sims = predict_baseline(model_sims, X_test_np)
        metrics_sims = evaluate_metrics(y_test, preds_sims)
        
        params_sims = count_parameters(model_sims)
        size_sims = get_model_size(model_sims)
        
        res_sims = {
            "Model": "SIMS",
            "Run": run_idx + 1,
            **metrics_sims,
            "Training Time (s)": train_time_sims,
            "Inference Time (s)": inf_time_sims,
            "Peak RAM (MB)": ram_sims,
            "Peak GPU (MB)": gpu_sims,
            "Parameters": params_sims,
            "Model Size (MB)": size_sims
        }
        all_results.append(res_sims)
        print("SIMS Metrics:", {k: round(v, 4) for k, v in metrics_sims.items()})
        
        # 2. scBalance
        print("\n--- Training scBalance ---")
        seed_everything(seed)
        model_scb = scBalanceModel(input_dim=n_genes, num_classes=n_classes)
        model_scb, train_time_scb, ram_scb, gpu_scb = train_scBalance(model_scb, X_train_np, y_train)
        
        preds_scb, probs_scb, inf_time_scb = predict_baseline(model_scb, X_test_np)
        metrics_scb = evaluate_metrics(y_test, preds_scb)
        
        params_scb = count_parameters(model_scb)
        size_scb = get_model_size(model_scb)
        
        res_scb = {
            "Model": "scBalance",
            "Run": run_idx + 1,
            **metrics_scb,
            "Training Time (s)": train_time_scb,
            "Inference Time (s)": inf_time_scb,
            "Peak RAM (MB)": ram_scb,
            "Peak GPU (MB)": gpu_scb,
            "Parameters": params_scb,
            "Model Size (MB)": size_scb
        }
        all_results.append(res_scb)
        print("scBalance Metrics:", {k: round(v, 4) for k, v in metrics_scb.items()})
        
    # Save results
    results_df = pd.DataFrame(all_results)
    raw_file = os.path.join(args.out_dir, "baselines_raw.csv")
    results_df.to_csv(raw_file, index=False)
    
    # Calculate Mean +/- Std for each model
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1-Score", "Recall (Cancer)", "Training Time (s)", "Inference Time (s)", "Peak RAM (MB)", "Peak GPU (MB)"]
    summary = results_df.groupby("Model")[metric_cols].agg(["mean", "std"])
    summary_file = os.path.join(args.out_dir, "baselines_summary.csv")
    summary.to_csv(summary_file)
    
    print(f"\nResults saved to {args.out_dir}/")

if __name__ == "__main__":
    main()
