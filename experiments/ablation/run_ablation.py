import os
import gc
import time
import random
import joblib
import psutil
import argparse
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import scanpy as sc

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.utils.seed import seed_everything
from src.utils.data_utils import extract_X_y
from src.utils.preprocessing import build_graph
from src.model.scarlet import SCARLET_GCN, SCARLET_NoGCN
from src.training.train import train_scarlet, train_lgb

# 0. GLOBAL SETTINGS
NUM_RUNS = 10
EPOCHS = 100
LR = 5e-4
L1_LAMBDA = 1e-4
RANDOM_SEED = 42
ENSEMBLE_WEIGHT_DEEP = 0.5
ENSEMBLE_WEIGHT_LGB = 0.5
DECIMAL_DIGITS = 14

process = psutil.Process(os.getpid())

FIXED_THRESHOLDS = {
    "Deep_NoGCN": 0.80,
    "Deep_GCN": 0.80,
    "LightGBM": 0.80,
    "Full_Ensemble": 0.80
}

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def model_size_mb(model):
    tmp_file = "_tmp_scarlet_model.pth"
    torch.save(model.state_dict(), tmp_file)
    size_mb = os.path.getsize(tmp_file) / (1024 ** 2)
    os.remove(tmp_file)
    return size_mb

def model_size_mb_lgb(model):
    tmp_file = "_tmp_lightgbm_model.pkl"
    joblib.dump(model, tmp_file)
    size_mb = os.path.getsize(tmp_file) / (1024 ** 2)
    os.remove(tmp_file)
    return size_mb

def predict_deep(model, X, A=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    if A is not None:
        A = A.to(device)
    with torch.no_grad():
        logits, _ = model(X_tensor, A)
        prob = torch.softmax(logits, dim=1).cpu().numpy()
    return prob

def evaluate_ablation(y_true, prob, threshold):
    pred = (prob[:, 1] > threshold).astype(int)
    result = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-Score": f1_score(y_true, pred, zero_division=0),
        "Macro F1-Score": f1_score(y_true, pred, average="macro", zero_division=0),
        "Recall (Cancer)": recall_score(y_true, pred, pos_label=1, zero_division=0),
        "Threshold": threshold
    }
    return result, pred

def train_scarlet_flexible(model, X_train, y_train, A, epochs, lr, l1_lambda):
    start_ram = process.memory_info().rss / (1024 ** 2)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    
    start_time = time.perf_counter()
    model = train_scarlet(model, X_train, y_train, A, epochs=epochs, lr=lr, l1_lambda=l1_lambda)
    train_time = time.perf_counter() - start_time

    peak_ram = max(start_ram, process.memory_info().rss / (1024 ** 2))
    peak_gpu = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    return model, train_time, peak_ram, peak_gpu

def run_one_ablation(config_name, X_train, y_train, X_test, y_test, A_train, A_test, seed):
    print(f"\n{'=' * 90}\nCONFIGURATION: {config_name}\n{'=' * 90}")
    seed_everything(seed)
    clear_memory()

    threshold = FIXED_THRESHOLDS[config_name]
    print(f"\nFixed threshold = {threshold:.14f}")

    n_genes = X_train.shape[1]
    n_classes = len(np.unique(y_train))

    if config_name == "Deep_NoGCN":
        model = SCARLET_NoGCN(n_genes=n_genes, n_classes=n_classes)
        model, total_training_time, peak_ram, peak_gpu = train_scarlet_flexible(model, X_train.values, y_train, A_train, EPOCHS, LR, L1_LAMBDA)
        
        clear_memory()
        start = time.perf_counter()
        prob = predict_deep(model, X_test.values, A=None)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        total_inference_time = time.perf_counter() - start
        
        metrics, pred = evaluate_ablation(y_test, prob, threshold)
        total_parameters, trainable_parameters = count_parameters(model)
        total_model_size = model_size_mb(model)

    elif config_name == "Deep_GCN":
        model = SCARLET_GCN(n_genes=n_genes, n_classes=n_classes)
        model, total_training_time, peak_ram, peak_gpu = train_scarlet_flexible(model, X_train.values, y_train, A_train, EPOCHS, LR, L1_LAMBDA)
        
        clear_memory()
        start = time.perf_counter()
        prob = predict_deep(model, X_test.values, A=A_test)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        total_inference_time = time.perf_counter() - start
        
        metrics, pred = evaluate_ablation(y_test, prob, threshold)
        total_parameters, trainable_parameters = count_parameters(model)
        total_model_size = model_size_mb(model)

    elif config_name == "LightGBM":
        start = time.perf_counter()
        lgb_model = train_lgb(X_train, y_train)
        total_training_time = time.perf_counter() - start
        
        start = time.perf_counter()
        prob = lgb_model.predict_proba(X_test)
        total_inference_time = time.perf_counter() - start
        
        metrics, pred = evaluate_ablation(y_test, prob, threshold)
        total_parameters, trainable_parameters = np.nan, np.nan
        total_model_size = model_size_mb_lgb(lgb_model)
        peak_ram = process.memory_info().rss / (1024 ** 2)
        peak_gpu = 0.0

    elif config_name == "Full_Ensemble":
        deep_model = SCARLET_GCN(n_genes=n_genes, n_classes=n_classes)
        deep_model, deep_train_time, deep_ram, deep_gpu = train_scarlet_flexible(deep_model, X_train.values, y_train, A_train, EPOCHS, LR, L1_LAMBDA)
        
        start_lgb = time.perf_counter()
        lgb_model = train_lgb(X_train, y_train)
        lgb_train_time = time.perf_counter() - start_lgb
        
        total_training_time = deep_train_time + lgb_train_time
        
        clear_memory()
        start = time.perf_counter()
        deep_prob = predict_deep(deep_model, X_test.values, A=A_test)
        lgb_prob = lgb_model.predict_proba(X_test)
        prob = ENSEMBLE_WEIGHT_DEEP * deep_prob + ENSEMBLE_WEIGHT_LGB * lgb_prob
        if torch.cuda.is_available(): torch.cuda.synchronize()
        total_inference_time = time.perf_counter() - start
        
        metrics, pred = evaluate_ablation(y_test, prob, threshold)
        
        total_parameters, trainable_parameters = count_parameters(deep_model)
        total_model_size = model_size_mb(deep_model) + model_size_mb_lgb(lgb_model)
        peak_ram = max(deep_ram, process.memory_info().rss / (1024 ** 2))
        peak_gpu = deep_gpu

    else:
        raise ValueError(f"Unknown configuration: {config_name}")

    result = {
        "Config": config_name,
        **metrics,
        "Training Time (s)": total_training_time,
        "Inference Time (s)": total_inference_time,
        "Inference (ms/sample)": (total_inference_time / len(y_test) * 1000),
        "Peak RAM (MB)": peak_ram,
        "Peak GPU (MB)": peak_gpu,
        "Parameters": total_parameters,
        "Trainable Parameters": trainable_parameters,
        "Model Size (MB)": total_model_size
    }
    return result, prob, pred

def main():
    parser = argparse.ArgumentParser(description="SCARLET Ablation Study")
    parser.add_argument("--train_path", type=str, required=True, help="Path to train .h5ad file")
    parser.add_argument("--test_path", type=str, required=True, help="Path to test .h5ad file")
    parser.add_argument("--out_dir", type=str, default="results/ablation", help="Directory to save ablation results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading data...")
    adata1 = sc.read_h5ad(args.train_path)
    adata2 = sc.read_h5ad(args.test_path)

    # Note: We assume the data already has 'cancer_label' properly set (e.g. from prep script)
    X_train, y_train = extract_X_y(adata1)
    X_test, y_test = extract_X_y(adata2)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    print("\nBuilding training graph...")
    A_train = build_graph(adata1, k=5)
    print("Building test graph...")
    A_test = build_graph(adata2, k=5)

    ABLATION_CONFIGS = ["Deep_NoGCN", "Deep_GCN", "LightGBM", "Full_Ensemble"]

    print("\n" + "=" * 90)
    print("FIXED THRESHOLDS USED IN ABLATION STUDY")
    print("=" * 90)
    for config in ABLATION_CONFIGS:
        print(f"{config:20s} : {FIXED_THRESHOLDS[config]:.14f}")

    all_results = []
    print("\n" + "#" * 90)
    print("# START ABLATION STUDY")
    print("#" * 90)

    for run_idx in range(NUM_RUNS):
        print(f"\n{'#' * 90}\n# RUN {run_idx + 1}/{NUM_RUNS}\n{'#' * 90}")
        seed = RANDOM_SEED + run_idx

        for config_name in ABLATION_CONFIGS:
            result, prob, pred = run_one_ablation(
                config_name=config_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                A_train=A_train,
                A_test=A_test,
                seed=seed
            )
            result["Run"] = run_idx + 1
            result["Seed"] = seed
            all_results.append(result)

            print("\nRESULT:")
            for key, value in result.items():
                if isinstance(value, (float, np.floating)):
                    print(f"{key:25s}: {value:.14f}")
                else:
                    print(f"{key:25s}: {value}")
            clear_memory()

    results_df = pd.DataFrame(all_results)
    
    # Save raw results
    raw_file = os.path.join(args.out_dir, "ablation_study_4configs_raw.csv")
    results_df.to_csv(raw_file, index=False, float_format=f"%.{DECIMAL_DIGITS}f")
    print(f"\nRaw results saved to: {raw_file}")

    # Summary Mean +/- Std
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1-Score", "Recall (Cancer)", "Threshold", "Training Time (s)", "Inference Time (s)", "Inference (ms/sample)", "Peak RAM (MB)", "Peak GPU (MB)", "Parameters", "Trainable Parameters", "Model Size (MB)"]
    summary = results_df.groupby("Config")[metric_columns].agg(["mean", "std"])
    
    paper_rows = []
    for config in ABLATION_CONFIGS:
        subset = results_df[results_df["Config"] == config]
        row = {
            "Configuration": config,
            "Threshold": f"{FIXED_THRESHOLDS[config]:.14f}",
            "Accuracy": f"{subset['Accuracy'].mean():.14f} ± {subset['Accuracy'].std():.14f}",
            "Precision": f"{subset['Precision'].mean():.14f} ± {subset['Precision'].std():.14f}",
            "Recall": f"{subset['Recall'].mean():.14f} ± {subset['Recall'].std():.14f}",
            "F1-Score": f"{subset['F1-Score'].mean():.14f} ± {subset['F1-Score'].std():.14f}",
            "Macro F1": f"{subset['Macro F1-Score'].mean():.14f} ± {subset['Macro F1-Score'].std():.14f}",
            "Cancer Recall": f"{subset['Recall (Cancer)'].mean():.14f} ± {subset['Recall (Cancer)'].std():.14f}"
        }
        paper_rows.append(row)
    
    paper_df = pd.DataFrame(paper_rows)
    paper_file = os.path.join(args.out_dir, "ablation_study_4configs_summary.csv")
    paper_df.to_csv(paper_file, index=False)
    print(f"\nPaper summary saved to: {paper_file}")

    # Boxplot data
    boxplot_metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1-Score", "Recall (Cancer)", "Threshold", "Training Time (s)", "Inference Time (s)", "Inference (ms/sample)", "Peak RAM (MB)", "Peak GPU (MB)", "Model Size (MB)"]
    boxplot_df = results_df[["Run", "Config"] + boxplot_metrics].melt(id_vars=["Run", "Config"], var_name="Metric", value_name="Value")
    boxplot_file = os.path.join(args.out_dir, "ablation_study_4configs_boxplot.csv")
    boxplot_df.to_csv(boxplot_file, index=False, float_format=f"%.{DECIMAL_DIGITS}f")
    print(f"\nBoxplot data saved to: {boxplot_file}")

    print("\nAblation study completed using fixed thresholds.")

if __name__ == "__main__":
    main()
