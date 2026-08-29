import time
import psutil
import gc
import torch
from ..training.train import train_scarlet

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total Parameters     : {total:,}")
    print(f"Trainable Parameters : {trainable:,}")

    return total

def get_peak_gpu_memory():
    if not torch.cuda.is_available():
        return 0
    peak = torch.cuda.max_memory_allocated()
    return peak / (1024**2)   # MB

def benchmark_model(model, X, y, A):
    process = psutil.Process()

    torch.cuda.empty_cache()
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    train_scarlet(model, X, y, A)

    train_time = time.perf_counter() - start

    peak_ram = process.memory_info().rss / (1024**2)

    if torch.cuda.is_available():
        peak_gpu = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_gpu = 0

    params = sum(p.numel() for p in model.parameters())

    start = time.perf_counter()

    with torch.no_grad():
        model(
            torch.tensor(X, dtype=torch.float32).to(next(model.parameters()).device),
            A.to(next(model.parameters()).device)
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    infer_time = time.perf_counter() - start

    return {
        "Training Time (s)": train_time,
        "Inference Time (s)": infer_time,
        "Peak RAM (MB)": peak_ram,
        "Peak GPU (MB)": peak_gpu,
        "Parameters": params
    }
