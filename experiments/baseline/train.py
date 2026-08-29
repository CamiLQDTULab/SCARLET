import time
import os
import gc
import psutil
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

process = psutil.Process(os.getpid())

def train_sims(model, X_train, y_train, epochs=100, batch_size=256, lr=1e-3, l1_lambda=1e-4):
    """
    Train SIMS model with L1 sparsity on the feature mask.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    peak_ram = 0
    start_train = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True
    )

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)

            # L1 sparsity on mask
            l1_loss = torch.norm(model.mask, 1)
            loss += l1_lambda * l1_loss

            loss.backward()
            optimizer.step()

            ram = process.memory_info().rss / (1024**2)
            peak_ram = max(peak_ram, ram)

    training_time = time.perf_counter() - start_train

    if torch.cuda.is_available():
        peak_gpu = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_gpu = 0.0

    return model, training_time, peak_ram, peak_gpu


def create_weighted_sampler(y):
    """
    Create WeightedRandomSampler for scBalance to handle class imbalance.
    """
    class_sample_count = np.bincount(y)
    weights = 1. / class_sample_count
    sample_weights = weights[y]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


def train_scBalance(model, X_train, y_train, epochs=100, batch_size=256, lr=1e-3):
    """
    Train scBalance model using WeightedRandomSampler.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    peak_ram = 0
    start_train = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    sampler = create_weighted_sampler(y_train)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            ram = process.memory_info().rss / (1024**2)
            peak_ram = max(peak_ram, ram)

    training_time = time.perf_counter() - start_train

    if torch.cuda.is_available():
        peak_gpu = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_gpu = 0.0

    return model, training_time, peak_ram, peak_gpu
