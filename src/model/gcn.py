import torch
import torch.nn as nn

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, A):
        # A: adjacency matrix (normalized)
        X = torch.sparse.mm(A, X)
        return self.linear(X)
