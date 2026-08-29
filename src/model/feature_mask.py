import torch
import torch.nn as nn

class FeatureMaskLayer(nn.Module):
    def __init__(self, n_genes):
        super().__init__()
        self.mask = nn.Parameter(torch.ones(n_genes))

    def forward(self, x):
        mask = torch.sigmoid(self.mask)
        return x * mask
