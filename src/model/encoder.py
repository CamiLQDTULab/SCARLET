import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """MLP encoder mapping G -> 1024 -> 512 -> latent_dim with eval-safe Dropout."""

    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 128,
        hidden_dims: tuple = (1024, 512),
        dropout: float = 0.3,
    ):
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(n_genes, h1)
        self.drop1 = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(h1, h2)
        self.drop2 = nn.Dropout(p=dropout)
        self.fc3 = nn.Linear(h2, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(F.relu(self.fc1(x)))
        x = self.drop2(F.relu(self.fc2(x)))
        z = self.fc3(x)
        return z
