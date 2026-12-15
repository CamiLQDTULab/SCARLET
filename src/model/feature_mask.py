import torch
import torch.nn as nn


class FeatureMaskLayer(nn.Module):
    """Differentiable gene re-weighting layer: w = sigmoid(m) in (0, 1)^G."""

    def __init__(self, n_genes: int, init_val: float = 0.0):
        super().__init__()
        self.n_genes = n_genes
        self.mask = nn.Parameter(torch.full((n_genes,), float(init_val)))

    def get_weights(self) -> torch.Tensor:
        """Return post-sigmoid gene weights w = sigmoid(m) in (0, 1)^G."""
        return torch.sigmoid(self.mask)

    def l1_loss(self, normalize: bool = True) -> torch.Tensor:
        """L1 penalty on post-sigmoid weights w = sigmoid(m), matching Methods Eq. (16)."""
        w = self.get_weights()
        return w.abs().mean() if normalize else w.abs().sum()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.get_weights()
        return x * w
