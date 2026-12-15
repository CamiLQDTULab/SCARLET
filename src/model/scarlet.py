import torch
import torch.nn as nn
import torch.nn.functional as F
from .feature_mask import FeatureMaskLayer
from .encoder import Encoder
from .gcn import GCNLayer
from .classifier import Classifier


class SCARLETNet(nn.Module):
    """
    Unified configurable SCARLET deep branch supporting all ablation variants:
      - MLP only:           use_mask=False, use_gcn=False
      - MLP + FeatureMask:  use_mask=True,  use_gcn=False
      - MLP + GCN:          use_mask=False, use_gcn=True
      - MLP + Mask + GCN:   use_mask=True,  use_gcn=True (Full SCARLET deep branch)
    """

    def __init__(
        self,
        n_genes: int,
        n_classes: int = 2,
        use_mask: bool = True,
        use_gcn: bool = True,
        hidden_dims: tuple = (1024, 512),
        latent_dim: int = 128,
        dropout: float = 0.3,
        gcn_dropout: float = 0.2,
        mask_init: float = 0.0,
    ):
        super().__init__()
        self.use_mask = use_mask
        self.use_gcn = use_gcn

        self.mask_layer = FeatureMaskLayer(n_genes, init_val=mask_init) if use_mask else None
        self.encoder = Encoder(
            n_genes=n_genes,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        if use_gcn:
            self.gcn1 = GCNLayer(latent_dim, latent_dim)
            self.gcn_drop = nn.Dropout(p=gcn_dropout)
            self.gcn2 = GCNLayer(latent_dim, latent_dim)
        else:
            self.gcn1 = None
            self.gcn_drop = None
            self.gcn2 = None

        self.classifier = Classifier(latent_dim, n_classes)

    def forward(self, x: torch.Tensor, A: torch.Tensor = None):
        if self.use_mask and self.mask_layer is not None:
            x = self.mask_layer(x)

        z = self.encoder(x)

        if self.use_gcn:
            if A is None:
                raise ValueError("Adjacency matrix A must be provided when use_gcn=True.")
            z = self.gcn_drop(F.relu(self.gcn1(z, A)))
            z = self.gcn2(z, A)

        logits = self.classifier(z)
        return logits, z

    def get_feature_weights(self):
        """Return post-sigmoid gene weights as a 1D numpy array, or None if use_mask=False."""
        if not self.use_mask or self.mask_layer is None:
            return None
        return self.mask_layer.get_weights().detach().cpu().numpy()


class SCARLET_GCN(SCARLETNet):
    """Backwards-compatible alias for Full SCARLET deep spatial branch (Mask + MLP + GCN)."""

    def __init__(self, n_genes: int, n_classes: int = 2, **kwargs):
        super().__init__(n_genes=n_genes, n_classes=n_classes, use_mask=True, use_gcn=True, **kwargs)


class SCARLET_NoGCN(SCARLETNet):
    """Backwards-compatible alias for SCARLET deep branch without GCN (Mask + MLP)."""

    def __init__(self, n_genes: int, n_classes: int = 2, **kwargs):
        super().__init__(n_genes=n_genes, n_classes=n_classes, use_mask=True, use_gcn=False, **kwargs)
