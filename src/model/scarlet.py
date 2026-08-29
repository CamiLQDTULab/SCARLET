import torch
import torch.nn as nn
import torch.nn.functional as F
from .feature_mask import FeatureMaskLayer
from .encoder import Encoder
from .gcn import GCNLayer
from .classifier import Classifier

class SCARLET_GCN(nn.Module):
    def __init__(self, n_genes, n_classes):
        super().__init__()

        self.mask_layer = FeatureMaskLayer(n_genes)
        self.encoder = Encoder(n_genes)

        # GCN layers
        self.gcn1 = GCNLayer(128, 128)
        self.gcn2 = GCNLayer(128, 128)

        self.classifier = Classifier(128, n_classes)

    def forward(self, x, A):
        x = self.mask_layer(x)

        z = self.encoder(x)   # latent (N x 128)

        # GCN propagation
        z = F.relu(self.gcn1(z, A))
        z = F.dropout(z, 0.2)

        z = self.gcn2(z, A)

        logits = self.classifier(z)

        return logits, z

class SCARLET_NoGCN(nn.Module):
    def __init__(self, n_genes, n_classes):
        super().__init__()

        self.mask_layer = FeatureMaskLayer(n_genes)
        self.encoder = Encoder(n_genes)

        # No GCN layer
        self.classifier = Classifier(128, n_classes)

    def forward(self, x, A=None):
        # A is ignored but accepted for API compatibility
        x = self.mask_layer(x)

        z = self.encoder(x)   # latent (N x 128)

        logits = self.classifier(z)

        return logits, z
