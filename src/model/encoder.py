import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, n_genes, latent_dim=128):
        super().__init__()

        self.fc1 = nn.Linear(n_genes, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, latent_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, 0.3)

        x = F.relu(self.fc2(x))
        x = F.dropout(x, 0.3)

        z = self.fc3(x)
        return z
