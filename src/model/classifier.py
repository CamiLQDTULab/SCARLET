import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, latent_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(latent_dim, n_classes)

    def forward(self, z):
        return self.fc(z)
