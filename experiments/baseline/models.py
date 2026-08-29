import torch
import torch.nn as nn

class SIMSModel(nn.Module):
    """
    SIMS Model architecture:
    Uses a learnable feature mask followed by an MLP encoder and classifier.
    """
    def __init__(self, input_dim, hidden_dim=128, num_classes=2):
        super().__init__()
        
        # Feature mask (core idea)
        self.mask = nn.Parameter(torch.ones(input_dim))
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3)
        )
        
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x * self.mask
        x = self.encoder(x)
        return self.classifier(x)


class scBalanceModel(nn.Module):
    """
    scBalance Model architecture:
    A basic MLP network designed to be used with a WeightedRandomSampler 
    during training to handle class imbalance.
    """
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)
