import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Class-weighted Focal Loss (Lin et al., 2017), matching Methods Eq. (14)-(15):
        L_FL = - (1 / N) * sum_i alpha_{y_i} * (1 - p_{t,i})^gamma * log(p_{t,i} + eps)
    Computes p_t from UNWEIGHTED cross-entropy before applying class weights alpha_{y_i}.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_unweighted = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_unweighted).clamp(min=1e-7, max=1.0)
        focal_factor = (1.0 - pt) ** self.gamma
        loss = focal_factor * ce_unweighted
        if self.weight is not None:
            alpha_t = self.weight.to(logits.device)[targets]
            loss = alpha_t * loss
        return loss.mean()
