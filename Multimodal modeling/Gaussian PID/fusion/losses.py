"""Loss functions: focal loss (all models), and InfoNCE and disentanglement losses (PID-inspired model)."""
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        p_t = torch.where(targets == 1, p, 1 - p)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


class InfoNCE:
    """Contrastive loss between the shared MRI and mammography components of the same patient,
    with in-batch negatives and a memory bank of earlier mammography components."""
    def __init__(self, bank_size=256, temperature=0.07):
        self.bank = deque(maxlen=bank_size)
        self.temperature = temperature

    def __call__(self, s_mri, s_mammo):
        s_mri, s_mammo = F.normalize(s_mri, dim=-1), F.normalize(s_mammo, dim=-1)
        pos = (s_mri * s_mammo).sum(dim=-1, keepdim=True)
        neg = s_mri @ s_mammo.T
        if self.bank:
            neg = torch.cat([neg, s_mri @ torch.stack(list(self.bank)).to(s_mri.device).T], dim=-1)
        logits = torch.cat([pos, neg], dim=-1) / self.temperature
        loss = F.cross_entropy(logits, torch.zeros(len(s_mri), dtype=torch.long, device=s_mri.device))
        self.bank.extend(s_mammo.detach().cpu())
        return loss


def disentanglement_loss(s_mri, s_mammo, u_mri, u_mammo):
    """Mean |cosine similarity| between the shared and unique components of each modality."""
    return (F.cosine_similarity(s_mri, u_mri, dim=-1).abs().mean()
            + F.cosine_similarity(s_mammo, u_mammo, dim=-1).abs().mean())
