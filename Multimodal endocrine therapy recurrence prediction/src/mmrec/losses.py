import torch
import torch.nn.functional as F


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Focal loss on softmax logits [B, C]: alpha * (1 - p_t)^gamma * CE, averaged over the batch.
    alpha is one scale for every class (as in the paper's code), not a per-class weight."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return (alpha * (1 - pt) ** gamma * ce).mean()
