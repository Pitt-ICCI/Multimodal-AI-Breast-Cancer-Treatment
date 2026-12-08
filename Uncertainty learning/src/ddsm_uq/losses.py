"""Loss functions, unchanged from DDSM_uncertainty_sigmoid.ipynb."""
import torch
import torch.nn.functional as F


def heteroscedastic_sigmoid_loss(mu, log_var, target, k=1.0, threshold=0.0):
    """Uncertainty-weighted loss: heteroscedastic BCE weighted by sigmoid(k * (var - threshold))."""
    var = torch.exp(log_var)
    weight = torch.sigmoid(k * (var - threshold))
    bce = F.binary_cross_entropy_with_logits(mu, target.float(), reduction="none")
    base_loss = torch.exp(-log_var) * bce + 0.5 * log_var
    return (weight * base_loss).mean()


def heteroscedastic_ratio_loss(mu, log_var, target, **_):
    """Uncertainty-weighted loss with a parameter-free mapping: weight = var / (var + 1).

    Monotone in var like the sigmoid mapping, w in (0, 1), w = 0.5 at var = 1; no k / threshold.
    var / (var + 1) == sigmoid(log_var), computed that way for numerical stability.
    """
    weight = torch.sigmoid(log_var)
    bce = F.binary_cross_entropy_with_logits(mu, target.float(), reduction="none")
    base_loss = torch.exp(-log_var) * bce + 0.5 * log_var
    return (weight * base_loss).mean()


def heteroscedastic_bce_loss(mu, log_var, target, **_):
    bce = F.binary_cross_entropy_with_logits(mu, target.float(), reduction="none")
    return (torch.exp(-log_var) * bce + 0.5 * log_var).mean()


def bce_loss(mu, log_var, target, **_):
    return F.binary_cross_entropy_with_logits(mu, target.float())


LOSSES = {
    "bce": bce_loss,                         # baseline MyDenseNet
    "hetero": heteroscedastic_bce_loss,      # heteroscedastic regression
    "sigmoid": heteroscedastic_sigmoid_loss, # UWL sigmoid weighting (k, t)
    "ratio": heteroscedastic_ratio_loss,     # UWL weight = var / (var + 1)
}
