import timm
import torch
from torch import nn
from torch.nn import functional as F


class VICAdaptor(nn.Module):
    """Encode CC and MLO with the same DeiT and fuse by concatenation."""

    def __init__(self, *, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model(
            "deit_tiny_patch16_224", pretrained=pretrained, num_classes=0
        )
        feature_dim = 2 * self.encoder.num_features
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )
        self.source_projector = self._projector(feature_dim)
        self.target_projector = self._projector(feature_dim)

    @staticmethod
    def _projector(feature_dim):
        return nn.Sequential(
            nn.Linear(feature_dim, 512), nn.ReLU(), nn.Linear(512, 512), nn.BatchNorm1d(512)
        )

    def encode(self, cc, mlo):
        return torch.cat((self.encoder(cc), self.encoder(mlo)), dim=1)

    def forward(self, cc, mlo):
        return self.classifier(self.encode(cc, mlo))

    def adaptation_outputs(self, source_views, target_views):
        source = self.encode(*source_views)
        target = self.encode(*target_views)
        return self.classifier(source), self.source_projector(source), self.target_projector(target)


def vicfal_components(source, target, *, variance_target=1.0, eps=1e-4):
    """Return the unweighted invariance, variance, and covariance losses."""
    if source.ndim != 2 or source.shape != target.shape or min(source.shape) == 0:
        raise ValueError("Source and target projections must have the same nonempty [batch, features] shape.")
    batch_size, feature_dim = source.shape
    if batch_size < 2:
        raise ValueError("VICFAL requires at least two examples per domain.")

    def dispersion(z):
        std = (z.var(dim=0, unbiased=True) + eps).sqrt()
        variance = F.relu(variance_target - std).mean()
        centered = z - z.mean(dim=0)
        covariance = centered.T @ centered / (batch_size - 1)
        diagonal = torch.eye(feature_dim, dtype=torch.bool, device=z.device)
        redundancy = covariance.masked_fill(diagonal, 0).square().sum() / feature_dim
        return variance, redundancy

    source_var, source_cov = dispersion(source)
    target_var, target_cov = dispersion(target)
    invariance = (source - target).square().sum(dim=0).mean()
    return invariance, source_var + target_var, source_cov + target_cov
