"""Least-squares GAN, source-style feature matching, optional training-only regional L1."""
import torch
from torch.nn import functional as F

def discriminator_loss(real_features, fake_features):
    return sum(0.5 * (F.mse_loss(real[-1], torch.ones_like(real[-1])) +
                      F.mse_loss(fake[-1], torch.zeros_like(fake[-1])))
               for real, fake in zip(real_features, fake_features))

def masked_l1(fake, target, mask):
    if mask.shape != fake.shape or target.shape != fake.shape:
        raise ValueError("Images and training masks must have identical dimensions")
    numerator = ((fake - target).abs() * mask).flatten(1).sum(1)
    denominator = mask.flatten(1).sum(1)
    # Empty masks contribute zero, without NaNs or amplification of tiny regions.
    return (numerator / denominator.clamp_min(1)).mean()

def generator_loss(fake_features, real_features, fake, target, sample, config):
    adversarial = sum(F.mse_loss(x[-1], torch.ones_like(x[-1])) for x in fake_features)
    # Includes the final score map, matching the source's layer loop.
    feature = sum(F.l1_loss(f, r.detach()) for fs, rs in zip(fake_features, real_features)
                  for f, r in zip(fs, rs)) / len(fake_features)
    total = adversarial + config.lambda_feature * feature + config.lambda_l1 * F.l1_loss(fake, target)
    for key, weight in [("tumor_mask", config.lambda_tumor), ("bpe_mask", config.lambda_bpe),
                        ("breast_mask", config.lambda_breast)]:
        if weight:
            total = total + weight * masked_l1(fake, target, sample[key])
    return total
