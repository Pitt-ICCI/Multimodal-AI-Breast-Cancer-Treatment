import timm
import torch
from torch import nn


class DualViewDeiT(nn.Module):
    """Encode CC and MLO with one backbone and concatenate their embeddings."""

    def __init__(self, backbone, *, pretrained):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(2 * self.encoder.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, cc, mlo):
        features = torch.cat((self.encoder(cc), self.encoder(mlo)), dim=1)
        return self.classifier(features)
