"""DenseNet-121 classifiers, unchanged in architecture from DDSM_uncertainty_sigmoid.ipynb."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def _densenet_features(pretrained):
    weights = tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    base = tvm.densenet121(weights=weights)
    return base.features, base.classifier.in_features


class MyDenseNet(nn.Module):
    """Plain classifier: returns the logit."""

    def __init__(self, dropout_p=0.5, pretrained=True):
        super().__init__()
        self.features, num_ftrs = _densenet_features(pretrained)
        self.dropout_features = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(num_ftrs, 100)
        self.dropout_fc = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(100, 1)
        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x):
        x = self.features(x)
        x = F.relu(x, inplace=True)
        x = self.dropout_features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        return self.fc2(x).squeeze(1)


class MyDenseNet_Heteroscedastic(nn.Module):
    """Returns (mu, log_var): logit mean and log aleatoric variance."""

    def __init__(self, dropout_p=0.5, pretrained=True):
        super().__init__()
        self.features, num_ftrs = _densenet_features(pretrained)
        self.dropout_features = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(num_ftrs, 100)
        self.dropout_fc = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(100, 2)
        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x):
        x = self.features(x)
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        x = self.dropout_features(x)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        out = self.fc2(x)
        mu = out[:, 0]
        log_var = torch.clamp(out[:, 1], min=-10, max=10)
        return mu, log_var


def build_model(loss_name, pretrained=True, dropout_p=0.5):
    if loss_name == "bce":
        return MyDenseNet(dropout_p, pretrained)
    return MyDenseNet_Heteroscedastic(dropout_p, pretrained)


def split_output(out):
    """Normalise model output to (mu, log_var_or_None)."""
    if isinstance(out, tuple):
        return out
    return out, None
