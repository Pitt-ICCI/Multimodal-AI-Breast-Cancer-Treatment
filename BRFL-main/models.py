import torch
import torch.nn as nn
from torchvision import models

class CustomVGG16(torch.nn.Module):
    def __init__(self, original_model):
        super(CustomVGG16, self).__init__()
        self.features = original_model.features
        self.avgpool = original_model.avgpool
        #self.classifier = original_model.classifier
        self.classifier = nn.Linear(25088, 2)  # Change the output to 2 classes
        self.classifier = nn.Sequential(
            nn.Linear(25088, 2048),  # First layer
            nn.ReLU(),             # Activation function
            nn.Linear(2048, 128),   # Second layer
            nn.ReLU(),             # Activation function
            nn.Linear(128, 2)      # Output layer with 2 classes
        )


    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def extract_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

def initialize_model(freeze_layers=False):
    """
    Initializes a modified VGG16 model with an option to freeze early layers.

    :param freeze_layers: Boolean indicating whether to freeze the early layers of the model.
    :return: Customized VGG16 model with feature extraction capability.
    """
    original_model = models.vgg16(pretrained=True)

    if freeze_layers:
        for param in original_model.features.parameters():
            param.requires_grad = False

    return CustomVGG16(original_model)

