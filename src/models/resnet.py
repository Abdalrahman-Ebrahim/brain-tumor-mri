from torch import nn
from torchvision import models


def build_resnet18(num_classes=4, freeze_backbone=False):
    """ResNet18 pretrained on ImageNet, with a new 4-class head."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model