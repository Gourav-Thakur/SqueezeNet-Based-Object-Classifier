import torch
import torch.nn as nn
from torchvision.models.squeezenet import squeezenet1_1, SqueezeNet1_1_Weights

class SqueezeNetClassifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()

        # Load pretrained SqueezeNet backbone
        if pretrained:
            self.backbone = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1)
        else:
            self.backbone = squeezenet1_1(weights=None)

        self.backbone.features = nn.Sequential(
            *list(self.backbone.features.children())[:-4]
        )

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        return self.backbone.features(x)