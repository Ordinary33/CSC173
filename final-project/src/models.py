import torch
import torch.nn as nn
from torchvision import models


class CustomMalwareCNN(nn.Module):
    """
    Lightweight 4-block baseline CNN with Global Average Pooling.
    Accepts either 224x224x3 (Spatial) or 256x256x3 (Multi-Scale Markov) tensors.
    """

    def __init__(self, num_classes: int = 26, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4 
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = 26, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """
    Pre-trained ResNet-18 with early layers (conv1, bn1, layer1, layer2) frozen
    and deeper semantic blocks (layer3, layer4, fc) unfrozen for fine-tuning.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # Freeze early low-level edge detectors
    for name, param in model.named_parameters():
        if not (name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc")):
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def create_model(arch: str, num_classes: int = 26, pretrained: bool = True) -> nn.Module:
    arch = arch.lower()
    if arch == "cnn":
        return CustomMalwareCNN(num_classes=num_classes)
    if arch == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'cnn' or 'resnet18'.")


if __name__ == "__main__":
    for arch in ["cnn", "resnet18"]:
        m = create_model(arch, num_classes=26, pretrained=False)
        out_spatial = m(torch.randn(2, 3, 224, 224))
        out_markov = m(torch.randn(2, 3, 256, 256))
        print(f"{arch}: spatial={tuple(out_spatial.shape)}, markov={tuple(out_markov.shape)}")