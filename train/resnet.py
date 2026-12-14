import hashlib
from pathlib import Path

from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

PREPROCESSING = {
    "size_width_height": [24, 40],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_resnet(model: nn.Module, variant: int, num_classes: int) -> nn.Module:
    if variant in (1, 3):
        model.conv1.stride = (1, 1)
    if variant in (2, 3):
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet(variant: int, num_classes: int) -> nn.Module:
    return configure_resnet(resnet18(weights=None), variant, num_classes)


def make_transform(settings: dict):
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(settings["mean"], settings["std"]),
        ]
    )
