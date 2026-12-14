import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.nn import functional as F
from torch.utils.data import TensorDataset


def make_dataset(rows, data_dir, transform):
    images = []
    for path in rows["image_path"]:
        with Image.open(data_dir / path) as image:
            images.append(transform(image))
    targets = torch.tensor(rows["class_index"].tolist())
    return TensorDataset(torch.stack(images), targets)


@torch.inference_mode()
def evaluate(model, loader, num_classes):
    model.eval()
    actual, predicted, confidence = [], [], []
    loss_sum = 0.0
    for images, labels in loader:
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        scores, indices = logits.softmax(dim=1).max(dim=1)
        actual.extend(labels.tolist())
        predicted.extend(indices.tolist())
        confidence.extend(scores.tolist())

    metrics = {
        "loss": loss_sum / len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual, predicted, labels=range(num_classes), average="macro", zero_division=0
        ),
    }
    return metrics, predicted, confidence
