"""Shared pieces for the FER2013 scripts: classes, file listing,
preprocessing, the models (SmallCNN and ResNet18) and evaluation.

Every training and evaluation script imports from here, so the data
preprocessing and the model are defined in exactly one place. Change
them here only, and every script stays in sync.

Preprocessing (all splits): grayscale, resize to 48x48, scale to [0, 1],
normalize with mean 0.5 / std 0.5. Augmentation (train only, when
requested): random horizontal flip, rotation up to 10 degrees, shift
up to 4 pixels.
"""

import random

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}
SEED = 42


def augment_image(img):
    """Random flip / rotation / shift on one 48x48 grayscale PIL image."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    angle = random.uniform(-10.0, 10.0)
    if angle:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=128)
    dx = random.randint(-4, 4)
    dy = random.randint(-4, 4)
    if dx or dy:
        img = img.transform(
            (48, 48), Image.AFFINE, (1, 0, -dx, 0, 1, -dy),
            resample=Image.BILINEAR, fillcolor=128,
        )
    return img


def list_files(split_dir):
    """Return {class: [paths]} for one split folder."""
    out = {}
    for idx, expression in enumerate(CLASSES):
        folder = split_dir / expression
        if not folder.is_dir():
            print(f"Missing folder: {folder}")
            return None
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
        )
        out[expression] = files
    return out


class FERDataset(Dataset):
    """48x48 grayscale images; augmentation is applied only if asked."""

    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("L").resize((48, 48))
        if self.augment:
            img = augment_image(img)
        x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).clone()
        x = x.float().view(1, 48, 48) / 255.0
        x = (x - 0.5) / 0.5
        return x, label


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 7),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18FER(nn.Module):
    """ImageNet-pretrained ResNet18, adapted to 48x48 grayscale input.

    The shared preprocessing gives 1-channel images normalized to [-1, 1].
    Inside the model they are mapped back to [0, 1], copied to 3 channels,
    upsampled (default 96x96, so the pretrained first layers are not fed
    tiny images) and normalized with ImageNet statistics. The final layer
    is replaced with a 7-class layer. Needs torchvision (0.17.2 for
    torch 2.2.2); the pretrained weights download once (~45 MB).
    """

    def __init__(self, pretrained=True, size=96):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, len(CLASSES))
        self.size = size
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x * 0.5 + 0.5                  # undo (x - 0.5) / 0.5 -> [0, 1]
        x = x.repeat(1, 3, 1, 1)           # gray -> 3 channels
        if self.size != x.shape[-1]:
            x = nn.functional.interpolate(
                x, size=(self.size, self.size),
                mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


MODELS = ("smallcnn", "resnet18")


def build_model(name="smallcnn", pretrained=True):
    """Return a fresh model by name. pretrained only affects resnet18."""
    if name == "smallcnn":
        return SmallCNN()
    if name == "resnet18":
        return ResNet18FER(pretrained=pretrained)
    raise ValueError(f"unknown model: {name}")


def model_name_for_run(run):
    """Run names for ResNet18 start with 'resnet18'; all others are SmallCNN."""
    return "resnet18" if run.startswith("resnet18") else "smallcnn"


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    confusion = torch.zeros(7, 7, dtype=torch.long)
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
            for t, p in zip(y.tolist(), pred.tolist()):
                confusion[t, p] += 1
    return loss_sum / total, correct / total, confusion



