"""Датасет и аугментации."""
import csv
import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from common import ROOT

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # статистика ImageNet


def train_tf(size):
    # Аугментации ТОЛЬКО для train: случайный кроп, отражение, лёгкий сдвиг цвета.
    # Отражение по горизонтали не меняет модель машины, поэтому безопасно.
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2, 0.02),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def eval_tf(size):
    # Для val/test — детерминированно: ресайз короткой стороны и центр-кроп.
    return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


def read_split(split, classes, splits_file="splits.csv"):
    with open(os.path.join(ROOT, "data", splits_file), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    idx = {c: i for i, c in enumerate(classes)}
    if split == "ood":  # чужие марки: истинного класса среди наших нет -> метка -1
        return [(r["file"], -1) for r in rows]
    return [(r["file"], idx[r["label"]]) for r in rows if r["label"] in idx]


class ImageList(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, y = self.items[i]
        img = Image.open(os.path.join(ROOT, "data", rel)).convert("RGB")
        return self.tf(img), y, rel
