"""Две модели основного сравнения."""
import torch.nn as nn
from torchvision import models


class SmallCNN(nn.Module):
    """Базовая модель С НУЛЯ: 4 блока conv-BN-ReLU-pool, затем global average pooling.
    Вход 3x224x224 -> 32 -> 64 -> 128 -> 256 каналов -> вектор 256 -> k логитов."""

    def __init__(self, k):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, k))

    def forward(self, x):
        return self.head(self.features(x))


def build(name, k, pretrained=True):
    if name == "scratch":
        return SmallCNN(k)
    if name == "resnet18":
        # ResNet-18, предобученный на ImageNet; заменяем последний слой fc на k классов
        # и дообучаем ВСЮ сеть (full fine-tuning) с маленьким learning rate.
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, k)
        return m
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
