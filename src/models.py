"""Arquiteturas: MLP (baseline) e CNN (especializada), ambas treinadas do zero."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Perceptron multicamadas sobre a imagem achatada (3*H*W entradas).

    Cada camada oculta: Linear -> BatchNorm1d -> ReLU -> Dropout.
    Com `hidden=()` o modelo vira uma regressão logística multinomial (referência linear).
    """

    def __init__(self, in_features: int, hidden: tuple[int, ...], n_classes: int,
                 dropout: float = 0.3, batchnorm: bool = True):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = in_features
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers += [nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN(nn.Module):
    """CNN compacta no estilo VGG.

    Para cada valor em `filters`: um bloco [Conv3x3 -> BN -> ReLU] x convs_per_block -> MaxPool 2x2.
    Cabeça: Global Average Pooling -> Dropout -> Linear (logits).
    O GAP torna o número de parâmetros independente da resolução da entrada.
    """

    def __init__(self, in_channels: int, filters: tuple[int, ...], n_classes: int,
                 dropout: float = 0.3, convs_per_block: int = 1):
        super().__init__()
        blocks: list[nn.Module] = []
        prev = in_channels
        for f in filters:
            for _ in range(convs_per_block):
                blocks += [nn.Conv2d(prev, f, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(f), nn.ReLU(inplace=True)]
                prev = f
            blocks.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(prev, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(kind: str, img_size: int, n_classes: int, hidden=(512, 256), filters=(32, 64, 128),
                dropout: float = 0.3, convs_per_block: int = 1) -> nn.Module:
    if kind == "mlp":
        return MLP(3 * img_size * img_size, tuple(hidden), n_classes, dropout=dropout)
    if kind == "cnn":
        return CNN(3, tuple(filters), n_classes, dropout=dropout, convs_per_block=convs_per_block)
    raise ValueError(f"modelo desconhecido: {kind}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
