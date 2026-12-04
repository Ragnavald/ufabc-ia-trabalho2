"""Arquiteturas: MLP (baseline) e rede recorrente (RNN/LSTM/GRU), ambas treinadas do zero.

Entrada comum: janela x com forma (lote, L, F), isto é, L pregões e F atributos por pregão.
Saída comum: um escalar por amostra (regressão do alvo padronizado).
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Perceptron multicamadas sobre a janela achatada (L*F entradas).

    Cada camada oculta: Linear -> ReLU -> Dropout. Com `hidden=()` vira uma regressão linear
    sobre os L*F valores da janela (um modelo autorregressivo linear).
    O achatamento descarta a noção de ordem: cada (passo, atributo) é só uma coordenada a mais,
    com peso próprio, e o nº de parâmetros da 1ª camada cresce linearmente com L.
    """

    def __init__(self, window: int, n_features: int, hidden: tuple[int, ...], dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = window * n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RecurrentRegressor(nn.Module):
    """Rede recorrente seguida de uma cabeça linear sobre o último estado oculto.

    h_t = f(x_t, h_{t-1}) com os MESMOS pesos em todos os passos: o nº de parâmetros não depende
    de L, e a ordem dos passos é parte do cálculo. `cell` escolhe a célula: "rnn" (Elman, tanh),
    "lstm" ou "gru".
    """

    CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(self, n_features: int, cell: str = "lstm", hidden: int = 64, layers: int = 1,
                 dropout: float = 0.2):
        super().__init__()
        if cell not in self.CELLS:
            raise ValueError(f"célula desconhecida: {cell}")
        self.rnn = self.CELLS[cell](n_features, hidden, num_layers=layers, batch_first=True,
                                    dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)               # (lote, L, hidden): estado oculto em cada passo
        return self.head(out[:, -1]).squeeze(-1)  # usa só o estado após o último pregão


def build_model(kind: str, window: int, n_features: int, hidden=(128, 64), cell: str = "lstm",
                rnn_hidden: int = 64, rnn_layers: int = 1, dropout: float = 0.2) -> nn.Module:
    if kind == "mlp":
        return MLP(window, n_features, tuple(hidden), dropout=dropout)
    if kind == "rnn":
        return RecurrentRegressor(n_features, cell=cell, hidden=rnn_hidden, layers=rnn_layers, dropout=dropout)
    raise ValueError(f"modelo desconhecido: {kind}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
