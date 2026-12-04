"""Definição declarativa dos grupos de experimentos.

Cada grupo é uma lista de variantes (família, rótulo, TrainConfig sem seed). Execuções com
configuração idêntica são compartilhadas entre grupos (cache pela chave da configuração), de modo
que a configuração de referência treinada no grupo "main" é reaproveitada nos demais.
Família "MLP" = baseline densa; família "RNN" = rede recorrente (célula LSTM na referência).
"""
from __future__ import annotations

from dataclasses import replace

from .train import TrainConfig

MLP_BASE = TrainConfig(model="mlp", hidden=(128, 64))
RNN_BASE = TrainConfig(model="rnn", cell="lstm", rnn_hidden=64, rnn_layers=1)
BASES = {"MLP": MLP_BASE, "RNN": RNN_BASE}

SEEDS_MAIN = (0, 1, 2, 3, 4)
SEEDS_SWEEP = (0, 1, 2)

CELL_NAMES = {"rnn": "RNN simples", "lstm": "LSTM", "gru": "GRU"}


def _fmt(t: tuple) -> str:
    return "[" + ",".join(map(str, t)) + "]" if t else "[] (linear)"


def _per_model(param: str, values, fmt=str) -> list[tuple[str, str, TrainConfig]]:
    return [(name, fmt(v), replace(base, **{param: v})) for name, base in BASES.items() for v in values]


GROUPS: dict[str, dict] = {
    # 1) Comparação principal MLP x LSTM na previsão de volatilidade (5 sementes).
    "main": dict(title="Comparação principal (volatilidade)", seeds=SEEDS_MAIN,
                 variants=[(name, "referência", base) for name, base in BASES.items()]),
    # 2) Tipo de célula recorrente.
    "cell": dict(title="Célula recorrente", seeds=SEEDS_SWEEP,
                 variants=[("RNN", CELL_NAMES[c], replace(RNN_BASE, cell=c)) for c in ("rnn", "lstm", "gru")]),
    # 3) Arquitetura: camadas/neurônios (MLP) e unidades/camadas recorrentes (RNN).
    "arch": dict(title="Variação de arquitetura", seeds=SEEDS_SWEEP,
                 variants=[("MLP", _fmt(h), replace(MLP_BASE, hidden=h))
                           for h in [(), (32,), (128,), (128, 64), (256, 128, 64)]]
                          + [("RNN", f"{u} un.", replace(RNN_BASE, rnn_hidden=u)) for u in (16, 32, 64, 128)]
                          + [("RNN", "64 un. x2 camadas", replace(RNN_BASE, rnn_layers=2))]),
    # 4) Otimizador.
    "optim": dict(title="Otimizador", seeds=SEEDS_SWEEP,
                  variants=_per_model("optimizer", ["sgd", "sgdm", "rmsprop", "adam"])),
    # 5) Tamanho do lote.
    "batch": dict(title="Tamanho do lote", seeds=SEEDS_SWEEP,
                  variants=_per_model("batch_size", [16, 32, 64, 128])),
    # 6) Comprimento da janela (parâmetros da MLP crescem com L; os da RNN não).
    "window": dict(title="Comprimento da janela", seeds=SEEDS_SWEEP,
                   variants=_per_model("window", [5, 20, 60, 120, 250], fmt=lambda w: f"L={w}")),
    # 7) Permutação fixa dos passos da janela: destrói a ordem temporal sem perder informação.
    "perm": dict(title="Passos de tempo permutados", seeds=SEEDS_SWEEP,
                 variants=_per_model("permute_steps", [False, True],
                                     fmt=lambda p: "permutado" if p else "original")),
    # 8) Atributos de entrada: série univariada (só retorno) x multivariada (retorno + amplitude).
    "feat": dict(title="Atributos de entrada", seeds=SEEDS_SWEEP,
                 variants=_per_model("features", [("ret",), ("ret", "log_amp")],
                                     fmt=lambda f: "retorno + amplitude" if len(f) > 1 else "só retorno")),
    # 9) Tarefa complementar: retorno (preço) do próximo pregão.
    "ret": dict(title="Retorno do próximo pregão", seeds=SEEDS_MAIN,
                variants=[(name, "referência", replace(base, task="ret")) for name, base in BASES.items()]),
}


def expand(group: str) -> list[tuple[str, str, TrainConfig]]:
    """Lista (família, variante, config com seed) de um grupo."""
    g = GROUPS[group]
    return [(m, v, replace(cfg, seed=s)) for m, v, cfg in g["variants"] for s in g["seeds"]]
