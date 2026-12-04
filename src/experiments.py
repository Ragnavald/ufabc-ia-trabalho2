"""Definição declarativa dos grupos de experimentos.

Cada grupo é uma lista de variantes (rótulo, TrainConfig sem seed). Execuções com configuração
idêntica são compartilhadas entre grupos (cache pela chave da configuração), de modo que a
configuração de referência treinada no grupo "main" é reaproveitada nos demais.
"""
from __future__ import annotations

from dataclasses import replace

from .train import TrainConfig

MLP_BASE = TrainConfig(model="mlp", hidden=(512, 256))
CNN_BASE = TrainConfig(model="cnn", filters=(32, 64, 128))
BASES = {"MLP": MLP_BASE, "CNN": CNN_BASE}

SEEDS_MAIN = (0, 1, 2, 3, 4)
SEEDS_SWEEP = (0, 1, 2)


def _fmt(t: tuple) -> str:
    return "[" + ",".join(map(str, t)) + "]" if t else "[]"


def _per_model(param: str, values, fmt=str) -> list[tuple[str, str, TrainConfig]]:
    return [(name, fmt(v), replace(base, **{param: v})) for name, base in BASES.items() for v in values]


GROUPS: dict[str, dict] = {
    # 1) Comparação principal MLP x CNN (configurações de referência, 5 sementes).
    "main": dict(
        title="Comparação principal",
        seeds=SEEDS_MAIN,
        variants=[(name, "referência", base) for name, base in BASES.items()],
    ),
    # 2) Variação de arquitetura: profundidade/largura (MLP) e blocos/filtros (CNN).
    "arch": dict(
        title="Variação de arquitetura",
        seeds=SEEDS_SWEEP,
        variants=[("MLP", _fmt(h), replace(MLP_BASE, hidden=h))
                  for h in [(), (256,), (512,), (512, 256), (1024, 512, 256), (512, 256, 128, 64)]]
                 + [("CNN", _fmt(f), replace(CNN_BASE, filters=f))
                    for f in [(16, 32), (32, 64), (16, 32, 64), (32, 64, 128), (64, 128, 256),
                              (32, 64, 128, 256)]]
                 + [("CNN", "[32,64,128] x2 conv", replace(CNN_BASE, convs_per_block=2))],
    ),
    # 3) Otimizador.
    "optim": dict(title="Otimizador", seeds=SEEDS_SWEEP,
                  variants=_per_model("optimizer", ["sgd", "sgdm", "rmsprop", "adam"])),
    # 4) Tamanho do lote.
    "batch": dict(title="Tamanho do lote", seeds=SEEDS_SWEEP,
                  variants=_per_model("batch_size", [8, 16, 32, 64])),
    # 5) Resolução de entrada (parâmetros da MLP crescem com H*W; os da CNN não).
    "res": dict(title="Resolução da imagem", seeds=SEEDS_SWEEP,
                variants=_per_model("img_size", [32, 64, 96], fmt=lambda s: f"{s}px")),
    # 6) Aumento de dados.
    "aug": dict(title="Aumento de dados", seeds=SEEDS_SWEEP,
                variants=_per_model("augment", [False, True], fmt=lambda a: "com aug." if a else "sem aug.")),
    # 7) Permutação fixa dos pixels: destrói a estrutura espacial sem perder informação.
    "perm": dict(title="Pixels permutados", seeds=SEEDS_SWEEP,
                 variants=_per_model("permute_pixels", [False, True],
                                     fmt=lambda p: "permutado" if p else "original")),
    # 8) Eficiência amostral: fração do conjunto de treino.
    "datafrac": dict(title="Fração dos dados de treino", seeds=SEEDS_SWEEP,
                     variants=_per_model("train_fraction", [0.25, 0.5, 1.0], fmt=lambda f: f"{int(f * 100)}%")),
}


def expand(group: str) -> list[tuple[str, str, TrainConfig]]:
    """Lista (modelo, variante, config com seed) de um grupo."""
    g = GROUPS[group]
    return [(m, v, replace(cfg, seed=s)) for m, v, cfg in g["variants"] for s in g["seeds"]]
