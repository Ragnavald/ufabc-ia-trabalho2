"""Configuração, laço de treino, seleção do melhor modelo e avaliação."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from .config import N_CLASSES, PERMUTATION_SEED
from .data import DataBundle, apply_permutation, augment_batch, make_bundle, pixel_permutation, shift_images
from .models import build_model, count_params

DEFAULT_LR = {"sgd": 1e-2, "sgdm": 1e-2, "rmsprop": 1e-3, "adam": 1e-3}

# Translações usadas no teste de robustez, como fração do lado da imagem.
SHIFT_FRACS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)


@dataclass(frozen=True)
class TrainConfig:
    model: str = "cnn"                      # "mlp" | "cnn"
    hidden: tuple[int, ...] = (512, 256)    # MLP: neurônios por camada oculta
    filters: tuple[int, ...] = (32, 64, 128)  # CNN: filtros por bloco convolucional
    convs_per_block: int = 1                # CNN: convoluções por bloco
    dropout: float = 0.3
    img_size: int = 64
    optimizer: str = "adam"                 # "sgd" | "sgdm" | "rmsprop" | "adam"
    lr: float | None = None                 # None -> DEFAULT_LR[optimizer]
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 60
    augment: bool = True
    class_weights: bool = True
    permute_pixels: bool = False
    train_fraction: float = 1.0
    seed: int = 0

    @property
    def resolved_lr(self) -> float:
        return self.lr if self.lr is not None else DEFAULT_LR[self.optimizer]

    def canonical(self) -> dict:
        """Dicionário só com os campos relevantes ao modelo escolhido (base da chave de cache)."""
        d = asdict(self)
        if self.model == "mlp":
            d.pop("filters"); d.pop("convs_per_block")
        else:
            d.pop("hidden")
        d["lr"] = self.resolved_lr
        return json.loads(json.dumps(d))  # tuplas -> listas

    def key(self) -> str:
        return hashlib.md5(json.dumps(self.canonical(), sort_keys=True).encode()).hexdigest()[:12]


def make_optimizer(name: str, params, lr: float, wd: float) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd)
    if name == "sgdm":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    raise ValueError(f"otimizador desconhecido: {name}")


def class_weight_tensor(y: torch.Tensor) -> torch.Tensor:
    """Pesos inversamente proporcionais à frequência: w_c = N / (K * n_c)."""
    counts = torch.bincount(y, minlength=N_CLASSES).float()
    return len(y) / (N_CLASSES * counts.clamp(min=1))


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, bundle: DataBundle,
                   perm: torch.Tensor | None, batch: int = 128) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = bundle.normalize(x[i:i + batch])
        if perm is not None:
            xb = apply_permutation(xb, perm)
        out.append(model(xb))
    return torch.cat(out)


def _metrics(logits: torch.Tensor, y: torch.Tensor, criterion: nn.Module) -> dict:
    pred = logits.argmax(1)
    return {
        "loss": float(criterion(logits, y)),
        "acc": float(accuracy_score(y.numpy(), pred.numpy())),
        "f1_macro": float(f1_score(y.numpy(), pred.numpy(), average="macro",
                                   labels=list(range(N_CLASSES)), zero_division=0)),
    }


def shift_robustness(model: nn.Module, bundle: DataBundle, perm: torch.Tensor | None) -> dict:
    """Acurácia no teste sob translações (média das 4 direções) — sondagem do viés espacial."""
    res = {}
    for frac in SHIFT_FRACS:
        k = int(round(frac * bundle.img_size))
        accs = []
        for dx, dy in ((k, 0), (-k, 0), (0, k), (0, -k)):
            xs = shift_images(bundle.x_test, dx, dy)
            pred = predict_logits(model, xs, bundle, perm).argmax(1)
            accs.append(float((pred == bundle.y_test).float().mean()))
            if k == 0:
                break
        res[f"{frac:.2f}"] = float(np.mean(accs))
    return res


def train_run(cfg: TrainConfig, bundle: DataBundle | None = None, verbose: bool = False) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if bundle is None:
        bundle = make_bundle(cfg.img_size, cfg.train_fraction, fraction_seed=cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    model = build_model(cfg.model, cfg.img_size, N_CLASSES, hidden=cfg.hidden, filters=cfg.filters,
                        dropout=cfg.dropout, convs_per_block=cfg.convs_per_block)
    perm = pixel_permutation(cfg.img_size, PERMUTATION_SEED) if cfg.permute_pixels else None
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.resolved_lr, cfg.weight_decay)
    weights = class_weight_tensor(bundle.y_train) if cfg.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)

    hist = {k: [] for k in ("train_loss", "train_acc", "train_f1", "train_loss_running",
                            "train_acc_running", "val_loss", "val_acc", "val_f1",
                            "test_acc_monitor", "test_f1_monitor", "epoch_time")}
    best_loss, best_epoch, best_state = float("inf"), 0, None
    n = len(bundle.y_train)

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(n, generator=gen)
        run_loss, run_correct, seen = 0.0, 0, 0
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            if len(idx) < 2:  # BatchNorm exige > 1 amostra por lote em modo treino
                continue
            xb, yb = bundle.x_train[idx], bundle.y_train[idx]
            if cfg.augment:
                xb = augment_batch(xb, gen)
            xb = bundle.normalize(xb)
            if perm is not None:
                xb = apply_permutation(xb, perm)
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            run_correct += int((logits.argmax(1) == yb).sum())
            seen += len(idx)
        # Métricas "limpas" (modo eval, sem aumento/dropout) para comparar treino x validação.
        tr = _metrics(predict_logits(model, bundle.x_train, bundle, perm), bundle.y_train, criterion)
        va = _metrics(predict_logits(model, bundle.x_val, bundle, perm), bundle.y_val, criterion)
        dt = time.perf_counter() - t0  # tempo da época = treino + avaliação de treino/validação
        # Monitoramento do teste por época: NUNCA usado para seleção de modelo/hiperparâmetros;
        # serve apenas para a análise a posteriori do orçamento de épocas (ver analyze.py).
        te = _metrics(predict_logits(model, bundle.x_test, bundle, perm), bundle.y_test, criterion)
        hist["test_acc_monitor"].append(te["acc"]); hist["test_f1_monitor"].append(te["f1_macro"])

        hist["train_loss"].append(tr["loss"]); hist["train_acc"].append(tr["acc"]); hist["train_f1"].append(tr["f1_macro"])
        hist["train_loss_running"].append(run_loss / max(seen, 1))
        hist["train_acc_running"].append(run_correct / max(seen, 1))
        hist["val_loss"].append(va["loss"]); hist["val_acc"].append(va["acc"]); hist["val_f1"].append(va["f1_macro"])
        hist["epoch_time"].append(dt)

        if va["loss"] < best_loss:  # checkpoint do melhor modelo segundo a perda de validação
            best_loss, best_epoch = va["loss"], epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"  ep {epoch:3d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
                  f"val loss {va['loss']:.3f} acc {va['acc']:.3f} | {dt:.2f}s")

    model.load_state_dict(best_state)
    val_logits = predict_logits(model, bundle.x_val, bundle, perm)
    test_logits = predict_logits(model, bundle.x_test, bundle, perm)
    test = _metrics(test_logits, bundle.y_test, criterion)
    test["f1_weighted"] = float(f1_score(bundle.y_test.numpy(), test_logits.argmax(1).numpy(),
                                         average="weighted", zero_division=0))
    test["y_true"] = bundle.y_test.tolist()
    test["y_pred"] = test_logits.argmax(1).tolist()
    test["probs"] = torch.softmax(test_logits, 1).round(decimals=4).tolist()

    times = np.cumsum(hist["epoch_time"])
    return {
        "key": cfg.key(),
        "config": cfg.canonical(),
        "n_params": count_params(model),
        "n_train": n,
        "history": hist,
        "best_epoch": best_epoch,
        "time_total": float(times[-1]),
        "time_to_best": float(times[best_epoch - 1]),
        "sec_per_epoch": float(np.mean(hist["epoch_time"])),
        "val": _metrics(val_logits, bundle.y_val, criterion),
        "test": test,
        "shift_acc": shift_robustness(model, bundle, perm),
        "torch_threads": torch.get_num_threads(),
    }
