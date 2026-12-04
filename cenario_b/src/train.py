"""Configuração, laço de treino, seleção do melhor modelo e avaliação (regressão)."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn

from .config import FEATURES
from .data import SeriesBundle, make_bundle
from .models import build_model, count_params

DEFAULT_LR = {"sgd": 1e-2, "sgdm": 1e-2, "rmsprop": 1e-3, "adam": 1e-3}
GRAD_CLIP = 1.0  # norma máxima do gradiente (padrão para RNNs; aplicado aos dois modelos)


@dataclass(frozen=True)
class TrainConfig:
    model: str = "rnn"                       # "mlp" | "rnn"
    task: str = "vol"                        # "vol" | "ret"
    window: int = 60                         # L: pregões na janela de entrada
    features: tuple[str, ...] = FEATURES     # atributos por pregão
    hidden: tuple[int, ...] = (128, 64)      # MLP: neurônios por camada oculta
    cell: str = "lstm"                       # RNN: "rnn" | "lstm" | "gru"
    rnn_hidden: int = 64                     # RNN: dimensão do estado oculto
    rnn_layers: int = 1                      # RNN: camadas recorrentes empilhadas
    dropout: float = 0.2
    optimizer: str = "adam"                  # "sgd" | "sgdm" | "rmsprop" | "adam"
    lr: float | None = None                  # None -> DEFAULT_LR[optimizer]
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 60
    permute_steps: bool = False              # permutação fixa dos passos da janela
    seed: int = 0

    @property
    def resolved_lr(self) -> float:
        return self.lr if self.lr is not None else DEFAULT_LR[self.optimizer]

    def canonical(self) -> dict:
        """Só os campos relevantes ao modelo escolhido (base da chave de cache)."""
        d = asdict(self)
        if self.model == "mlp":
            for k in ("cell", "rnn_hidden", "rnn_layers"):
                d.pop(k)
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


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 512) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def std_mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """MSE no alvo padronizado (a mesma escala da função de perda)."""
    return float(torch.mean((predict(model, x) - y) ** 2))


def task_metrics(bundle: SeriesBundle, split: str, pred_raw: np.ndarray) -> dict:
    """Métricas na escala original do alvo, comparadas com a previsão ingênua."""
    y, naive = bundle.y_raw[split], bundle.naive_raw[split]
    mse, mse_naive = mean_squared_error(y, pred_raw), mean_squared_error(y, naive)
    m = {
        "mse": float(mse), "rmse": float(np.sqrt(mse)), "mae": float(mean_absolute_error(y, pred_raw)),
        "r2": float(r2_score(y, pred_raw)),
        "corr": float(np.corrcoef(y, pred_raw)[0, 1]) if np.std(pred_raw) > 0 else 0.0,
        "mse_naive": float(mse_naive), "mae_naive": float(mean_absolute_error(y, naive)),
        # Ganho sobre a previsão ingênua (R² fora da amostra): >0 = melhor que o ingênuo.
        "skill_naive": float(1.0 - mse / mse_naive),
    }
    if bundle.task == "vol":
        m["mae_vol_pp"] = float(np.mean(np.abs(np.exp(pred_raw) - np.exp(y))))
        m["mae_vol_pp_naive"] = float(np.mean(np.abs(np.exp(naive) - np.exp(y))))
    else:
        nz = y != 0
        # Direção indefinida para uma previsão sempre nula (ex.: passeio aleatório).
        m["dir_acc"] = (float(np.mean(np.sign(pred_raw[nz]) == np.sign(y[nz]))) if np.any(pred_raw != 0)
                        else float("nan"))
        m["frac_pred_alta"] = float(np.mean(pred_raw > 0))
        c0, c1 = bundle.close[split], bundle.close_next[split]
        price = c0 * np.exp(pred_raw / 100.0)
        m["price_mae"] = float(np.mean(np.abs(price - c1)))
        m["price_mae_naive"] = float(np.mean(np.abs(c0 - c1)))
        m["price_mape"] = float(np.mean(np.abs(price - c1) / c1) * 100)
    return m


def lag_saliency(model: nn.Module, bundle: SeriesBundle, split: str = "teste", batch: int = 512) -> list[float]:
    """Sensibilidade média |dŷ/dx| por defasagem (soma sobre atributos, média sobre amostras).

    Devolve uma lista indexada pela defasagem k = 0 (pregão mais recente) ... L-1, já desfeita a
    permutação quando houver, para mostrar quanto cada modelo usa de cada ponto do passado.
    """
    model.eval()
    x_all = bundle.x[split]
    total = torch.zeros(bundle.window)
    for i in range(0, len(x_all), batch):
        x = x_all[i:i + batch].clone().requires_grad_(True)
        grad, = torch.autograd.grad(model(x).sum(), x)
        total += grad.abs().sum(dim=(0, 2))
    sal = (total / len(x_all)).numpy()
    if bundle.perm is not None:  # posição p da janela permutada contém o passo original perm[p]
        orig = np.empty_like(sal)
        orig[bundle.perm] = sal
        sal = orig
    return sal[::-1].round(6).tolist()  # passo L-1 (mais recente) vira a defasagem 0


def train_run(cfg: TrainConfig, bundle: SeriesBundle | None = None, verbose: bool = False) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if bundle is None:
        bundle = make_bundle(cfg.task, cfg.window, cfg.features, cfg.permute_steps)
    gen = torch.Generator().manual_seed(cfg.seed)

    model = build_model(cfg.model, cfg.window, bundle.n_features, hidden=cfg.hidden, cell=cfg.cell,
                        rnn_hidden=cfg.rnn_hidden, rnn_layers=cfg.rnn_layers, dropout=cfg.dropout)
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.resolved_lr, cfg.weight_decay)
    criterion = nn.MSELoss()
    xtr, ytr = bundle.x["treino"], bundle.y["treino"]
    xva, yva = bundle.x["validacao"], bundle.y["validacao"]
    xte, yte = bundle.x["teste"], bundle.y["teste"]

    hist = {k: [] for k in ("train_loss", "train_loss_running", "val_loss", "test_loss_monitor", "epoch_time")}
    best_loss, best_epoch, best_state = float("inf"), 0, None
    n = len(ytr)

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(n, generator=gen)
        run_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            loss = criterion(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            run_loss += loss.item() * len(idx)
        # Perdas "limpas" (modo eval, sem dropout) para comparar treino x validação.
        tr, va = std_mse(model, xtr, ytr), std_mse(model, xva, yva)
        dt = time.perf_counter() - t0  # tempo da época = treino + avaliação de treino/validação
        # Monitoramento do teste por época: NUNCA usado para seleção de modelo/hiperparâmetros;
        # serve só para a análise a posteriori do orçamento de épocas (ver analyze.py).
        hist["test_loss_monitor"].append(std_mse(model, xte, yte))
        hist["train_loss"].append(tr); hist["train_loss_running"].append(run_loss / n)
        hist["val_loss"].append(va); hist["epoch_time"].append(dt)

        if va < best_loss:  # checkpoint do melhor modelo segundo a perda de validação
            best_loss, best_epoch = va, epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"  ep {epoch:3d} | train {tr:.4f} | val {va:.4f} | {dt:.2f}s")

    model.load_state_dict(best_state)
    pred = {s: bundle.inverse(predict(model, bundle.x[s])) for s in ("validacao", "teste")}
    times = np.cumsum(hist["epoch_time"])
    return {
        "key": cfg.key(),
        "config": cfg.canonical(),
        "n_params": count_params(model),
        "sizes": bundle.sizes(),
        "history": hist,
        "best_epoch": best_epoch,
        "time_total": float(times[-1]),
        "time_to_best": float(times[best_epoch - 1]),
        "sec_per_epoch": float(np.mean(hist["epoch_time"])),
        "val": task_metrics(bundle, "validacao", pred["validacao"]),
        "test": task_metrics(bundle, "teste", pred["teste"]),
        "test_pred": pred["teste"].round(5).tolist(),
        "saliency": lag_saliency(model, bundle),
        "torch_threads": torch.get_num_threads(),
    }
