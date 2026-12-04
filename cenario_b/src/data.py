"""Construção do dataset do Ibovespa e dos tensores de janelas deslizantes.

Fluxo:
    ibovespa_bruto.csv (OHLCV diário)
      -> build_dataset(): atributos por pregão (retorno, amplitude), alvos e rótulo de divisão
      -> ibovespa_dataset.csv
      -> make_bundle(): janelas (N, L, F) padronizadas com estatísticas do treino + alvos
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from .config import (DATASET_CSV, FEATURES, HISTORY_START, PERMUTATION_SEED, SPLITS, TASKS, TEST_START,
                     TRADING_DAYS, TRAIN_START, VAL_START)

MIN_AMP_PCT = 0.01  # piso da amplitude diária (em %) antes do log, evita log(0)
MIN_VOL_PCT = 0.01  # piso da volatilidade anualizada (em %) antes do log


# ---------------------------------------------------------------------------
# Dataset tabular (um registro por pregão)
# ---------------------------------------------------------------------------
def realized_vol(ret_pct: np.ndarray, start: int, stop: int) -> float:
    """Volatilidade realizada anualizada (%) dos retornos ret_pct[start:stop]."""
    r = ret_pct[start:stop]
    return float(np.sqrt(TRADING_DAYS * np.mean(r ** 2)))


def split_of(dates: pd.Series) -> np.ndarray:
    d = pd.to_datetime(dates)
    out = np.full(len(d), "historico", dtype=object)
    out[(d >= TRAIN_START) & (d < VAL_START)] = "treino"
    out[(d >= VAL_START) & (d < TEST_START)] = "validacao"
    out[d >= TEST_START] = "teste"
    return out


def build_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Gera o dataset a partir do OHLCV bruto (colunas date, open, high, low, close, volume).

    Atributos do pregão t (conhecidos no fechamento de t):
        ret_t     = 100 * ln(C_t / C_{t-1})
        log_amp_t = ln(100 * ln(H_t / L_t))
    Alvos para a origem t (só usam o futuro t+1, t+2, ...):
        alvo_vol5_t = ln( sqrt( 252/5 * sum_{k=1..5} ret_{t+k}^2 ) )   (vol. realizada anualizada, %)
        alvo_ret1_t = ret_{t+1}
    """
    raw = raw.sort_values("date").reset_index(drop=True)
    ret = 100.0 * np.log(raw["close"] / raw["close"].shift(1))  # calculado antes do corte de datas
    amp = 100.0 * np.log(raw["high"] / raw["low"])
    df = raw.assign(ret=ret, log_amp=np.log(np.maximum(amp, MIN_AMP_PCT)))
    df = df[df["date"] >= HISTORY_START].reset_index(drop=True)

    r = df["ret"].to_numpy()
    n = len(df)
    h = TASKS["vol"]["horizon"]
    vol = np.full(n, np.nan)
    for t in range(n - h):
        vol[t] = realized_vol(r, t + 1, t + 1 + h)
    df["alvo_vol5"] = np.log(np.maximum(vol, MIN_VOL_PCT))
    df["alvo_ret1"] = df["ret"].shift(-1)
    df["divisao"] = split_of(df["date"])
    return df[["date", "open", "high", "low", "close", "volume", "ret", "log_amp",
               "alvo_vol5", "alvo_ret1", "divisao"]]


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    if not DATASET_CSV.exists():
        raise FileNotFoundError(f"{DATASET_CSV} não existe: rode `python baixar_dados.py` primeiro.")
    return pd.read_csv(DATASET_CSV, dtype={"date": str})


# ---------------------------------------------------------------------------
# Janelas deslizantes
# ---------------------------------------------------------------------------
def step_permutation(window: int, seed: int = PERMUTATION_SEED) -> np.ndarray:
    """Permutação fixa das L posições da janela (a mesma para todas as amostras)."""
    return np.random.default_rng(seed).permutation(window)


def origin_indices(df: pd.DataFrame, window: int, horizon: int) -> dict[str, np.ndarray]:
    """Índices t (origem da previsão) de cada divisão.

    Uma origem pertence à divisão S se tanto t quanto o fim do alvo, t + horizon, caem em S
    (purga: nenhum alvo de treino usa retornos da validação, nenhum de validação usa o teste).
    A janela de entrada [t-L+1, t] pode avançar sobre o período anterior, que é passado conhecido.
    """
    split = df["divisao"].to_numpy()
    n = len(df)
    t = np.arange(window - 1, n - horizon)
    out = {}
    for s in SPLITS:
        out[s] = t[(split[t] == s) & (split[t + horizon] == s)]
    return out


def make_windows(z: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    """z: (T, F) -> (N, L, F), com a janela terminando (inclusive) em cada índice de idx."""
    offsets = np.arange(-window + 1, 1)
    return z[idx[:, None] + offsets[None, :]]


@dataclass
class SeriesBundle:
    task: str
    window: int
    features: tuple[str, ...]
    permute_steps: bool
    x: dict[str, torch.Tensor]          # divisão -> (N, L, F) float32, padronizado
    y: dict[str, torch.Tensor]          # divisão -> (N,) float32, alvo padronizado
    y_raw: dict[str, np.ndarray]        # alvo na escala original
    naive_raw: dict[str, np.ndarray]    # previsão ingênua (persistência da vol. / retorno zero)
    idx: dict[str, np.ndarray]          # índice da origem t no dataset
    dates: dict[str, np.ndarray]
    close: dict[str, np.ndarray]        # fechamento em t
    close_next: dict[str, np.ndarray]   # fechamento em t+1
    feat_mean: np.ndarray
    feat_std: np.ndarray
    y_mean: float
    y_std: float
    perm: np.ndarray | None = field(default=None)

    def inverse(self, y_std: np.ndarray | torch.Tensor) -> np.ndarray:
        y = y_std.detach().cpu().numpy() if isinstance(y_std, torch.Tensor) else np.asarray(y_std)
        return y * self.y_std + self.y_mean

    @property
    def n_features(self) -> int:
        return len(self.features)

    def sizes(self) -> dict[str, int]:
        return {s: len(self.idx[s]) for s in SPLITS}


def naive_forecast(df: pd.DataFrame, task: str, idx: np.ndarray) -> np.ndarray:
    """Previsão ingênua na escala do alvo.

    vol: log da volatilidade realizada dos últimos 5 pregões (persistência / passeio aleatório da vol.)
    ret: retorno zero (passeio aleatório do preço: amanhã fecha igual a hoje)
    """
    if task == "ret":
        return np.zeros(len(idx))
    r = df["ret"].to_numpy()
    h = TASKS["vol"]["horizon"]
    v = np.array([realized_vol(r, t - h + 1, t + 1) for t in idx])
    return np.log(np.maximum(v, MIN_VOL_PCT))


def make_bundle(task: str = "vol", window: int = 60, features: tuple[str, ...] = FEATURES,
                permute_steps: bool = False, df: pd.DataFrame | None = None) -> SeriesBundle:
    if df is None:
        df = load_dataset()
    if task not in TASKS:
        raise ValueError(f"tarefa desconhecida: {task}")
    horizon, target = TASKS[task]["horizon"], TASKS[task]["target"]

    feats = df[list(features)].to_numpy(dtype=np.float64)
    train_rows = (df["divisao"] == "treino").to_numpy()
    mu, sd = feats[train_rows].mean(0), feats[train_rows].std(0)
    z = ((feats - mu) / sd).astype(np.float32)
    if np.isnan(z).any():
        raise ValueError("atributos com NaN no dataset")

    idx = origin_indices(df, window, horizon)
    y_all = df[target].to_numpy(dtype=np.float64)
    y_mu, y_sd = float(y_all[idx["treino"]].mean()), float(y_all[idx["treino"]].std())
    perm = step_permutation(window) if permute_steps else None

    close = df["close"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    x, y, y_raw, naive, dd, c0, c1 = {}, {}, {}, {}, {}, {}, {}
    for s, ii in idx.items():
        w = make_windows(z, ii, window)
        if perm is not None:
            w = w[:, perm, :]
        x[s] = torch.from_numpy(np.ascontiguousarray(w))
        y_raw[s] = y_all[ii]
        y[s] = torch.from_numpy(((y_all[ii] - y_mu) / y_sd).astype(np.float32))
        naive[s] = naive_forecast(df, task, ii)
        dd[s], c0[s], c1[s] = dates[ii], close[ii], close[ii + 1]
    return SeriesBundle(task, window, tuple(features), permute_steps, x, y, y_raw, naive, idx, dd, c0, c1,
                        mu, sd, y_mu, y_sd, perm)
