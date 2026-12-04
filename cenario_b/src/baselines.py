"""Referências não neurais, determinísticas, ajustadas só com o treino.

vol: média do treino; persistência (vol. dos últimos 5 pregões); HAR-RV (Corsi, 2009): regressão
     linear do log da vol. futura nos logs das vols. realizadas de 1, 5 e 22 pregões; HAR + amplitude;
     regressão linear sobre a janela achatada (mesma entrada da MLP).
ret: média do treino; retorno zero (passeio aleatório); regressão linear sobre a janela achatada.
"""
from __future__ import annotations

import numpy as np

from .config import TRADING_DAYS
from .data import MIN_VOL_PCT, SeriesBundle, load_dataset

HAR_LAGS = (1, 5, 22)


def _log_rv(r: np.ndarray, t: int, k: int) -> float:
    return float(np.log(max(np.sqrt(TRADING_DAYS * np.mean(r[t - k + 1:t + 1] ** 2)), MIN_VOL_PCT)))


def har_features(idx: np.ndarray, with_amplitude: bool = False) -> np.ndarray:
    df = load_dataset()
    r, la = df["ret"].to_numpy(), df["log_amp"].to_numpy()
    cols = [[_log_rv(r, t, k) for k in HAR_LAGS] for t in idx]
    if with_amplitude:
        cols = [c + [float(np.mean(la[t - k + 1:t + 1])) for k in HAR_LAGS] for c, t in zip(cols, idx)]
    return np.c_[np.ones(len(idx)), np.asarray(cols)]


def _ols(x_tr: np.ndarray, y_tr: np.ndarray, xs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    beta, *_ = np.linalg.lstsq(x_tr, y_tr, rcond=None)
    return {s: x @ beta for s, x in xs.items()}


def baseline_predictions(bundle: SeriesBundle, splits=("validacao", "teste")) -> dict[str, dict[str, np.ndarray]]:
    """nome -> divisão -> previsão na escala original do alvo."""
    y_tr = bundle.y_raw["treino"]
    out: dict[str, dict[str, np.ndarray]] = {
        "Média do treino": {s: np.full(len(bundle.idx[s]), y_tr.mean()) for s in splits},
    }
    naive_name = "Persistência (vol. últimos 5 pregões)" if bundle.task == "vol" else "Retorno zero (passeio aleatório)"
    out[naive_name] = {s: bundle.naive_raw[s] for s in splits}
    if bundle.task == "vol":
        for amp, name in ((False, "HAR-RV (linear)"), (True, "HAR-RV + amplitude (linear)")):
            out[name] = _ols(har_features(bundle.idx["treino"], amp), y_tr,
                             {s: har_features(bundle.idx[s], amp) for s in splits})
    flat = {s: np.c_[np.ones(len(bundle.idx[s])), bundle.x[s].reshape(len(bundle.idx[s]), -1).numpy()]
            for s in ("treino", *splits)}
    out["Regressão linear na janela"] = _ols(flat["treino"], y_tr, {s: flat[s] for s in splits})
    return out
