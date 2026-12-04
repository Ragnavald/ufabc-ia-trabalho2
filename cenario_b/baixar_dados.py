"""Baixa o histórico diário do Ibovespa (^BVSP) e cria o dataset do Cenário B.

Uso:
    python baixar_dados.py                # baixa tudo do Yahoo Finance e gera os CSVs
    python baixar_dados.py --so-dataset   # só regera o dataset a partir do CSV bruto já salvo

Saídas em data/:
    ibovespa_bruto.csv    OHLCV diário completo (1993 em diante), uma linha por pregão
    ibovespa_dataset.csv  atributos, alvos e divisão treino/validação/teste (ver src/data.py)
    metadados.json        fonte, data do download, contagens e períodos

Os CSVs já vêm salvos no projeto: baixar de novo muda o fim da série (e o Yahoo às vezes
revisa valores antigos), então os resultados publicados usam os arquivos versionados.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.config import (DATA_DIR, DATASET_CSV, META_JSON, RAW_CSV, SPLITS, TASKS, TEST_START, TICKER, TRAIN_START,
                        VAL_START, YAHOO_URL)
from src.data import build_dataset, origin_indices

BRT = timezone(timedelta(hours=-3))  # B3 não tem horário de verão desde 2019; só a data importa aqui


def download_raw() -> tuple[pd.DataFrame, str]:
    now = datetime.now(timezone.utc)
    url = YAHOO_URL.format(start=0, end=int(now.timestamp()))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    res = payload["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(res["meta"]["exchangeTimezoneName"])
                  .strftime("%Y-%m-%d"),
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"], "volume": q["volume"],
    })
    n_api = len(df)
    df = df.dropna(subset=["open", "high", "low", "close"])  # feriados vêm como linhas vazias
    # A barra do dia do download pode ser de um pregão ainda aberto (parcial): fica de fora.
    today = now.astimezone(BRT).strftime("%Y-%m-%d")
    df = df[df["date"] < today]
    print(f"API: {n_api} linhas; {len(df)} pregões completos de {df.date.iloc[0]} a {df.date.iloc[-1]}")
    return df.reset_index(drop=True), now.isoformat(timespec="seconds")


def check_raw(df: pd.DataFrame) -> None:
    assert df["date"].is_monotonic_increasing and not df["date"].duplicated().any(), "datas fora de ordem/duplicadas"
    px = df[["open", "high", "low", "close"]]
    assert (px > 0).all().all(), "preços não positivos"
    assert (df["high"] >= px.max(axis=1) - 1e-6).all(), "máxima menor que abertura/fechamento"
    assert (df["low"] <= px.min(axis=1) + 1e-6).all(), "mínima maior que abertura/fechamento"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so-dataset", action="store_true", help="não baixa; regera o dataset do CSV bruto")
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.so_dataset:
        raw = pd.read_csv(RAW_CSV, dtype={"date": str})
        meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
        downloaded_at = meta.get("baixado_em_utc")
    else:
        raw, downloaded_at = download_raw()
        check_raw(raw)
        raw.to_csv(RAW_CSV, index=False, float_format="%.6f")

    check_raw(raw)
    ds = build_dataset(raw)
    ds.to_csv(DATASET_CSV, index=False, float_format="%.6f")

    counts = {}
    for task, spec in TASKS.items():
        idx = origin_indices(ds, window=1, horizon=spec["horizon"])
        counts[task] = {s: int(len(idx[s])) for s in SPLITS}
    meta = {
        "fonte": "Yahoo Finance, API v8/chart, barras diárias",
        "ticker": TICKER,
        "url": YAHOO_URL.split("?")[0],
        "baixado_em_utc": downloaded_at,
        "bruto": {"pregoes": len(raw), "inicio": raw.date.iloc[0], "fim": raw.date.iloc[-1]},
        "dataset": {"pregoes": len(ds), "inicio": ds.date.iloc[0], "fim": ds.date.iloc[-1]},
        "divisao_por_data": {"treino": [TRAIN_START, VAL_START], "validacao": [VAL_START, TEST_START],
                             "teste": [TEST_START, None]},
        "amostras_por_tarefa": counts,
        "pregoes_por_divisao": ds["divisao"].value_counts().to_dict(),
        "maiores_variacoes_diarias_pct": (ds.loc[ds.ret.abs().nlargest(5).index, ["date", "ret"]]
                                          .round(2).to_dict("records")),
    }
    META_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"dataset: {len(ds)} pregões de {ds.date.iloc[0]} a {ds.date.iloc[-1]} -> {DATASET_CSV.name}")
    print("amostras (origens) por tarefa:", json.dumps(counts))
    assert np.isfinite(ds[["ret", "log_amp"]].to_numpy()).all()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
