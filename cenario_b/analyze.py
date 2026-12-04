"""Gera as figuras (results/figures) e tabelas (results/tables, results/summary.md)
a partir das execuções salvas em results/runs/ por run_experiments.py.

Uso:
    python analyze.py            # tudo (EDA + todos os grupos disponíveis)
    python analyze.py --no-eda   # pula as figuras de análise exploratória
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.baselines import baseline_predictions  # noqa: E402
from src.config import FIG_DIR, RESULTS_DIR, RUNS_DIR, SPLITS, TABLE_DIR, TEST_START, TRAIN_START, VAL_START  # noqa: E402
from src.data import load_dataset, make_bundle  # noqa: E402
from src.experiments import GROUPS  # noqa: E402
from src.experiments import expand as _expand  # noqa: E402
from src.train import task_metrics  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Estilo: o mesmo do Cenário A. Cor = família do modelo (MLP azul, recorrente laranja);
# referências não neurais e a série real em tons neutros.
# ---------------------------------------------------------------------------
MODELS = ("MLP", "RNN")
DISPLAY = {"MLP": "MLP", "RNN": "LSTM"}
COLORS = {"MLP": "#257de0", "RNN": "#f47230"}
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
SPLIT_PT = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}
NAIVE_VOL, HAR, HAR_AMP = "Persistência (vol. últimos 5 pregões)", "HAR-RV (linear)", "HAR-RV + amplitude (linear)"
NAIVE_RET = "Retorno zero (passeio aleatório)"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 9.5,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2.0, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})

METRIC_LABELS = {
    "test_mse": "MSE (teste)", "test_mae": "MAE (teste)", "test_skill": "Ganho sobre o ingênuo (teste)",
    "best_epoch": "Época da melhor validação", "time_to_best": "Tempo até a melhor época (s)",
    "sec_per_epoch": "Tempo por época (s)", "n_params": "Parâmetros treináveis",
}


EPOCHS_OVERRIDE: int | None = None  # só para depurar contra execuções curtas (--epochs)


def expand(group: str):
    if EPOCHS_OVERRIDE is None:
        return _expand(group)
    from dataclasses import replace
    return [(m, v, replace(c, epochs=EPOCHS_OVERRIDE)) for m, v, c in _expand(group)]


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  figura: results/figures/{name}.png")


def pm(mean: float, std: float, fmt: str = ".3f") -> str:
    return f"{mean:{fmt}} ± {std:{fmt}}" if np.isfinite(std) else f"{mean:{fmt}}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt_int(n: float) -> str:
    return f"{int(n):,}".replace(",", ".")


def date_axis(ax, fmt: str = "%Y") -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


# ---------------------------------------------------------------------------
# Carregamento das execuções
# ---------------------------------------------------------------------------

def load_runs(runs_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in runs_dir.glob("*.json")}


def group_frame(group: str, runs: dict[str, dict]) -> tuple[pd.DataFrame, dict]:
    """DataFrame (uma linha por execução) + dict (família, variante, seed) -> run."""
    rows, by_id = [], {}
    for model, variant, cfg in expand(group):
        r = runs.get(cfg.key())
        if r is None:
            continue
        by_id[(model, variant, cfg.seed)] = r
        t, v = r["test"], r["val"]
        rows.append(dict(
            group=group, model=model, variant=variant, seed=cfg.seed, key=cfg.key(), window=cfg.window,
            n_params=r["n_params"], best_epoch=r["best_epoch"], time_to_best=r["time_to_best"],
            time_total=r["time_total"], sec_per_epoch=r["sec_per_epoch"],
            val_mse=v["mse"], val_mae=v["mae"], val_skill=v["skill_naive"],
            test_mse=t["mse"], test_rmse=t["rmse"], test_mae=t["mae"], test_r2=t["r2"], test_corr=t["corr"],
            test_skill=t["skill_naive"], test_mae_pp=t.get("mae_vol_pp", np.nan),
            test_dir_acc=t.get("dir_acc", np.nan), test_price_mae=t.get("price_mae", np.nan),
            test_price_mape=t.get("price_mape", np.nan), test_frac_up=t.get("frac_pred_alta", np.nan),
        ))
    return pd.DataFrame(rows), by_id


def variant_order(group: str, model: str | None = None) -> list[str]:
    seen = []
    for m, v, _ in GROUPS[group]["variants"]:
        if (model is None or m == model) and v not in seen:
            seen.append(v)
    return seen


def model_label(model: str, group: str) -> str:
    return "Recorrente" if group == "cell" else DISPLAY[model]


def summarize(df: pd.DataFrame, group: str) -> pd.DataFrame:
    order = {v: i for i, v in enumerate(variant_order(group))}
    out = []
    for (model, variant), g in df.groupby(["model", "variant"], sort=False):
        row = {
            "Modelo": model_label(model, group), "Variante": variant, "n": len(g),
            "Parâmetros": fmt_int(g.n_params.iloc[0]),
            "MSE teste": pm(g.test_mse.mean(), g.test_mse.std(), ".4f"),
            "MAE teste": pm(g.test_mae.mean(), g.test_mae.std()),
            "Ganho s/ ingênuo": pm(g.test_skill.mean(), g.test_skill.std()),
            "MSE val.": pm(g.val_mse.mean(), g.val_mse.std(), ".4f"),
        }
        if group == "ret":
            row["Acerto de direção"] = pm(g.test_dir_acc.mean(), g.test_dir_acc.std())
            row["MAE preço (pts)"] = pm(g.test_price_mae.mean(), g.test_price_mae.std(), ".0f")
        else:
            row["MAE vol. (p.p.)"] = pm(g.test_mae_pp.mean(), g.test_mae_pp.std(), ".2f")
        row.update({
            "Melhor época": pm(g.best_epoch.mean(), g.best_epoch.std(), ".1f"),
            "Tempo até melhor (s)": pm(g.time_to_best.mean(), g.time_to_best.std(), ".1f"),
            "s/época": f"{g.sec_per_epoch.mean():.2f}",
            "_m": MODELS.index(model), "_v": order.get(variant, 99),
        })
        out.append(row)
    return pd.DataFrame(out).sort_values(["_m", "_v"]).drop(columns=["_m", "_v"])


def seed_mean_pred(runs: list[dict]) -> np.ndarray:
    return np.mean([r["test_pred"] for r in runs], axis=0)


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Teste de Diebold-Mariano (perda quadrática), variância HAC de Newey-West com h-1 defasagens.

    Estatística > 0: o modelo 1 erra mais que o 2. Devolve (estatística, p-valor bilateral).
    """
    d = e1 ** 2 - e2 ** 2
    n, dc = len(d), d - d.mean()
    var = dc @ dc / n
    for k in range(1, h):
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / math.sqrt(var / n)
    return float(stat), float(math.erfc(abs(stat) / math.sqrt(2)))


# ---------------------------------------------------------------------------
# Análise exploratória
# ---------------------------------------------------------------------------

def shade_splits(ax, label: bool = False, y: float = 0.97) -> None:
    end = pd.Timestamp("2027-01-01")
    for s, (a, b), alpha in (("validacao", (VAL_START, TEST_START), 0.55), ("teste", (TEST_START, end), 1.0)):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=GRID, alpha=alpha, lw=0, zorder=0)
    if label:
        for s, x in (("treino", "2009-06-01"), ("validacao", "2021-01-01"), ("teste", "2025-01-01")):
            ax.text(pd.Timestamp(x), y, SPLIT_PT[s], transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8.5, color=INK2, fontweight="bold")


def acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = x - x.mean()
    den = x @ x
    return np.array([(x[k:] @ x[:-k]) / den for k in range(1, lags + 1)])


def eda() -> str:
    print("EDA")
    df = load_dataset()
    d = pd.to_datetime(df["date"])
    used = (d >= TRAIN_START).to_numpy()
    du, dfu = d[used], df[used]

    # 1) Série completa: preço, retorno e volatilidade realizada (alvo), com as divisões.
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
    axes[0].plot(du, dfu["close"], color=INK, lw=1.0)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_int(v)))
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_yticks([10_000, 20_000, 50_000, 100_000, 200_000])
    axes[0].set(ylabel="Pontos (escala log)")
    axes[0].set_title("Ibovespa: fechamento diário")
    axes[1].plot(du, dfu["ret"], color=NEUTRAL, lw=0.6)
    axes[1].set(ylabel="Retorno log. (%)")
    axes[1].set_title("Retorno diário")
    for date, txt, ha in (("2008-10-15", "crise de 2008", "center"), ("2020-03-12", "covid-19", "center"),
                          ("2026-10-26", "26/10/2026", "right")):
        row = dfu[dfu["date"] == date]
        if len(row):
            v = row["ret"].iloc[0]
            axes[1].text(pd.Timestamp(date), v - 0.8, f"{txt}: {v:+.1f}%".replace(".", ","), ha=ha, va="top",
                         fontsize=8, color=INK2)
    axes[1].set_ylim(-20, 16)
    vol = np.exp(dfu["alvo_vol5"])
    axes[2].plot(du, vol, color=INK2, lw=0.6)
    axes[2].set_yscale("log")
    axes[2].set_yticks([2, 5, 10, 20, 50, 100, 200])
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    axes[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].set(ylabel="% ao ano (escala log)")
    axes[2].set_title("Alvo: volatilidade realizada dos 5 pregões seguintes (anualizada)")
    for i, ax in enumerate(axes):
        shade_splits(ax, label=(i == 0))
    axes[2].set_xlim(du.iloc[0], du.iloc[-1])
    date_axis(axes[2])
    fig.tight_layout()
    save(fig, "eda_serie")

    # 2) Fatos estilizados: caudas pesadas, autocorrelação de r ~ 0 e de |r| alta e persistente.
    tr = df[df["divisao"] == "treino"]
    r = tr["ret"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    ax = axes[0]
    bins = np.linspace(-12, 12, 97)
    ax.hist(r, bins=bins, density=True, color=NEUTRAL, alpha=0.85, edgecolor="white", linewidth=0.3)
    xs = np.linspace(-12, 12, 400)
    ax.plot(xs, np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi)), color=INK, lw=1.2)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
    kurt = float(pd.Series(r).kurt())
    ax.text(0.03, 0.97, f"curtose em excesso = {kurt:.1f}\n(normal = 0)", transform=ax.transAxes, va="top",
            fontsize=8.5, color=INK2)
    ax.text(4.2, 0.02, "normal com a\nmesma variância", fontsize=8, color=INK)
    ax.set(xlabel="Retorno diário (%)", ylabel="Densidade (escala log)")
    ax.set_title("Distribuição dos retornos (treino)")

    ax = axes[1]
    L = 60
    k = np.arange(1, L + 1)
    a_r, a_abs = acf(r, L), acf(np.abs(r), L)
    band = 1.96 / np.sqrt(len(r))
    ax.axhspan(-band, band, color=GRID, lw=0)
    ax.plot(k, a_abs, color=INK, lw=1.8, marker="o", ms=3)
    ax.plot(k, a_r, color=NEUTRAL, lw=1.8, marker="o", ms=3)
    ax.text(L, a_abs[-1] + 0.03, "|retorno|", ha="right", fontsize=8.5, color=INK)
    ax.text(L, a_r[-1] - 0.05, "retorno", ha="right", va="top", fontsize=8.5, color=INK2)
    ax.set(xlabel="Defasagem (pregões)", ylabel="Autocorrelação", ylim=(-0.12, 0.42), xlim=(0, L + 1))
    ax.set_title("Autocorrelação (treino)")
    ax.text(1, -0.105, f"faixa cinza: ±1,96/√n (n = {len(r)})", fontsize=8, color=INK2)

    ax = axes[2]
    data = [np.exp(df.loc[df["divisao"] == s, "alvo_vol5"].dropna()) for s in SPLITS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5),
                    boxprops=dict(facecolor=GRID, edgecolor=NEUTRAL), whiskerprops=dict(color=NEUTRAL),
                    capprops=dict(color=NEUTRAL))
    for i, v in enumerate(data, 1):
        ax.text(i + 0.3, np.median(v), f"{np.median(v):.1f}%", va="center", fontsize=8.5, color=INK2)
    ax.set_xticks([1, 2, 3], [SPLIT_PT[s] for s in SPLITS])
    ax.set(ylabel="Vol. realizada 5 pregões (% a.a.)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Alvo por divisão (sem outliers)")
    fig.tight_layout()
    save(fig, "eda_fatos_estilizados")

    # 3) Esquema da janela deslizante (entrada L = 60, alvo = 5 pregões seguintes).
    t = int(np.where(df["date"] >= "2018-06-01")[0][0])
    L, h = 60, 5
    rel = np.arange(-L - 9, h + 11)  # pregões relativos à origem t
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    for ax, col, lab in ((axes[0], "ret", "Retorno (%)"), (axes[1], "log_amp", "log amplitude")):
        vals = df[col].to_numpy()[t + rel]
        ax.axvspan(-L + 0.5, 0.5, color="#cce3fd", lw=0, zorder=0)
        ax.axvspan(0.5, h + 0.5, color="#fde3d3", lw=0, zorder=0)
        ax.plot(rel, vals, color=INK2, lw=1.2, marker="o", ms=2.5)
        ax.set_ylabel(lab)
        ax.margins(y=0.25)
    axes[0].text(-L / 2, 1.0, f"entrada: L = {L} pregões (t−59 … t) × 2 atributos", ha="center", va="bottom",
                 transform=axes[0].get_xaxis_transform(), fontsize=8.5, color=INK)
    axes[0].text(h / 2 + 0.5, 1.0, "alvo: t+1 … t+5", ha="center", va="bottom",
                 transform=axes[0].get_xaxis_transform(), fontsize=8.5, color=INK)
    axes[0].set_title(f"Uma amostra (origem t = {pd.Timestamp(df['date'].iloc[t]):%d/%m/%Y})", pad=18)
    axes[1].set_xlabel("Pregões em relação à origem t")
    fig.text(0.01, -0.03, "MLP: a janela vira um vetor de 120 = 60 × 2 posições (achatamento). "
             "LSTM: recebe a sequência de 60 passos, cada um com 2 atributos, em ordem.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "eda_janela")

    # Tabela descritiva por divisão.
    rows = []
    b = make_bundle("vol", 60)
    for s in SPLITS:
        g = df[df["divisao"] == s]
        rr = g["ret"]
        rows.append({
            "Divisão": SPLIT_PT[s], "Período": f"{g.date.iloc[0]} a {g.date.iloc[-1]}", "Pregões": len(g),
            "Amostras (vol)": len(b.idx[s]),
            "Ibovespa início → fim": f"{fmt_int(g.close.iloc[0])} → {fmt_int(g.close.iloc[-1])}",
            "Retorno médio (%/dia)": f"{rr.mean():.3f}", "Vol. anualizada (%)": f"{rr.std() * np.sqrt(252):.1f}",
            "Curtose em excesso": f"{rr.kurt():.1f}", "Pior / melhor dia (%)": f"{rr.min():.1f} / {rr.max():.1f}",
            "Vol. 5d mediana (%)": f"{np.exp(g.alvo_vol5.dropna()).median():.1f}",
        })
    desc = pd.DataFrame(rows)
    desc.to_csv(TABLE_DIR / "eda_descritiva.csv", index=False)
    acf_tab = pd.DataFrame({"Defasagem": [1, 5, 22, 60], "ACF retorno": [f"{a_r[k - 1]:.3f}" for k in (1, 5, 22, 60)],
                            "ACF |retorno|": [f"{a_abs[k - 1]:.3f}" for k in (1, 5, 22, 60)]})
    return "\n".join(["## Dados (Ibovespa, ^BVSP, Yahoo Finance)\n", md_table(desc), "",
                      f"Autocorrelação no treino (banda de 95% sob ruído branco: ±{band:.3f}):\n", md_table(acf_tab), ""])


# ---------------------------------------------------------------------------
# Comparação principal (volatilidade) e tarefa de retorno
# ---------------------------------------------------------------------------

def mean_std_curves(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([r["history"][key] for r in runs])
    return a.mean(0), a.std(0)


def runs_of(by_id: dict, model: str, variant: str | None = None) -> list[dict]:
    return [r for (m, v, _), r in by_id.items() if m == model and (variant is None or v == variant)]


def learning_curves(by_id: dict, name: str, title: str, ylim: tuple) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for ax, m in zip(axes, MODELS):
        rs = runs_of(by_id, m)
        ep = np.arange(1, len(rs[0]["history"]["val_loss"]) + 1)
        mu_t, sd_t = mean_std_curves(rs, "train_loss")
        mu_v, sd_v = mean_std_curves(rs, "val_loss")
        ax.plot(ep, mu_t, color=COLORS[m], lw=1.4, ls=(0, (4, 2)), label="treino")
        ax.fill_between(ep, mu_t - sd_t, mu_t + sd_t, color=COLORS[m], alpha=0.10, lw=0)
        ax.plot(ep, mu_v, color=COLORS[m], lw=2, label="validação")
        ax.fill_between(ep, mu_v - sd_v, mu_v + sd_v, color=COLORS[m], alpha=0.18, lw=0)
        best = np.mean([r["best_epoch"] for r in rs])
        ax.axvline(best, color=COLORS[m], lw=0.8, alpha=0.6)
        ax.text(best + 0.8, ylim[1] * 0.97, f"melhor época\n(média {best:.1f})", fontsize=8, color=INK2, va="top")
        ax.set(xlabel="Época", xlim=(1, ep[-1]), ylim=ylim)
        ax.set_title(f"{DISPLAY[m]}: {title}")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("MSE (alvo padronizado)")
    fig.text(0.01, -0.05, f"Média de {len(runs_of(by_id, 'MLP'))} sementes; faixas = ±1 desvio-padrão. Perda de "
             "treino medida em modo de avaliação (sem dropout), na mesma escala da validação.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, name)


def baseline_table(bundle, preds: dict, extra_runs: dict[str, list[dict]]) -> tuple[pd.DataFrame, dict]:
    """Métricas de teste das referências e dos modelos (média ± desvio entre sementes)."""
    rows, raw = [], {}
    for name, p in preds.items():
        m = task_metrics(bundle, "teste", p["teste"])
        raw[name] = m
        rows.append({"Modelo": name, "_mse": m["mse"], "MSE teste": f"{m['mse']:.4f}", "MAE teste": f"{m['mae']:.3f}",
                     "Ganho s/ ingênuo": f"{m['skill_naive']:.3f}", "R²": f"{m['r2']:.3f}", "Correlação": f"{m['corr']:.3f}",
                     **({"MAE vol. (p.p.)": f"{m['mae_vol_pp']:.2f}"} if bundle.task == "vol" else
                        {"Acerto de direção": f"{m['dir_acc']:.3f}" if np.isfinite(m["dir_acc"]) else "—",
                         "MAE preço (pts)": f"{m['price_mae']:.0f}"})})
    for name, rs in extra_runs.items():
        ms = pd.DataFrame([r["test"] for r in rs])
        raw[name] = ms.mean().to_dict()
        rows.append({"Modelo": f"**{name}**", "_mse": ms.mse.mean(), "MSE teste": pm(ms.mse.mean(), ms.mse.std(), ".4f"),
                     "MAE teste": pm(ms.mae.mean(), ms.mae.std()), "Ganho s/ ingênuo": pm(ms.skill_naive.mean(), ms.skill_naive.std()),
                     "R²": pm(ms.r2.mean(), ms.r2.std()), "Correlação": pm(ms["corr"].mean(), ms["corr"].std()),
                     **({"MAE vol. (p.p.)": pm(ms.mae_vol_pp.mean(), ms.mae_vol_pp.std(), ".2f")} if bundle.task == "vol" else
                        {"Acerto de direção": pm(ms.dir_acc.mean(), ms.dir_acc.std()),
                         "MAE preço (pts)": pm(ms.price_mae.mean(), ms.price_mae.std(), ".0f")})})
    return pd.DataFrame(rows).sort_values("_mse").drop(columns="_mse"), raw


def comparison_bars(bundle, preds: dict, runs: dict[str, list[dict]], name: str, title: str) -> None:
    """Barras horizontais de MSE e MAE no teste: referências (cinza) e modelos (cor da família)."""
    items = []
    for n, p in preds.items():
        m = task_metrics(bundle, "teste", p["teste"])
        items.append((n, m["mse"], 0.0, m["mae"], 0.0, NEUTRAL))
    for fam, rs in runs.items():
        ms = pd.DataFrame([r["test"] for r in rs])
        items.append((DISPLAY[fam], ms.mse.mean(), ms.mse.std(), ms.mae.mean(), ms.mae.std(), COLORS[fam]))
    items.sort(key=lambda it: -it[1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(items) + 1.2), sharey=True)
    y = np.arange(len(items))
    for ax, (k, lab) in zip(axes, ((1, "MSE (teste)"), (3, "MAE (teste)"))):
        vals = np.array([it[k] for it in items]); errs = np.array([it[k + 1] for it in items])
        ax.barh(y, vals, xerr=errs, height=0.62, color=[it[5] for it in items],
                error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + vals.max() * 0.01, yi, f"{v:.3f}" if k == 3 else f"{v:.4f}", va="center",
                    fontsize=8, color=INK2)
        ax.set_xlim(0, vals.max() * 1.18)
        ax.set_title(lab); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [it[0] for it in items])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.text(0.01, -0.02, "Cinza: referências não neurais (ajustadas só no treino). Modelos neurais: média de 5 "
             "sementes, erro = ±1 desvio-padrão. Menor é melhor.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, name)


def effective_memory(sal: np.ndarray, q: float = 0.9) -> int:
    """Menor nº de defasagens (a partir da mais recente) que acumula a fração q da sensibilidade."""
    c = np.cumsum(sal) / np.sum(sal)
    return int(np.searchsorted(c, q) + 1)


def saliency_figure(main_by_id: dict, win_by_id: dict) -> pd.DataFrame:
    panels = [("L = 60 (referência, 5 sementes)", {m: runs_of(main_by_id, m) for m in MODELS})]
    if win_by_id:
        panels.append(("L = 250 (3 sementes)", {m: runs_of(win_by_id, m, "L=250") for m in MODELS}))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.6))
    rows = []
    for ax, (title, rs_by_model) in zip(np.atleast_1d(axes), panels):
        for m, rs in rs_by_model.items():
            if not rs:
                continue
            s = np.array([np.array(r["saliency"]) / np.sum(r["saliency"]) for r in rs])
            mu, sd = s.mean(0), s.std(0)
            k = np.arange(len(mu))
            ax.plot(k, mu * 100, color=COLORS[m], lw=1.6, label=DISPLAY[m])
            ax.fill_between(k, (mu - sd) * 100, (mu + sd) * 100, color=COLORS[m], alpha=0.18, lw=0)
            mem = [effective_memory(si) for si in s]
            rows.append({"Janela": title.split(" (")[0], "Modelo": DISPLAY[m],
                         "Peso das 5 defasagens mais recentes (%)": pm(s[:, :5].sum(1).mean() * 100, s[:, :5].sum(1).std() * 100, ".1f"),
                         "Peso das defasagens ≥ 22 (%)": pm(s[:, 22:].sum(1).mean() * 100, s[:, 22:].sum(1).std() * 100, ".1f"),
                         "Memória efetiva (90%), pregões": pm(np.mean(mem), np.std(mem), ".0f")})
        ax.set(xlabel="Defasagem (pregões antes da previsão; 0 = hoje)", ylabel="% da sensibilidade total")
        ax.set_ylim(0, None); ax.set_xlim(0, None)
        ax.set_title(f"Sensibilidade por defasagem — {title}")
        ax.legend(loc="upper right")
    fig.text(0.01, -0.05, "Sensibilidade = média no teste de |∂ŷ/∂x| na defasagem k (somada sobre os 2 atributos), "
             "normalizada para somar 100% em cada execução. Faixa = ±1 desvio-padrão entre sementes.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "main_sensibilidade_defasagens")
    return pd.DataFrame(rows)


def main_analysis(df: pd.DataFrame, by_id: dict, win_by_id: dict) -> str:
    print("main")
    bundle = make_bundle("vol", 60)
    preds = baseline_predictions(bundle)
    runs = {m: runs_of(by_id, m) for m in MODELS}
    learning_curves(by_id, "main_curvas_aprendizado", "perda por época (volatilidade)", (0, 1.4))

    tab, raw = baseline_table(bundle, preds, {DISPLAY[m]: runs[m] for m in MODELS})
    tab.to_csv(TABLE_DIR / "main_referencias.csv", index=False)
    comparison_bars(bundle, preds, runs, "main_comparacao_referencias",
                    "Previsão da volatilidade de 5 pregões: modelos neurais vs. referências")

    # Previsões ao longo do teste (média das sementes no espaço log, depois exp -> % a.a.).
    dates = pd.to_datetime(bundle.dates["teste"])
    real = np.exp(bundle.y_raw["teste"])
    pmean = {m: np.exp(seed_mean_pred(runs[m])) for m in MODELS}
    naive = np.exp(bundle.naive_raw["teste"])
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.6), gridspec_kw=dict(height_ratios=[1.15, 1]))
    ax = axes[0]
    ax.plot(dates, real, color=NEUTRAL, lw=0.8, label="realizada")
    for m in MODELS:
        ax.plot(dates, pmean[m], color=COLORS[m], lw=1.3, label=DISPLAY[m])
    ax.set_yscale("log"); ax.set_yticks([2, 5, 10, 20, 50, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(ylabel="Vol. 5 pregões (% a.a., log)")
    ax.set_title("Teste (2023–2026): volatilidade realizada vs. prevista")
    ax.legend(loc="upper left", ncol=3)
    date_axis(ax, "%m/%Y")
    ax = axes[1]
    z = np.asarray(dates >= pd.Timestamp("2026-07-01"))
    ax.plot(dates[z], real[z], color=NEUTRAL, lw=1.2, marker="o", ms=2.5, label="realizada")
    ax.plot(dates[z], naive[z], color=INK, lw=1.0, ls=(0, (3, 2)), label="persistência")
    for m in MODELS:
        ax.plot(dates[z], pmean[m][z], color=COLORS[m], lw=1.6, label=DISPLAY[m])
    ax.set(ylabel="Vol. 5 pregões (% a.a.)")
    ax.set_title("Detalhe: jul.–nov. 2026 (inclui a queda de 26/10/2026)")
    ax.legend(loc="upper left", ncol=4)
    date_axis(ax, "%d/%m")
    fig.text(0.01, -0.03, "Cada ponto está na data da previsão (origem t); o alvo é a volatilidade dos 5 pregões "
             "seguintes. Previsões neurais: média das 5 sementes.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "main_previsoes_teste")

    # Erro por regime de volatilidade (tercis do alvo realizado no teste).
    y = bundle.y_raw["teste"]
    cuts = np.quantile(y, [1 / 3, 2 / 3])
    regime = np.digitize(y, cuts)
    reg_rows = []
    named = {**{n: p["teste"] for n, p in preds.items()}, **{DISPLAY[m]: seed_mean_pred(runs[m]) for m in MODELS}}
    for name, p in named.items():
        e = np.abs(p - y)
        reg_rows.append({"Modelo": name, **{lab: f"{e[regime == i].mean():.3f}" for i, lab in
                                            enumerate(["MAE vol. baixa", "MAE vol. média", "MAE vol. alta"])},
                         "Viés médio (prev. − real)": f"{(p - y).mean():+.3f}"})
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(TABLE_DIR / "main_erro_por_regime.csv", index=False)

    # Testes de Diebold-Mariano (previsões médias das sementes).
    dm_rows = []
    pairs = [("MLP", "LSTM"), ("MLP", HAR_AMP), ("LSTM", HAR_AMP), ("MLP", NAIVE_VOL), ("LSTM", NAIVE_VOL)]
    for a, b in pairs:
        stat, p = dm_test(named[a] - y, named[b] - y, h=5)
        dm_rows.append({"Comparação": f"{a} vs. {b}", "DM": f"{stat:+.2f}", "p-valor": f"{p:.3f}",
                        "Menor erro": a if stat < 0 else b})
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(TABLE_DIR / "main_diebold_mariano.csv", index=False)

    # Orçamento de épocas: checkpoint escolhido pela validação dentro das E primeiras épocas.
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    budget_rows = []
    for m in MODELS:
        curves = []
        for r in runs[m]:
            vl, tm = np.array(r["history"]["val_loss"]), np.array(r["history"]["test_loss_monitor"])
            curves.append([tm[np.argmin(vl[:E])] * bundle.y_std ** 2 for E in range(1, len(vl) + 1)])
        curves = np.array(curves); mu, sd = curves.mean(0), curves.std(0)
        E = np.arange(1, len(mu) + 1)
        ax.plot(E, mu, color=COLORS[m], label=DISPLAY[m])
        ax.fill_between(E, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        for e in (1, 3, 5, 10, 20, 40, 60):
            if e <= len(mu):
                budget_rows.append(dict(Modelo=DISPLAY[m], Épocas=e, MSE=pm(mu[e - 1], sd[e - 1], ".4f")))
    ref_lines(ax, {"HAR-RV + amplitude": raw[HAR_AMP]["mse"]})
    ax.set(xlabel="Orçamento máximo de épocas (E)", ylabel="MSE (teste)", xlim=(1, 60))
    ax.set_title("Desempenho vs. número de épocas")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.text(0.01, -0.06, "Para cada E, usa-se o checkpoint de menor perda de validação entre as épocas 1..E.",
             color=INK2, fontsize=8)
    save(fig, "main_orcamento_epocas")
    budget = pd.DataFrame(budget_rows).pivot(index="Épocas", columns="Modelo", values="MSE").reset_index()
    budget = budget[["Épocas", *[DISPLAY[m] for m in MODELS]]]
    budget.to_csv(TABLE_DIR / "main_orcamento_epocas.csv", index=False)

    sal = saliency_figure(by_id, win_by_id)
    sal.to_csv(TABLE_DIR / "main_sensibilidade.csv", index=False)

    s = summarize(df, "main")
    s.to_csv(TABLE_DIR / "main.csv", index=False)
    best = {m: df[df.model == m].test_mse.min() for m in MODELS}
    worst = {m: df[df.model == m].test_mse.max() for m in MODELS}
    return "\n".join([
        "## Comparação principal: volatilidade de 5 pregões (MLP x LSTM, configurações de referência)\n",
        md_table(s), "",
        f"Faixa de MSE entre sementes: MLP {best['MLP']:.4f}–{worst['MLP']:.4f}; LSTM {best['RNN']:.4f}–{worst['RNN']:.4f}.", "",
        "### Modelos vs. referências não neurais (teste)\n", md_table(tab), "",
        "### Teste de Diebold-Mariano (perda quadrática, HAC com 4 defasagens; previsões médias das sementes)\n",
        md_table(dm), "",
        "### Erro absoluto por regime de volatilidade (tercis do alvo realizado no teste) e viés\n", md_table(reg), "",
        "### Sensibilidade por defasagem\n", md_table(sal), "",
        "### Orçamento de épocas (MSE no teste do checkpoint escolhido pela validação)\n", md_table(budget), "",
    ])


def ret_analysis(df: pd.DataFrame, by_id: dict) -> str:
    print("ret")
    bundle = make_bundle("ret", 60)
    preds = baseline_predictions(bundle)
    runs = {m: runs_of(by_id, m) for m in MODELS}
    learning_curves(by_id, "ret_curvas_aprendizado", "perda por época (retorno do próximo pregão)", (0, 1.6))
    tab, raw = baseline_table(bundle, preds, {DISPLAY[m]: runs[m] for m in MODELS})
    tab.to_csv(TABLE_DIR / "ret_referencias.csv", index=False)
    comparison_bars(bundle, preds, runs, "ret_comparacao_referencias",
                    "Previsão do retorno do próximo pregão: modelos neurais vs. referências")

    dates = pd.to_datetime(bundle.dates["teste"])
    y = bundle.y_raw["teste"]
    pmean = {m: seed_mean_pred(runs[m]) for m in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    z = slice(len(dates) - 60, len(dates))
    next_dates = pd.to_datetime(load_dataset()["date"].to_numpy()[bundle.idx["teste"] + 1])  # data de t+1
    ax.plot(next_dates[z], bundle.close_next["teste"][z], color=NEUTRAL, lw=1.4, marker="o", ms=2.5, label="real")
    ax.plot(next_dates[z], bundle.close["teste"][z], color=INK, lw=1.0, ls=(0, (3, 2)), label="persistência (hoje)")
    for m in MODELS:
        ax.plot(next_dates[z], bundle.close["teste"][z] * np.exp(pmean[m][z] / 100), color=COLORS[m], lw=1.3,
                label=DISPLAY[m])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_int(v)))
    ax.set(ylabel="Pontos")
    ax.set_title("Fechamento previsto para o pregão seguinte (últimos 60 do teste)")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    date_axis(ax, "%d/%m")
    ax = axes[1]
    lim = np.quantile(np.abs(y), 0.995)
    for m in MODELS:
        ax.scatter(pmean[m], y, s=9, color=COLORS[m], alpha=0.45, edgecolors="none", label=DISPLAY[m])
    ax.axhline(0, color=AXIS, lw=0.8); ax.axvline(0, color=AXIS, lw=0.8)
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(lim * 0.95, lim * 0.85, "previsão perfeita", ha="right", fontsize=8, color=INK2)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Retorno previsto (%)", ylabel="Retorno realizado (%)")
    ax.set_aspect("equal")
    ax.set_title("Previsto vs. realizado (teste)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "ret_previsoes")

    named = {**{n: p["teste"] for n, p in preds.items()}, **{DISPLAY[m]: pmean[m] for m in MODELS}}
    dm_rows = []
    for a, b in (("MLP", "LSTM"), ("MLP", NAIVE_RET), ("LSTM", NAIVE_RET)):
        stat, p = dm_test(named[a] - y, named[b] - y, h=1)
        dm_rows.append({"Comparação": f"{a} vs. {b}", "DM": f"{stat:+.2f}", "p-valor": f"{p:.3f}",
                        "Menor erro": a if stat < 0 else b})
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(TABLE_DIR / "ret_diebold_mariano.csv", index=False)
    pred_sd = {DISPLAY[m]: float(np.std(pmean[m])) for m in MODELS}
    s = summarize(df, "ret")
    s.to_csv(TABLE_DIR / "ret.csv", index=False)
    return "\n".join([
        "## Tarefa complementar: retorno (preço) do próximo pregão\n", md_table(s), "",
        "### Modelos vs. referências (teste)\n", md_table(tab), "",
        f"Desvio-padrão das previsões médias (%): MLP {pred_sd['MLP']:.3f}, LSTM {pred_sd['LSTM']:.3f}; "
        f"desvio do retorno realizado: {np.std(y):.3f}.", "",
        "### Diebold-Mariano (perda quadrática)\n", md_table(dm), "",
    ])


# ---------------------------------------------------------------------------
# Varreduras
# ---------------------------------------------------------------------------

def ref_lines(ax, refs: dict[str, float], x_right: float | None = None) -> None:
    """Linhas horizontais das referências não neurais; identificadas pela legenda (sem texto sobre os dados)."""
    for (name, v), ls in zip(refs.items(), [(0, (4, 2)), (0, (1, 2))]):
        ax.axhline(v, color=NEUTRAL, lw=1.1, ls=ls, zorder=1, label=f"MSE {name}")


def _bars(ax, df: pd.DataFrame, order: list[str], col: str, group: str, label_values: bool = False) -> None:
    fams = [m for m in MODELS if (df.model == m).any()]
    x = np.arange(len(order)); w = 0.76 / len(fams)
    for j, m in enumerate(fams):
        st = df[df.model == m].groupby("variant")[col].agg(["mean", "std"]).reindex(order)
        bars = ax.bar(x + (j - (len(fams) - 1) / 2) * w, st["mean"], width=w * 0.94, color=COLORS[m],
                      label=model_label(m, group), yerr=st["std"].fillna(0),
                      error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        if label_values:
            top = np.nanmax((st["mean"] + st["std"].fillna(0)).to_numpy())
            for rect, v, s in zip(bars, st["mean"], st["std"].fillna(0)):
                if np.isfinite(v):
                    ax.text(rect.get_x() + rect.get_width() / 2, v + s + top * 0.015, f"{v:.3f}", ha="center",
                            va="bottom", fontsize=7, color=INK2, rotation=90 if len(order) * len(fams) > 8 else 0)
    ax.set_xticks(x, order)
    ax.grid(axis="x", visible=False)
    ax.set_title(METRIC_LABELS[col])


def sweep_figure(df: pd.DataFrame, group: str, xlabel: str, name: str, cols, refs: dict[str, float]) -> None:
    order = variant_order(group)
    fig, axes = plt.subplots(1, len(cols), figsize=(3.9 * len(cols), 3.6))
    for ax, col in zip(np.atleast_1d(axes), cols):
        _bars(ax, df, order, col, group, label_values=col == "test_mse")
        ax.set_xlabel(xlabel)
        if col == "test_mse":
            ref_lines(ax, refs, len(order) - 0.5)
            ax.set_ylim(0, max(max(refs.values()), (df.groupby(["model", "variant"]).test_mse.mean()).max()) * 1.2)
        if len(order) > 3:
            ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    fig.suptitle(GROUPS[group]["title"], x=0.01, y=0.99, ha="left", fontweight="bold", fontsize=11)
    save(fig, name)


def sweep_curves(by_id: dict, group: str, name: str, show_train: bool = True, ymax: float = 1.4) -> None:
    order = variant_order(group)
    fig, axes = plt.subplots(1, len(order), figsize=(2.9 * len(order), 3.0), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), order):
        for m in MODELS:
            rs = runs_of(by_id, m, v)
            if not rs:
                continue
            mu, _ = mean_std_curves(rs, "val_loss")
            ep = np.arange(1, len(mu) + 1)
            lab = model_label(m, group)
            ax.plot(ep, mu, color=COLORS[m], label=f"{lab} — validação")
            if show_train:
                mt, _ = mean_std_curves(rs, "train_loss")
                ax.plot(ep, mt, color=COLORS[m], lw=1.2, ls=(0, (4, 2)), label=f"{lab} — treino")
        ax.set_title(v); ax.set_xlabel("Época"); ax.set_ylim(0, ymax)
    np.atleast_1d(axes)[0].set_ylabel("MSE (alvo padronizado)")
    np.atleast_1d(axes)[-1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save(fig, name)


def _arch_tick(variant: str, n_params: float) -> str:
    v = variant.replace(" (linear)", "")
    name = ("linear\n(sem oculta)" if v == "[]" else v.strip("[]").replace(",", "-") if v.startswith("[")
            else v.replace(" x2 camadas", "\n2 camadas"))
    return f"{name}\n{n_params / 1e3:.1f}k" if n_params >= 1e3 else f"{name}\n{int(n_params)}"


def arch_analysis(df: pd.DataFrame, refs: dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for ax, m in zip(axes, MODELS):
        order = variant_order("arch", m)
        g = df[df.model == m].groupby("variant").agg(v=("test_mse", "mean"), sd=("test_mse", "std"),
                                                     p=("n_params", "first")).reindex(order)
        x = np.arange(len(order))
        ax.bar(x, g.v, width=0.66, color=COLORS[m], yerr=g.sd.fillna(0), error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        for xi, (v, s) in enumerate(zip(g.v, g.sd.fillna(0))):
            ax.text(xi, v + s + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ref_lines(ax, refs, len(order) - 0.5)
        ax.set_xticks(x, [_arch_tick(v, p) for v, p in zip(order, g.p)], fontsize=7.8)
        ax.set_ylim(0, max(refs.values()) * 1.15); ax.grid(axis="x", visible=False)
        ax.set_title(f"{DISPLAY[m]}: MSE (teste) por arquitetura")
        if m == "MLP":
            ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("camadas ocultas (neurônios)" if m == "MLP" else "unidades do estado oculto / camadas")
    fig.text(0.01, -0.04, "Abaixo de cada rótulo: nº de parâmetros treináveis. Barras = média de 3 sementes; "
             "erro = ±1 desvio-padrão.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, "arch_mse")

    fig, ax = plt.subplots(figsize=(6, 3.9))
    for m in MODELS:
        g = df[df.model == m].groupby("variant").agg(v=("test_mse", "mean"), sd=("test_mse", "std"),
                                                     p=("n_params", "first"))
        ax.errorbar(g.p, g.v, yerr=g.sd, fmt="o", ms=7, color=COLORS[m], ecolor=COLORS[m], elinewidth=1,
                    capsize=0, label=DISPLAY[m], mec="white", mew=1.2)
    ax.set_xscale("log")
    ax.set(xlabel="Parâmetros treináveis (escala log)", ylabel="MSE (teste)")
    ax.set_title("Desempenho vs. tamanho do modelo")
    ax.legend(loc="upper right")
    save(fig, "arch_parametros_vs_mse")


def window_analysis(df: pd.DataFrame, refs: dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, col, lab in zip(axes, ("test_mse", "n_params", "sec_per_epoch"),
                            ("MSE (teste)", "Parâmetros treináveis", "Tempo por época (s)")):
        for m in MODELS:
            g = df[df.model == m].groupby("window")[col].agg(["mean", "std"]).sort_index()
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), color=COLORS[m], marker="o", ms=6, capsize=2,
                        label=DISPLAY[m], mec="white", mew=1.2)
            ax.annotate(f"{g['mean'].iloc[-1]:.4f}" if col == "test_mse" else
                        (fmt_int(g['mean'].iloc[-1]) if col == "n_params" else f"{g['mean'].iloc[-1]:.2f}"),
                        (g.index[-1], g["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(sorted(df.window.unique()), [str(w) for w in sorted(df.window.unique())])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set(xlabel="Comprimento da janela L (pregões, escala log)")
        ax.set_title(lab)
        if col == "test_mse":
            ref_lines(ax, {k: v for k, v in refs.items() if k.startswith("HAR")})
            ax.legend(loc="upper right", fontsize=8)
        if col == "n_params":
            ax.set_yscale("log")
    fig.tight_layout()
    save(fig, "window_linhas")


SWEEPS = {
    "cell": ("Célula", ("test_mse", "best_epoch", "sec_per_epoch", "time_to_best")),
    "optim": ("Otimizador", ("test_mse", "best_epoch", "time_to_best")),
    "batch": ("Tamanho do lote", ("test_mse", "best_epoch", "time_to_best")),
    "perm": ("Ordem dos passos na janela", ("test_mse", "test_mae", "best_epoch")),
    "feat": ("Atributos de entrada", ("test_mse", "test_mae", "best_epoch")),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--no-eda", action="store_true")
    ap.add_argument("--epochs", type=int, help="casa execuções feitas com --epochs (só para depuração)")
    args = ap.parse_args()
    global EPOCHS_OVERRIDE
    EPOCHS_OVERRIDE = args.epochs
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs_dir)
    print(f"{len(runs)} execuções carregadas de {args.runs_dir}")
    parts = ["# Resumo dos resultados — Cenário B (Ibovespa)\n",
             "Gerado automaticamente por `analyze.py`. Valores: média ± desvio-padrão entre sementes "
             "(main e ret: 5 sementes; demais grupos: 3). Seleção do checkpoint pela menor perda de validação. "
             "Tarefa principal: log da volatilidade realizada anualizada dos 5 pregões seguintes "
             "(MSE e MAE nessa escala). 'Ganho s/ ingênuo' = 1 − MSE/MSE da previsão ingênua "
             "(persistência da vol. na tarefa vol; retorno zero na tarefa ret).\n"]
    if not args.no_eda:
        parts.append(eda())

    vol_b = make_bundle("vol", 60)
    vol_refs = {k: task_metrics(vol_b, "teste", p["teste"])["mse"] for k, p in baseline_predictions(vol_b).items()
                if k in (HAR_AMP, NAIVE_VOL)}
    vol_refs = {"HAR-RV + amplitude": vol_refs[HAR_AMP], "persistência": vol_refs[NAIVE_VOL]}

    frames = []
    win_by_id = group_frame("window", runs)[1]
    for group, g in GROUPS.items():
        df, by_id = group_frame(group, runs)
        expected = len(expand(group))
        if df.empty:
            print(f"{group}: sem execuções, pulando")
            continue
        if len(df) < expected:
            print(f"{group}: {len(df)}/{expected} execuções (parcial)")
        frames.append(df)
        if group == "main":
            parts.append(main_analysis(df, by_id, win_by_id))
            continue
        if group == "ret":
            parts.append(ret_analysis(df, by_id))
            continue
        print(group)
        s = summarize(df, group)
        s.to_csv(TABLE_DIR / f"{group}.csv", index=False)
        title = g["title"] + ("" if len(df) == expected else f" (parcial: {len(df)}/{expected})")
        parts += [f"## {title}\n", md_table(s), ""]
        if group == "arch":
            arch_analysis(df, vol_refs)
        elif group == "window":
            window_analysis(df, vol_refs)
            sweep_curves(by_id, group, "window_curvas_validacao")
        else:
            xlabel, cols = SWEEPS[group]
            sweep_figure(df, group, xlabel, f"{group}_barras", cols, vol_refs)
            sweep_curves(by_id, group, f"{group}_curvas_validacao")

    if frames:
        pd.concat(frames).to_csv(TABLE_DIR / "todas_execucoes.csv", index=False)
    (RESULTS_DIR / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("resumo: results/summary.md")


if __name__ == "__main__":
    main()
