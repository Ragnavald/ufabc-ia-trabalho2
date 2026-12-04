"""Gera as figuras (results/figures) e tabelas (results/tables, results/summary.md)
a partir das execuções salvas em results/runs/ por run_experiments.py.

Uso:
    python analyze.py            # tudo (EDA + todos os grupos disponíveis)
    python analyze.py --no-eda   # pula as figuras de análise exploratória
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

from src.config import (CLASS_NAMES_PT, CLASSES, FIG_DIR, PERMUTATION_SEED, RESULTS_DIR, RUNS_DIR,  # noqa: E402
                        TABLE_DIR, TEST_DIR, TRAIN_DIR)
from src.data import apply_permutation, augment_batch, make_bundle, pixel_permutation, to_rgb  # noqa: E402
from src.experiments import GROUPS, expand  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Estilo: cor = modelo em todas as figuras (MLP azul, CNN laranja; paleta validada p/ daltonismo).
# ---------------------------------------------------------------------------
MODELS = ("MLP", "CNN")
COLORS = {"MLP": "#257de0", "CNN": "#f47230"}
RAMPS = {
    "MLP": LinearSegmentedColormap.from_list("mlp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]),
    "CNN": LinearSegmentedColormap.from_list("cnn", ["#ffffff", "#fde3d3", "#f9b48d", "#f47230", "#c8531a", "#7f330c"]),
}
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
LABELS_PT = [CLASS_NAMES_PT[c] for c in CLASSES]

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
    "test_acc": "Acurácia (teste)", "test_f1": "F1 macro (teste)", "best_epoch": "Época da melhor validação",
    "time_to_best": "Tempo até a melhor época (s)", "sec_per_epoch": "Tempo por época (s)",
}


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


# ---------------------------------------------------------------------------
# Carregamento das execuções
# ---------------------------------------------------------------------------

def load_runs(runs_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in runs_dir.glob("*.json")}


def group_frame(group: str, runs: dict[str, dict]) -> tuple[pd.DataFrame, dict]:
    """DataFrame (uma linha por execução) + dict (modelo, variante, seed) -> run."""
    rows, by_id = [], {}
    for model, variant, cfg in expand(group):
        r = runs.get(cfg.key())
        if r is None:
            continue
        by_id[(model, variant, cfg.seed)] = r
        rows.append(dict(
            group=group, model=model, variant=variant, seed=cfg.seed, key=cfg.key(),
            n_params=r["n_params"], n_train=r["n_train"], best_epoch=r["best_epoch"],
            time_to_best=r["time_to_best"], time_total=r["time_total"], sec_per_epoch=r["sec_per_epoch"],
            val_loss=r["val"]["loss"], val_acc=r["val"]["acc"], val_f1=r["val"]["f1_macro"],
            test_loss=r["test"]["loss"], test_acc=r["test"]["acc"], test_f1=r["test"]["f1_macro"],
            test_f1_w=r["test"]["f1_weighted"],
            **{f"shift_{k}": v for k, v in r["shift_acc"].items()},
        ))
    return pd.DataFrame(rows), by_id


def variant_order(group: str, model: str | None = None) -> list[str]:
    seen = []
    for m, v, _ in GROUPS[group]["variants"]:
        if (model is None or m == model) and v not in seen:
            seen.append(v)
    return seen


def summarize(df: pd.DataFrame, group: str) -> pd.DataFrame:
    order = {v: i for i, v in enumerate(variant_order(group))}
    out = []
    for (model, variant), g in df.groupby(["model", "variant"], sort=False):
        out.append({
            "Modelo": model, "Variante": variant, "n": len(g),
            "Parâmetros": f"{int(g.n_params.iloc[0]):,}".replace(",", "."),
            "Acurácia teste": pm(g.test_acc.mean(), g.test_acc.std()),
            "F1 macro teste": pm(g.test_f1.mean(), g.test_f1.std()),
            "F1 macro val.": pm(g.val_f1.mean(), g.val_f1.std()),
            "Melhor época": pm(g.best_epoch.mean(), g.best_epoch.std(), ".1f"),
            "Tempo até melhor (s)": pm(g.time_to_best.mean(), g.time_to_best.std(), ".1f"),
            "s/época": f"{g.sec_per_epoch.mean():.2f}",
            "_m": MODELS.index(model), "_v": order.get(variant, 99),
        })
    return pd.DataFrame(out).sort_values(["_m", "_v"]).drop(columns=["_m", "_v"])


# ---------------------------------------------------------------------------
# Análise exploratória
# ---------------------------------------------------------------------------

def eda() -> str:
    print("EDA")
    files = sorted(TRAIN_DIR.glob("*.jpg")) + sorted(TEST_DIR.glob("*.jpg"))
    info = []
    for p in files:
        with Image.open(p) as im:
            info.append(dict(file=p.name, split="treino" if p.parent == TRAIN_DIR else "teste",
                             cls=p.stem.rsplit("_", 1)[0], w=im.size[0], h=im.size[1], mode=im.mode))
    info = pd.DataFrame(info)

    # Tabela de distribuição de classes por partição (treino/validação vêm do split estratificado).
    b = make_bundle(64)
    counts = pd.DataFrame({
        "Classe": LABELS_PT,
        "Treino": np.bincount(b.y_train.numpy(), minlength=4),
        "Validação": np.bincount(b.y_val.numpy(), minlength=4),
        "Teste": np.bincount(b.y_test.numpy(), minlength=4),
    })
    counts.loc[len(counts)] = ["**Total**", counts.Treino.sum(), counts["Validação"].sum(), counts.Teste.sum()]

    # Dimensões originais: uma série só, cor neutra (não confundir com as cores dos modelos).
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(info.w, info.h, s=14, color=NEUTRAL, alpha=0.7, edgecolors="white", linewidths=0.5)
    lim = max(info.w.max(), info.h.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=AXIS, lw=1)
    ax.text(lim * 0.97, lim * 0.93, "imagem quadrada", color=INK2, ha="right", fontsize=8.5)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Largura (px)", ylabel="Altura (px)")
    ax.set_title(f"Dimensões originais das {len(info)} imagens")
    save(fig, "eda_dimensoes")

    # Amostras por classe (proporção original preservada).
    rng = np.random.default_rng(3)
    ncol = 6
    fig, axes = plt.subplots(4, ncol, figsize=(ncol * 1.5, 4 * 1.55))
    for i, c in enumerate(CLASSES):
        pool = sorted(TRAIN_DIR.glob(f"{c}_*.jpg"))
        for j, p in enumerate(rng.choice(pool, ncol, replace=False)):
            ax = axes[i, j]
            im = to_rgb(Image.open(p))
            im.thumbnail((220, 220))
            canvas = Image.new("RGB", (220, 220), "white")
            canvas.paste(im, ((220 - im.size[0]) // 2, (220 - im.size[1]) // 2))
            ax.imshow(canvas)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[i, 0].set_ylabel(CLASS_NAMES_PT[c], rotation=0, ha="right", va="center", color=INK, fontsize=10)
    fig.suptitle("Exemplos do conjunto de treino por classe", x=0.02, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "eda_amostras")

    # Pipeline de pré-processamento ilustrado.
    examples = ["banana_17.jpg", "mixed_6.jpg"]
    ex_rgba = info[(info.split == "treino") & (info["mode"] == "RGBA")].file.tolist()
    if ex_rgba:
        examples = [ex_rgba[0]] + examples
    gen = torch.Generator().manual_seed(0)
    perm = pixel_permutation(64, PERMUTATION_SEED)
    titles = ["original", "RGB 64×64", "aumento 1", "aumento 2", "aumento 3", "pixels permutados"]
    fig, axes = plt.subplots(len(examples), len(titles), figsize=(len(titles) * 1.55, len(examples) * 1.7))
    for i, name in enumerate(examples):
        orig = Image.open(TRAIN_DIR / name)
        rgb64 = np.array(to_rgb(orig).resize((64, 64), Image.Resampling.BILINEAR))
        x = torch.from_numpy(rgb64).permute(2, 0, 1).float().div(255)[None]
        panels = [orig.convert("RGBA"), rgb64]
        panels += [augment_batch(x, gen)[0].permute(1, 2, 0).numpy() for _ in range(3)]
        panels.append(apply_permutation(x, perm)[0].permute(1, 2, 0).numpy())
        for j, img in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=8.5, fontweight="normal", loc="center", color=INK2)
        axes[i, 0].set_ylabel(f"{name}\n({orig.mode}, {orig.size[0]}×{orig.size[1]})", fontsize=7.5)
    fig.tight_layout()
    save(fig, "eda_preprocessamento")

    modes = info.groupby(["split", "mode"]).size().unstack(fill_value=0)
    aspect = info.w / info.h
    lines = [
        "## Base de dados\n",
        md_table(counts),
        "",
        f"- Dimensões originais: largura {info.w.min()}–{info.w.max()} px (mediana {int(info.w.median())}), "
        f"altura {info.h.min()}–{info.h.max()} px (mediana {int(info.h.median())}).",
        f"- Razão de aspecto (L/A): {aspect.min():.2f}–{aspect.max():.2f}; "
        f"{(np.abs(aspect - 1) > 0.05).mean() * 100:.0f}% das imagens não são (aproximadamente) quadradas.",
        "- Modos de cor: " + "; ".join(f"{s}: " + ", ".join(f"{m}={n}" for m, n in row.items() if n)
                                      for s, row in modes.iterrows()) + ".",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Comparação principal
# ---------------------------------------------------------------------------

def mean_std_curves(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([r["history"][key] for r in runs])
    return a.mean(0), a.std(0)


def main_analysis(df: pd.DataFrame, by_id: dict) -> str:
    print("main")
    runs = {m: [r for (mm, _, _), r in by_id.items() if mm == m] for m in MODELS}

    # Curvas de aprendizado (média ± desvio entre sementes). Treino medido sem aumento/dropout.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (metric, label) in zip(axes, [("loss", "Perda (entropia cruzada ponderada)"), ("acc", "Acurácia")]):
        for m in MODELS:
            ep = np.arange(1, len(runs[m][0]["history"]["val_loss"]) + 1)
            mu_t, _ = mean_std_curves(runs[m], f"train_{metric}")
            mu_v, sd_v = mean_std_curves(runs[m], f"val_{metric}")
            ax.plot(ep, mu_t, color=COLORS[m], lw=1.4, ls=(0, (4, 2)), alpha=0.9, label=f"{m} — treino")
            ax.plot(ep, mu_v, color=COLORS[m], lw=2, label=f"{m} — validação")
            ax.fill_between(ep, mu_v - sd_v, mu_v + sd_v, color=COLORS[m], alpha=0.15, lw=0)
            best = np.mean([r["best_epoch"] for r in runs[m]])
            ax.axvline(best, color=COLORS[m], lw=0.8, alpha=0.6)
        ax.set_xlabel("Época"); ax.set_title(label)
        ax.set_xlim(1, ep[-1])
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0.4, 1.01)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.01, -0.04, f"Média de {len(runs['MLP'])} sementes; faixa = ±1 desvio-padrão (validação); "
             "linha vertical = época média de menor perda de validação. Perda/acurácia de treino medidas "
             "em modo de avaliação (sem aumento de dados nem dropout).", color=INK2, fontsize=8)
    save(fig, "main_curvas_aprendizado")

    # Matrizes de confusão somadas sobre as sementes (cor = proporção por linha).
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    per_class = []
    for ax, m in zip(axes, MODELS):
        cm = sum(confusion_matrix(r["test"]["y_true"], r["test"]["y_pred"], labels=range(4)) for r in runs[m])
        frac = cm / cm.sum(1, keepdims=True)
        ax.imshow(frac, cmap=RAMPS[m], vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{frac[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if frac[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), LABELS_PT); ax.set_yticks(range(4), LABELS_PT)
        ax.set_xlabel("Classe predita"); ax.set_ylabel("Classe verdadeira"); ax.grid(False)
        ax.set_title(f"{m} — teste ({len(runs[m])} sementes × {cm.sum() // len(runs[m])} imagens)")
        for s in ax.spines.values():
            s.set_visible(False)
        for r in runs[m]:
            p, rc, f1, _ = precision_recall_fscore_support(r["test"]["y_true"], r["test"]["y_pred"],
                                                           labels=range(4), zero_division=0)
            for k, c in enumerate(LABELS_PT):
                per_class.append(dict(model=m, cls=c, precision=p[k], recall=rc[k], f1=f1[k]))
    fig.tight_layout()
    save(fig, "main_matrizes_confusao")

    pc = pd.DataFrame(per_class).groupby(["cls", "model"], sort=False).agg(["mean", "std"])
    pc_rows = []
    for c in LABELS_PT:
        row = {"Classe": c}
        for m in MODELS:
            for met, lab in (("precision", "Precisão"), ("recall", "Revocação"), ("f1", "F1")):
                row[f"{lab} {m}"] = pm(pc.loc[(c, m), (met, "mean")], pc.loc[(c, m), (met, "std")], ".2f")
        pc_rows.append(row)
    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(TABLE_DIR / "main_por_classe.csv", index=False)

    # Robustez a translação.
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    fr = sorted(float(k.split("_")[1]) for k in df.columns if k.startswith("shift_"))
    for m in MODELS:
        g = df[df.model == m]
        mu = np.array([g[f"shift_{f:.2f}"].mean() for f in fr]); sd = np.array([g[f"shift_{f:.2f}"].std() for f in fr])
        x = np.array(fr) * 100
        ax.plot(x, mu, color=COLORS[m], marker="o", ms=5, label=m)
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        ax.annotate(f"{mu[-1]:.2f}", (x[-1], mu[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8.5)
    ax.axvspan(0, 10, color=GRID, alpha=0.5, lw=0)
    ax.text(0.5, 0.835, "translações vistas no\naumento de dados (≤10%)", color=INK2, fontsize=8)
    ax.set(xlabel="Translação da imagem de teste (% do lado)", ylabel="Acurácia (teste)", ylim=(0.4, 1.0))
    ax.set_title("Robustez a translações")
    ax.legend(loc="lower left")
    save(fig, "main_robustez_translacao")

    # Orçamento de épocas: checkpoint escolhido pela validação dentro das E primeiras épocas.
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    budget_rows = []
    for m in MODELS:
        curves = []
        for r in runs[m]:
            vl, tf = np.array(r["history"]["val_loss"]), np.array(r["history"]["test_f1_monitor"])
            curves.append([tf[np.argmin(vl[:E])] for E in range(1, len(vl) + 1)])
        curves = np.array(curves); mu, sd = curves.mean(0), curves.std(0)
        E = np.arange(1, len(mu) + 1)
        ax.plot(E, mu, color=COLORS[m], label=m)
        ax.fill_between(E, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        for e in (5, 10, 20, 40, 60):
            if e <= len(mu):
                budget_rows.append(dict(Modelo=m, Épocas=e, **{"F1 macro teste": pm(mu[e - 1], sd[e - 1])}))
    ax.set(xlabel="Orçamento máximo de épocas (E)", ylabel="F1 macro (teste)", ylim=(0, 1))
    ax.set_title("Desempenho vs. número de épocas")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.06, "Para cada E, usa-se o checkpoint de menor perda de validação entre as épocas 1..E.",
             color=INK2, fontsize=8)
    save(fig, "main_orcamento_epocas")
    budget = pd.DataFrame(budget_rows).pivot(index="Épocas", columns="Modelo", values="F1 macro teste").reset_index()
    budget = budget[["Épocas", *MODELS]]

    s = summarize(df, "main")
    s.to_csv(TABLE_DIR / "main.csv", index=False)
    budget.to_csv(TABLE_DIR / "main_orcamento_epocas.csv", index=False)
    worst_cnn, best_mlp = df[df.model == "CNN"].test_f1.min(), df[df.model == "MLP"].test_f1.max()
    return "\n".join([
        "## Comparação principal (MLP x CNN, configurações de referência)\n",
        md_table(s), "",
        f"Pior semente da CNN (F1 macro = {worst_cnn:.3f}) vs. melhor semente da MLP (F1 macro = {best_mlp:.3f}).",
        "", "### Métricas por classe (teste, média ± desvio entre sementes)\n", md_table(pc_df), "",
        "### Robustez a translações (acurácia no teste)\n",
        md_table(pd.DataFrame([{"Modelo": m, **{f"{float(f) * 100:.0f}%": pm(df[df.model == m][f'shift_{f:.2f}'].mean(),
                                                                             df[df.model == m][f'shift_{f:.2f}'].std())
                                                  for f in fr}} for m in MODELS])), "",
        "### Orçamento de épocas (F1 macro no teste do checkpoint escolhido pela validação)\n",
        md_table(budget), "",
    ])


# ---------------------------------------------------------------------------
# Varreduras
# ---------------------------------------------------------------------------

def _bars(ax, df: pd.DataFrame, order: list[str], col: str, label_values: bool = False) -> None:
    x = np.arange(len(order)); w = 0.38
    for j, m in enumerate(MODELS):
        st = df[df.model == m].groupby("variant")[col].agg(["mean", "std"]).reindex(order)
        bars = ax.bar(x + (j - 0.5) * w, st["mean"], width=w * 0.94, color=COLORS[m], label=m,
                      yerr=st["std"].fillna(0), error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        if label_values:
            for rect, v, s in zip(bars, st["mean"], st["std"].fillna(0)):
                if np.isfinite(v):
                    ax.text(rect.get_x() + rect.get_width() / 2, v + s + 0.015, f"{v:.2f}", ha="center",
                            va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, order)
    ax.grid(axis="x", visible=False)
    ax.set_title(METRIC_LABELS[col])


def sweep_figure(df: pd.DataFrame, group: str, xlabel: str, name: str,
                 cols=("test_f1", "best_epoch", "time_to_best")) -> None:
    order = variant_order(group)
    fig, axes = plt.subplots(1, len(cols), figsize=(3.9 * len(cols), 3.5))
    for ax, col in zip(np.atleast_1d(axes), cols):
        _bars(ax, df, order, col, label_values=col.startswith("test_"))
        ax.set_xlabel(xlabel)
        if col.startswith("test_"):
            ax.set_ylim(0, 1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    save(fig, name)


def sweep_curves(by_id: dict, group: str, name: str, show_train: bool = False, ymax: float = 2.0) -> None:
    order = variant_order(group)
    fig, axes = plt.subplots(1, len(order), figsize=(2.9 * len(order), 3.0), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), order):
        for m in MODELS:
            rs = [r for (mm, vv, _), r in by_id.items() if mm == m and vv == v]
            if not rs:
                continue
            mu, _ = mean_std_curves(rs, "val_loss")
            ep = np.arange(1, len(mu) + 1)
            ax.plot(ep, mu, color=COLORS[m], label=f"{m} — validação")
            if show_train:
                mt, _ = mean_std_curves(rs, "train_loss")
                ax.plot(ep, mt, color=COLORS[m], lw=1.3, ls=(0, (4, 2)), label=f"{m} — treino")
        ax.set_title(v); ax.set_xlabel("Época"); ax.set_ylim(0, ymax)
    np.atleast_1d(axes)[0].set_ylabel("Perda")
    np.atleast_1d(axes)[-1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, name)


def _arch_tick(variant: str, n_params: float) -> str:
    """'[512,256]' -> '512-256' + nº de parâmetros na linha de baixo."""
    two = " x2 conv" in variant
    v = variant.replace(" x2 conv", "")
    name = "linear\n(sem oculta)" if v == "[]" else v.strip("[]").replace(",", "-") + ("\n2 conv/bloco" if two else "")
    if not np.isfinite(n_params):
        return name
    return f"{name}\n{n_params / 1e6:.2f}M" if n_params >= 1e6 else f"{name}\n{n_params / 1e3:.0f}k"


def arch_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw=dict(width_ratios=[6, 7]))
    for ax, m in zip(axes, MODELS):
        order = variant_order("arch", m)
        g = df[df.model == m].groupby("variant").agg(f1=("test_f1", "mean"), sd=("test_f1", "std"),
                                                     p=("n_params", "first")).reindex(order)
        x = np.arange(len(order))
        ax.bar(x, g.f1, width=0.7, color=COLORS[m], yerr=g.sd.fillna(0),
               error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        for xi, (v, s) in enumerate(zip(g.f1, g.sd.fillna(0))):
            ax.text(xi, v + s + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [_arch_tick(v, p) for v, p in zip(order, g.p)], fontsize=7.6)
        ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False)
        ax.set_title(f"{m} — F1 macro (teste) por arquitetura")
        ax.set_xlabel("camadas ocultas (neurônios)" if m == "MLP" else "filtros por bloco convolucional")
    fig.text(0.01, -0.04, "Abaixo de cada rótulo: nº de parâmetros treináveis. Barras = média de 3 sementes; "
             "erro = ±1 desvio-padrão.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, "arch_f1")

    fig, ax = plt.subplots(figsize=(6, 3.9))
    for m in MODELS:
        g = df[df.model == m].groupby("variant").agg(f1=("test_f1", "mean"), sd=("test_f1", "std"),
                                                     p=("n_params", "first"))
        ax.errorbar(g.p, g.f1, yerr=g.sd, fmt="o", ms=7, color=COLORS[m], ecolor=COLORS[m], elinewidth=1,
                    capsize=0, label=m)
        ref = "[512,256]" if m == "MLP" else "[32,64,128]"
        if ref in g.index:
            ax.annotate(f"referência {ref}", (g.loc[ref, "p"], g.loc[ref, "f1"]),
                        xytext=(0, -42) if m == "MLP" else (0, 30),
                        textcoords="offset points", fontsize=8, color=INK2, ha="center",
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=5))
    ax.set_xscale("log")
    ax.set(xlabel="Parâmetros treináveis (escala log)", ylabel="F1 macro (teste)", ylim=(0, 1.05))
    ax.set_title("Desempenho vs. tamanho do modelo")
    ax.legend(loc="lower right")
    save(fig, "arch_parametros_vs_f1")


def datafrac_analysis(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m in MODELS:
        g = df[df.model == m].groupby("n_train").agg(f1=("test_f1", "mean"), sd=("test_f1", "std")).sort_index()
        ax.errorbar(g.index, g.f1, yerr=g.sd, color=COLORS[m], marker="o", ms=6, capsize=2, label=m,
                    mec="white", mew=1.2)
        ax.annotate(f"{g.f1.iloc[-1]:.2f}", (g.index[-1], g.f1.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set(xlabel="Imagens de treino", ylabel="F1 macro (teste)", ylim=(0, 1.0))
    ax.set_xticks(sorted(df.n_train.unique()))
    ax.set_title("Eficiência amostral")
    ax.legend(loc="lower right")
    save(fig, "datafrac_eficiencia_amostral")


SWEEPS = {
    "optim": ("Otimizador", ("test_f1", "best_epoch", "time_to_best"), False),
    "batch": ("Tamanho do lote", ("test_f1", "best_epoch", "time_to_best"), False),
    "res": ("Resolução (px)", ("test_f1", "sec_per_epoch", "time_to_best"), False),
    "aug": ("Aumento de dados", ("test_f1", "best_epoch", "time_to_best"), True),
    "perm": ("Entrada", ("test_acc", "test_f1"), False),
    "datafrac": ("Fração do treino", ("test_f1", "best_epoch"), False),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--no-eda", action="store_true")
    args = ap.parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs_dir)
    print(f"{len(runs)} execuções carregadas de {args.runs_dir}")
    parts = ["# Resumo dos resultados\n",
             "Gerado automaticamente por `analyze.py`. Valores: média ± desvio-padrão entre sementes "
             "(main: 5 sementes; demais grupos: 3). Seleção do checkpoint pela menor perda de validação.\n"]
    if not args.no_eda:
        parts.append(eda())

    frames = []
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
            parts.append(main_analysis(df, by_id))
            continue
        print(group)
        s = summarize(df, group)
        s.to_csv(TABLE_DIR / f"{group}.csv", index=False)
        title = g["title"] + ("" if len(df) == expected else f" (parcial: {len(df)}/{expected})")
        parts += [f"## {title}\n", md_table(s), ""]
        if group == "arch":
            arch_analysis(df)
        else:
            xlabel, cols, curves = SWEEPS[group]
            sweep_figure(df, group, xlabel, f"{group}_barras", cols)
            if group == "datafrac":
                datafrac_analysis(df)
            else:
                sweep_curves(by_id, group, f"{group}_curvas_validacao", show_train=curves)

    if frames:
        pd.concat(frames).to_csv(TABLE_DIR / "todas_execucoes.csv", index=False)
    (RESULTS_DIR / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("resumo: results/summary.md")


if __name__ == "__main__":
    main()
