"""Gera as figuras (PDF vetorial) e as tabelas (LaTeX) do relatório final.

As figuras são desenhadas no tamanho exato em que aparecem no PDF (largura do texto = 16 cm),
com fontes de 7,5–8,5 pt, e salvas em PDF vetorial, sem reescala no LaTeX. As fotos são
exportadas como ladrilhos JPEG/PNG em ~300 dpi e montadas no próprio LaTeX, com rótulos
tipografados no documento.

Uso (na raiz do projeto, depois de run_experiments.py):
    python relatorio/gerar_figuras.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

import analyze as A  # noqa: E402  (reaproveita o carregamento das execuções)
from src.config import CLASS_NAMES_PT, CLASSES, PERMUTATION_SEED, RUNS_DIR, TEST_DIR, TRAIN_DIR  # noqa: E402
from src.data import apply_permutation, augment_batch, make_bundle, pixel_permutation, to_rgb  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figuras"
TILES = FIG / "tiles"
TAB = OUT / "tabelas"

# ---------------------------------------------------------------------------
# Estilo: tamanho final, fontes pequenas e legíveis, cor = modelo em todas as figuras.
# ---------------------------------------------------------------------------
W = 16.0 / 2.54  # largura do texto (16 cm) em polegadas
MODELS = ("MLP", "CNN")
COLORS = {"MLP": "#257de0", "CNN": "#f47230"}   # slots 1-2 da paleta validada (CVD ΔE 26,6)
MARKERS = {"MLP": "o", "CNN": "s"}             # codificação secundária (impressão P&B)
RAMPS = {
    "MLP": LinearSegmentedColormap.from_list("mlp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]),
    "CNN": LinearSegmentedColormap.from_list("cnn", ["#ffffff", "#fde3d3", "#f9b48d", "#f47230", "#c8531a", "#7f330c"]),
}
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#555555", "#e7e7e7", "#b8b8b8", "#9a9a9a"
LABELS_PT = [CLASS_NAMES_PT[c] for c in CLASSES]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 4, "axes.titlecolor": INK, "text.color": INK, "axes.labelcolor": INK2,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.45, "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
    "legend.handlelength": 2.2, "legend.columnspacing": 1.4, "lines.linewidth": 1.4,
    "lines.markersize": 4, "errorbar.capsize": 1.5, "figure.facecolor": "white",
    "pdf.fonttype": 42, "axes.unicode_minus": True,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
})


def br(v: float, nd: int = 2) -> str:
    """Número com vírgula decimal (pt-BR)."""
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


def thousands(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


class CommaFormatter(mticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_axes(*axes, which="y"):
    for ax in axes:
        if "y" in which:
            ax.yaxis.set_major_formatter(CommaFormatter())
        if "x" in which:
            ax.xaxis.set_major_formatter(CommaFormatter())


def new_fig(h: float, nrows: int = 1, ncols: int = 1, **kw):
    return plt.subplots(nrows, ncols, figsize=(W, h), layout="constrained", **kw)


PAD = 0.02  # margem (pol.) ao redor do recorte


def save(fig, name: str) -> None:
    """Salva com recorte justo e largura final = W (16 cm).

    Rótulos diretos fora dos eixos fazem o recorte justo exceder a largura da figura; por isso a
    largura da figura é corrigida iterativamente até o recorte medir exatamente W. Assim o PDF entra
    no LaTeX em tamanho natural e as fontes ficam com o corpo definido aqui (7,5–8,5 pt).
    """
    FIG.mkdir(parents=True, exist_ok=True)
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        wt = bb.width + 2 * PAD
        if abs(wt - W) < 0.003:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + (W - wt), h)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=PAD)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=PAD)  # prévia
    plt.close(fig)
    print(f"  figura: relatorio/figuras/{name}.pdf")


def no_frame(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------------------
# Dados das execuções
# ---------------------------------------------------------------------------
RUNS = A.load_runs(RUNS_DIR)
FRAMES = {g: A.group_frame(g, RUNS) for g in A.GROUPS}


def runs_of(group: str, model: str, variant: str | None = None) -> list[dict]:
    _, by_id = FRAMES[group]
    return [r for (m, v, _), r in by_id.items() if m == model and (variant is None or v == variant)]


def stat(group: str, model: str, variant: str, col: str) -> tuple[float, float]:
    df = FRAMES[group][0]
    g = df[(df.model == model) & (df.variant == variant)][col]
    return float(g.mean()), float(g.std())


# ---------------------------------------------------------------------------
# 1. Base de dados: dimensões originais e distribuição das classes
# ---------------------------------------------------------------------------

def image_info() -> pd.DataFrame:
    rows = []
    for folder, split in ((TRAIN_DIR, "treino"), (TEST_DIR, "teste")):
        for p in sorted(folder.glob("*.jpg")):
            with Image.open(p) as im:
                rows.append(dict(file=p.name, split=split, cls=p.stem.rsplit("_", 1)[0],
                                 w=im.size[0], h=im.size[1], mode=im.mode))
    return pd.DataFrame(rows)


def fig_dados(info: pd.DataFrame, counts: pd.DataFrame) -> None:
    fig, (a1, a2) = new_fig(2.45, 1, 2, gridspec_kw=dict(width_ratios=[1, 1.25]))

    # (a) Dimensões originais, escala log nos dois eixos (166–4605 px).
    for split, mk in (("treino", "o"), ("teste", "^")):
        s = info[info.split == split]
        a1.scatter(s.w, s.h, s=10, marker=mk, color=NEUTRAL if split == "treino" else INK,
                   alpha=0.75, linewidths=0.4, edgecolors="white", label=f"{split} ({len(s)})", zorder=3)
    lim = (130, 6000)
    a1.plot(lim, lim, color=AXIS, lw=0.8, zorder=2)
    a1.text(4300, 3150, "quadrada", color=INK2, fontsize=7, rotation=45, ha="center", va="center")
    a1.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Largura original (px)",
           ylabel="Altura original (px)")
    for axis in (a1.xaxis, a1.yaxis):
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: thousands(v)))
        axis.set_minor_formatter(mticker.NullFormatter())
    a1.set_xticks([200, 500, 1000, 2000, 5000]); a1.set_yticks([200, 500, 1000, 2000, 5000])
    a1.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    a1.set_title("(a) Dimensões das 300 imagens")

    # (b) Distribuição por classe e partição (barras horizontais empilhadas, tons de cinza).
    parts = [("Treino", "#4a4a4a", "white"), ("Validação", "#8f8f8f", "white"), ("Teste", "#cfcfcf", INK)]
    y = np.arange(len(LABELS_PT))[::-1]
    left = np.zeros(len(LABELS_PT))
    for col, color, tc in parts:
        vals = counts[col].to_numpy()
        a2.barh(y, vals, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8, label=col)
        for yi, l, v in zip(y, left, vals):
            if v >= 6:
                a2.text(l + v / 2, yi, str(v), ha="center", va="center", fontsize=7, color=tc)
        left += vals
    for yi, tot in zip(y, left):
        a2.text(tot + 1.5, yi, f"{int(tot)}", va="center", fontsize=7.5, color=INK, fontweight="bold")
    a2.set_yticks(y, LABELS_PT)
    a2.tick_params(axis="y", length=0, labelsize=8, labelcolor=INK)
    a2.set_xlim(0, 105); a2.set_xlabel("Número de imagens")
    a2.grid(axis="y", visible=False)
    a2.spines["left"].set_visible(False)
    a2.legend(loc="center right", bbox_to_anchor=(1.0, 0.385), ncols=3, handlelength=1.0, handleheight=0.8,
              borderaxespad=0.2, columnspacing=0.9)
    a2.set_title("(b) Imagens por classe e partição")
    save(fig, "fig_dados")


# ---------------------------------------------------------------------------
# 2. Ladrilhos de fotos (montados no LaTeX)
# ---------------------------------------------------------------------------

def _contain(im: Image.Image, size: int, bg=(255, 255, 255)) -> Image.Image:
    im = im.copy()
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), bg)
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return canvas


def _checker(size: int, cell: int = 12) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size]
    a = np.where(((xx // cell) + (yy // cell)) % 2 == 0, 255, 222).astype(np.uint8)
    return Image.fromarray(np.stack([a] * 3, -1))


def tiles_amostras(ncol: int = 6, px: int = 320) -> None:
    rng = np.random.default_rng(3)
    rows = []
    for c in CLASSES:
        pool = sorted(TRAIN_DIR.glob(f"{c}_*.jpg"))
        cells = []
        for j, p in enumerate(rng.choice(pool, ncol, replace=False)):
            name = f"amostra_{c}_{j}.jpg"
            _contain(to_rgb(Image.open(p)), px).save(TILES / name, quality=93, subsampling=0)
            cells.append(r"\tile{figuras/tiles/" + name + "}")
        rows.append(r"\rowlab{" + CLASS_NAMES_PT[c] + "} & " + " & ".join(cells) + r" \\")
    (TAB / "grade_amostras.tex").write_text(
        "% gerado por relatorio/gerar_figuras.py\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("  ladrilhos: amostras por classe")


def tiles_preproc(info: pd.DataFrame, px: int = 320) -> None:
    examples = ["banana_17.jpg", "mixed_6.jpg"]
    ex_rgba = info[(info.split == "treino") & (info["mode"] == "RGBA")].file.tolist()
    if ex_rgba:
        examples = [ex_rgba[0]] + examples
    gen = torch.Generator().manual_seed(0)
    perm = pixel_permutation(64, PERMUTATION_SEED)
    rows = []
    for i, name in enumerate(examples):
        orig = Image.open(TRAIN_DIR / name)
        # original: transparência mostrada sobre xadrez
        if orig.mode in ("RGBA", "P", "LA"):
            rgba = orig.convert("RGBA")
            rgba.thumbnail((px, px), Image.Resampling.LANCZOS)
            canvas = _checker(px).convert("RGBA")
            canvas.alpha_composite(rgba, ((px - rgba.size[0]) // 2, (px - rgba.size[1]) // 2))
            o = canvas.convert("RGB")
        else:
            o = _contain(orig.convert("RGB"), px)
        o.save(TILES / f"pre_{i}_0.jpg", quality=93, subsampling=0)
        rgb64 = np.array(to_rgb(orig).resize((64, 64), Image.Resampling.BILINEAR))
        x = torch.from_numpy(rgb64).permute(2, 0, 1).float().div(255)[None]
        panels = [rgb64] + [(augment_batch(x, gen)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                            for _ in range(3)]
        panels.append((apply_permutation(x, perm)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        cells = [r"\tile{figuras/tiles/" + f"pre_{i}_0.jpg" + "}"]
        for j, arr in enumerate(panels, start=1):
            # 64×64 ampliado por vizinho mais próximo: mostra os pixels que a rede de fato recebe
            Image.fromarray(arr).resize((px, px), Image.Resampling.NEAREST).save(TILES / f"pre_{i}_{j}.png")
            cells.append(r"\tile{figuras/tiles/" + f"pre_{i}_{j}.png" + "}")
        label = name.replace("_", r"\_")
        rows.append(r"\rowlabpre{\texttt{" + label + "}}{" + f"{orig.mode}, {orig.size[0]}$\\times${orig.size[1]}"
                    + "} & " + " & ".join(cells) + r" \\")
    (TAB / "grade_preproc.tex").write_text(
        "% gerado por relatorio/gerar_figuras.py\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("  ladrilhos: pré-processamento")


# ---------------------------------------------------------------------------
# 3. Comparação principal
# ---------------------------------------------------------------------------

def _curves(rs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([r["history"][key] for r in rs])
    return a.mean(0), a.std(0)


def fig_curvas() -> None:
    fig, axes = new_fig(4.1, 2, 2, sharex=True)
    for col, m in enumerate(MODELS):
        rs = runs_of("main", m)
        ep = np.arange(1, len(rs[0]["history"]["val_loss"]) + 1)
        best = np.mean([r["best_epoch"] for r in rs])
        for row, (metric, ylab) in enumerate((("loss", "Perda (entropia cruzada)"), ("acc", "Acurácia"))):
            ax = axes[row, col]
            mt, st = _curves(rs, f"train_{metric}")
            mv, sv = _curves(rs, f"val_{metric}")
            ax.fill_between(ep, mv - sv, mv + sv, color=COLORS[m], alpha=0.16, lw=0)
            ax.fill_between(ep, mt - st, mt + st, color=COLORS[m], alpha=0.08, lw=0)
            ax.plot(ep, mt, color=COLORS[m], lw=1.2, ls=(0, (3.5, 1.8)))
            ax.plot(ep, mv, color=COLORS[m], lw=1.6)
            ax.axvline(best, color=INK2, lw=0.7, ls=(0, (1, 1.5)))
            # rótulos diretos no fim das curvas (texto em tinta neutra)
            ax.annotate("treino", (ep[-1], mt[-1]), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2, annotation_clip=False)
            ax.annotate("validação", (ep[-1], mv[-1]), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2, annotation_clip=False)
            ax.set_xlim(1, ep[-1])
            if row == 0:
                ax.set_ylim(0, 1.6)
                ax.text(best + 1, 1.52, f"menor perda de val.\n(época {br(best, 1)})", fontsize=6.8,
                        color=INK2, va="top")
                ax.set_title(f"({'ab'[col]}) {m} — perda")
            else:
                ax.set_ylim(0.3, 1.02)
                ax.set_xlabel("Época")
                ax.set_title(f"({'cd'[col]}) {m} — acurácia")
            if col == 0:
                ax.set_ylabel(ylab)
    axes[0, 1].tick_params(labelleft=True)
    comma_axes(*axes.ravel())
    # legenda de estilo (vale para os dois modelos)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=INK2, lw=1.2, ls=(0, (3.5, 1.8))), Line2D([], [], color=INK2, lw=1.6),
         Patch(color=INK2, alpha=0.18, lw=0), Line2D([], [], color=INK2, lw=0.7, ls=(0, (1, 1.5))),
         Line2D([], [], color=COLORS["MLP"], lw=1.6), Line2D([], [], color=COLORS["CNN"], lw=1.6)]
    lab = ["treino", "validação", "±1 desvio-padrão (5 sementes)", "época média de menor perda de validação",
           "MLP", "CNN"]
    fig.legend(h, lab, loc="outside lower center", ncols=6, fontsize=7, handlelength=1.8, columnspacing=1.0)
    save(fig, "fig_curvas")


def fig_confusao() -> list[dict]:
    fig, axes = new_fig(2.75, 1, 2)
    per_class = []
    for ax, m in zip(axes, MODELS):
        rs = runs_of("main", m)
        cm = sum(confusion_matrix(r["test"]["y_true"], r["test"]["y_pred"], labels=range(4)) for r in rs)
        frac = cm / cm.sum(1, keepdims=True)
        ax.imshow(frac, cmap=RAMPS[m], vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i - 0.12, f"{frac[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                        fontweight="bold", color="white" if frac[i, j] > 0.55 else INK)
                ax.text(j, i + 0.22, f"({cm[i, j]})", ha="center", va="center", fontsize=6.5,
                        color="white" if frac[i, j] > 0.55 else INK2)
        ax.set_xticks(range(4), LABELS_PT); ax.set_yticks(range(4), LABELS_PT)
        ax.tick_params(length=0, labelcolor=INK)
        ax.set_xlabel("Classe predita"); ax.set_ylabel("Classe verdadeira"); ax.grid(False)
        ax.set_title(f"({'ab'[MODELS.index(m)]}) {m}")
        for s in ax.spines.values():
            s.set_visible(False)
        for r in rs:
            p, rc, f1, _ = precision_recall_fscore_support(r["test"]["y_true"], r["test"]["y_pred"],
                                                           labels=range(4), zero_division=0)
            for k, c in enumerate(LABELS_PT):
                per_class.append(dict(model=m, cls=c, precision=p[k], recall=rc[k], f1=f1[k]))
    save(fig, "fig_confusao")
    return per_class


def fig_epocas_translacao() -> pd.DataFrame:
    fig, (a1, a2) = new_fig(2.45, 1, 2)
    budget = {}
    for m in MODELS:
        curves = []
        for r in runs_of("main", m):
            vl, tf = np.array(r["history"]["val_loss"]), np.array(r["history"]["test_f1_monitor"])
            curves.append([tf[np.argmin(vl[:E])] for E in range(1, len(vl) + 1)])
        curves = np.array(curves)
        mu, sd = curves.mean(0), curves.std(0)
        budget[m] = (mu, sd)
        E = np.arange(1, len(mu) + 1)
        a1.fill_between(E, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        a1.plot(E, mu, color=COLORS[m], label=m)
        for e in (10, 60):
            a1.plot(e, mu[e - 1], marker=MARKERS[m], color=COLORS[m], mec="white", mew=0.8, ms=4.5)
        a1.annotate(br(mu[-1]), (60, mu[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK2, annotation_clip=False)
    a1.annotate(f"CNN com 10 épocas: {br(budget['CNN'][0][9])}", (10, budget["CNN"][0][9]),
                xytext=(15, 0.955), textcoords="data", fontsize=7, color=INK2, va="center",
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=3))
    a1.set(xlabel="Orçamento máximo de épocas (E)", ylabel="F1 macro (teste)", ylim=(0.3, 1.0), xlim=(1, 60))
    a1.legend(loc="lower right")
    a1.set_title("(a) Desempenho vs. número de épocas")

    df = FRAMES["main"][0]
    fr = sorted(float(k.split("_")[1]) for k in df.columns if k.startswith("shift_"))
    x = np.array(fr) * 100
    a2.axvspan(0, 10, color="#f1f1f1", lw=0, zorder=0)
    a2.text(0.6, 0.445, "faixa vista no\naumento de dados", fontsize=6.8, color=INK2, va="bottom")
    for m in MODELS:
        g = df[df.model == m]
        mu = np.array([g[f"shift_{f:.2f}"].mean() for f in fr])
        sd = np.array([g[f"shift_{f:.2f}"].std() for f in fr])
        a2.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        a2.plot(x, mu, color=COLORS[m], marker=MARKERS[m], mec="white", mew=0.8, ms=4.5, label=m)
        a2.annotate(br(mu[-1]), (x[-1], mu[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK2, annotation_clip=False)
    a2.set(xlabel="Translação da imagem de teste (% do lado)", ylabel="Acurácia (teste)", ylim=(0.4, 1.0),
           xlim=(0, 25))
    a2.set_xticks(x)
    a2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.82))
    a2.set_title("(b) Robustez a translações")
    comma_axes(a1, a2)
    save(fig, "fig_epocas_translacao")
    rows = [dict(E=e, **{m: (budget[m][0][e - 1], budget[m][1][e - 1]) for m in MODELS}) for e in (5, 10, 20, 40, 60)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Varreduras
# ---------------------------------------------------------------------------

def _arch_label(v: str) -> str:
    if v == "[]":
        return "linear"
    s = v.replace(" x2 conv", "").strip("[]").replace(",", "-")
    return s + (" (2 conv/bloco)" if "x2" in v else "")


def fig_arquitetura() -> None:
    df = FRAMES["arch"][0]
    fig, ax = new_fig(2.9)
    offsets = {  # (dx, dy) em pontos, ajustados à mão para evitar colisões
        ("MLP", "[]"): (18, -2), ("MLP", "[256]"): (-8, -12), ("MLP", "[512]"): (26, -20),
        ("MLP", "[512,256]"): (-42, 10), ("MLP", "[1024,512,256]"): (0, 38),
        ("MLP", "[512,256,128,64]"): (-40, 10),
        ("CNN", "[16,32]"): (20, -4), ("CNN", "[32,64]"): (0, -11), ("CNN", "[16,32,64]"): (-24, 6),
        ("CNN", "[32,64,128]"): (0, -19), ("CNN", "[64,128,256]"): (-26, 6),
        ("CNN", "[32,64,128,256]"): (32, 3), ("CNN", "[32,64,128] x2 conv"): (40, -10),
    }
    for m in MODELS:
        g = df[df.model == m].groupby("variant", sort=False).agg(
            f1=("test_f1", "mean"), sd=("test_f1", "std"), p=("n_params", "first"))
        ref = "[512,256]" if m == "MLP" else "[32,64,128]"
        ax.errorbar(g.p, g.f1, yerr=g.sd, fmt=MARKERS[m], ms=5, color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=0.8, capsize=0, mec="white", mew=0.7, label=m, zorder=3)
        ax.plot(g.loc[ref, "p"], g.loc[ref, "f1"], marker=MARKERS[m], ms=9, mfc="none", mec=INK, mew=0.8, zorder=4)
        for v, row in g.iterrows():
            dx, dy = offsets.get((m, v), (0, 8))
            leader = (m, v) in {("MLP", "[512]"), ("MLP", "[512,256]"), ("MLP", "[512,256,128,64]")}
            ax.annotate(_arch_label(v) + (" (ref.)" if v == ref else ""), (row.p, row.f1), xytext=(dx, dy),
                        textcoords="offset points", ha="center", va="center", fontsize=6.6, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=1, shrinkB=4) if leader else None)
    ax.set_xscale("log")
    ax.set_xlim(2.5e3, 3e7)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: (f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k").replace(".", ",")))
    ax.set(xlabel="Parâmetros treináveis (escala log)", ylabel="F1 macro (teste)", ylim=(0.55, 1.0))
    comma_axes(ax)
    ax.legend(loc="upper right")
    ax.text(0.01, 0.02, "círculo/quadrado vazado = configuração de referência; barras = ±1 desvio-padrão (3 sementes)",
            transform=ax.transAxes, fontsize=6.6, color=INK2)
    save(fig, "fig_arquitetura")


OPT_LABEL = {"sgd": "SGD", "sgdm": "SGD+mom.", "rmsprop": "RMSprop", "adam": "Adam"}
COL_LABEL = {"test_f1": "F1 macro (teste)", "best_epoch": "Época de menor perda de val.",
             "time_to_best": "Tempo até essa época (s)", "test_acc": "Acurácia (teste)"}


def _bars(ax, group: str, col: str, ticklabels=None, value_labels=False, nd=2):
    df = FRAMES[group][0]
    order = A.variant_order(group)
    x = np.arange(len(order)); w = 0.38
    for j, m in enumerate(MODELS):
        st = df[df.model == m].groupby("variant")[col].agg(["mean", "std"]).reindex(order)
        bars = ax.bar(x + (j - 0.5) * w, st["mean"], width=w * 0.9, color=COLORS[m], label=m,
                      yerr=st["std"].fillna(0), error_kw=dict(ecolor=INK2, elinewidth=0.7, capsize=1.5))
        if value_labels:
            for rect, v, s in zip(bars, st["mean"], st["std"].fillna(0)):
                ax.text(rect.get_x() + rect.get_width() / 2, v + s + 0.012, br(v, nd), ha="center",
                        va="bottom", fontsize=6.2, color=INK2)
    ax.set_xticks(x, ticklabels or order)
    ax.grid(axis="x", visible=False)


def fig_otimizador_lote() -> None:
    fig, axes = new_fig(3.9, 2, 3)
    specs = [("optim", "Otimizador", ["SGD", "SGD\n+mom.", "RMSprop", "Adam"]),
             ("batch", "Tamanho do lote", None)]
    k = 0
    for row, (group, xlabel, ticks) in enumerate(specs):
        for col, metric in enumerate(("test_f1", "best_epoch", "time_to_best")):
            ax = axes[row, col]
            _bars(ax, group, metric, ticks, value_labels=(metric == "test_f1"))
            if metric == "test_f1":
                ax.set_ylim(0, 1.08)
            ax.set_xlabel(xlabel)
            ax.set_title(f"({'abcdef'[k]}) {COL_LABEL[metric]}", fontsize=8)
            k += 1
    comma_axes(*axes.ravel())
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncols=2)
    save(fig, "fig_otimizador_lote")


def fig_curvas_varredura() -> None:
    fig, axes = new_fig(3.7, 2, 4, sharex=True, sharey=True)
    specs = [("optim", [(v, OPT_LABEL[v]) for v in A.variant_order("optim")]),
             ("batch", [(v, f"lote {v}") for v in A.variant_order("batch")])]
    k = 0
    for row, (group, variants) in enumerate(specs):
        for col, (v, title) in enumerate(variants):
            ax = axes[row, col]
            for m in MODELS:
                rs = runs_of(group, m, v)
                mu, sd = _curves(rs, "val_loss")
                ep = np.arange(1, len(mu) + 1)
                ax.fill_between(ep, mu - sd, mu + sd, color=COLORS[m], alpha=0.14, lw=0)
                ax.plot(ep, mu, color=COLORS[m], lw=1.2, label=m)
                best = np.mean([r["best_epoch"] for r in rs])
                ax.plot(best, np.interp(best, ep, mu), marker=MARKERS[m], ms=4, color=COLORS[m],
                        mec="white", mew=0.7, zorder=4)
            ax.set_title(f"({'abcdefgh'[k]}) {title}", fontsize=8)
            ax.set_ylim(0, 2.0); ax.set_xlim(1, 60)
            if row == 1:
                ax.set_xlabel("Época")
            if col == 0:
                ax.set_ylabel("Perda de validação")
            k += 1
    comma_axes(*axes.ravel())
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=INK2, marker="o", ls="none", ms=4, mec="white")]
    l += ["época média de menor perda de validação"]
    fig.legend(h, l, loc="outside upper right", ncols=3)
    save(fig, "fig_curvas_varredura")


def fig_vies() -> None:
    fig, axes = new_fig(2.55, 1, 3, gridspec_kw=dict(width_ratios=[1, 1.1, 1.1]))
    # (a) permutação fixa de pixels
    a = axes[0]
    _bars(a, "perm", "test_f1", ["original", "permutada"], value_labels=True)
    a.set(ylim=(0, 1.12), ylabel="F1 macro (teste)", xlabel="Entrada")
    a.set_title("(a) Pixels permutados")
    a.legend(loc="upper right", ncols=2, bbox_to_anchor=(1.02, 1.0), handlelength=1.0, columnspacing=0.8)

    # (b) resolução
    b = axes[1]
    res = [32, 64, 96]
    for m in MODELS:
        mu = [stat("res", m, f"{r}px", "test_f1")[0] for r in res]
        sd = [stat("res", m, f"{r}px", "test_f1")[1] for r in res]
        b.errorbar(res, mu, yerr=sd, color=COLORS[m], marker=MARKERS[m], ms=4.5, mec="white", mew=0.7,
                   elinewidth=0.8, capsize=1.5, label=m)
        df = FRAMES["res"][0]
        for r, v, s in zip(res, mu, sd):
            p = df[(df.model == m) & (df.variant == f"{r}px")].n_params.iloc[0]
            txt = (br(p / 1e6, 1) + "M") if p >= 1e6 else (f"{p / 1e3:.0f}k")
            y = v - s - 0.012 if m == "MLP" else v + s + 0.012
            b.text(r, y, txt, ha="center", va="top" if m == "MLP" else "bottom", fontsize=6.4, color=INK2)
    b.set(xlabel="Resolução de entrada (px)", ylim=(0.4, 1.0), xlim=(24, 104))
    b.set_xticks(res)
    b.text(0.03, 0.04, "rótulos = nº de parâmetros", transform=b.transAxes, fontsize=6.4, color=INK2)
    b.set_title("(b) Resolução da imagem")

    # (c) eficiência amostral
    c = axes[2]
    df = FRAMES["datafrac"][0]
    for m in MODELS:
        g = df[df.model == m].groupby("n_train").agg(f1=("test_f1", "mean"), sd=("test_f1", "std")).sort_index()
        c.errorbar(g.index, g.f1, yerr=g.sd, color=COLORS[m], marker=MARKERS[m], ms=4.5, mec="white", mew=0.7,
                   elinewidth=0.8, capsize=1.5, label=m)
        s0 = g.sd.iloc[0]
        c.text(g.index[0], g.f1.iloc[0] + (s0 + 0.012 if m == "CNN" else -s0 - 0.012), br(g.f1.iloc[0]),
               ha="center", va="bottom" if m == "CNN" else "top", fontsize=6.6, color=INK2)
        c.annotate(br(g.f1.iloc[-1]), (g.index[-1], g.f1.iloc[-1]), xytext=(-5, 7), ha="right",
                   textcoords="offset points", va="center", fontsize=6.6, color=INK2)
    c.set(xlabel="Imagens de treino", ylim=(0.4, 1.0), xlim=(35, 205))
    c.set_xticks(sorted(df.n_train.unique()))
    c.set_title("(c) Eficiência amostral")
    comma_axes(*axes)
    save(fig, "fig_vies")


def fig_aumento() -> None:
    fig, axes = new_fig(2.45, 1, 2, sharey=True)
    for ax, m in zip(axes, MODELS):
        ends = []
        for v, color, z in (("sem aug.", NEUTRAL, 2), ("com aug.", COLORS[m], 3)):
            rs = runs_of("aug", m, v)
            mt, _ = _curves(rs, "train_loss")
            mv, sv = _curves(rs, "val_loss")
            ep = np.arange(1, len(mv) + 1)
            ax.fill_between(ep, mv - sv, mv + sv, color=color, alpha=0.14, lw=0, zorder=z)
            ax.plot(ep, mt, color=color, lw=1.1, ls=(0, (3.5, 1.8)), zorder=z)
            ax.plot(ep, mv, color=color, lw=1.5, zorder=z)
            ends.append(("val. " + ("sem aumento" if v == "sem aug." else "com aumento"), mv[-5:].mean()))
        ends.sort(key=lambda t: t[1])
        if ends[1][1] - ends[0][1] < 0.16:  # afasta rótulos de curvas que terminam próximas
            mid = (ends[0][1] + ends[1][1]) / 2
            ends = [(ends[0][0], mid - 0.08), (ends[1][0], mid + 0.08)]
        for txt, y in ends:
            ax.text(61, y, txt, va="center", fontsize=6.6, color=INK2, clip_on=False)
        ax.set(xlim=(1, 60), ylim=(0, 2.3), xlabel="Época")
        ax.set_title(f"({'ab'[MODELS.index(m)]}) {m}")
    axes[0].set_ylabel("Perda")
    axes[1].tick_params(labelleft=True)
    comma_axes(*axes)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK2, lw=1.1, ls=(0, (3.5, 1.8))), Line2D([], [], color=INK2, lw=1.5),
         Line2D([], [], color=NEUTRAL, lw=1.5), Line2D([], [], color=COLORS["MLP"], lw=1.5),
         Line2D([], [], color=COLORS["CNN"], lw=1.5)]
    fig.legend(h, ["treino", "validação", "sem aumento", "com aumento (MLP)", "com aumento (CNN)"],
               loc="outside lower center", ncols=5, fontsize=7)
    save(fig, "fig_aumento")


# ---------------------------------------------------------------------------
# 5. Tabelas LaTeX (geradas dos JSON: os números do texto batem com as execuções)
# ---------------------------------------------------------------------------

def pmtex(mu: float, sd: float, nd: int = 3) -> str:
    return f"{br(mu, nd)}\\,$\\pm$\\,{br(sd, nd)}" if np.isfinite(sd) else br(mu, nd)


def write(name: str, body: str) -> None:
    (TAB / name).write_text("% gerado por relatorio/gerar_figuras.py\n" + body, encoding="utf-8")
    print(f"  tabela: relatorio/tabelas/{name}")


def tab_dados(counts: pd.DataFrame) -> None:
    lines = [f"{r['Classe']} & {r['Treino']} & {r['Validação']} & {r['Teste']} & "
             f"{r['Treino'] + r['Validação'] + r['Teste']} \\\\" for _, r in counts.iterrows()]
    tot = counts[["Treino", "Validação", "Teste"]].sum()
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Total}} & {tot.Treino} & {tot['Validação']} & {tot.Teste} & {tot.sum()} \\\\")
    write("tab_dados.tex", "\n".join(lines) + "\n")


def _row(df, model, variant, cols):
    g = df[(df.model == model) & (df.variant == variant)]
    out = []
    for c, nd in cols:
        if c == "n_params":
            out.append(thousands(g.n_params.iloc[0]))
        elif c == "sec_per_epoch":
            out.append(br(g[c].mean(), 2))
        else:
            out.append(pmtex(g[c].mean(), g[c].std(), nd))
    return out


def tab_main() -> None:
    df = FRAMES["main"][0]
    cols = [("n_params", 0), ("test_acc", 3), ("test_f1", 3), ("val_f1", 3), ("best_epoch", 1),
            ("time_to_best", 1), ("sec_per_epoch", 2)]
    lines = [f"{m} & " + " & ".join(_row(df, m, "referência", cols)) + r" \\" for m in MODELS]
    write("tab_main.tex", "\n".join(lines) + "\n")


def tab_por_classe(per_class: list[dict]) -> None:
    pc = pd.DataFrame(per_class).groupby(["cls", "model"], sort=False).agg(["mean", "std"])
    lines = []
    for c in LABELS_PT:
        cells = []
        for m in MODELS:
            for met in ("precision", "recall", "f1"):
                cells.append(pmtex(pc.loc[(c, m), (met, "mean")], pc.loc[(c, m), (met, "std")], 2))
        lines.append(f"{c} & " + " & ".join(cells) + r" \\")
    write("tab_por_classe.tex", "\n".join(lines) + "\n")


def tab_arch() -> None:
    df = FRAMES["arch"][0]
    cols = [("n_params", 0), ("test_acc", 3), ("test_f1", 3), ("val_f1", 3), ("best_epoch", 1),
            ("sec_per_epoch", 2)]
    lines = []
    for m in MODELS:
        order = A.variant_order("arch", m)
        for i, v in enumerate(order):
            ref = v == ("[512,256]" if m == "MLP" else "[32,64,128]")
            name = _arch_label(v).replace("linear", "linear (sem oculta)")
            name = name.replace("-", "--") if m == "MLP" else name.replace("-", "--")
            if ref:
                name = r"\textbf{" + name + r"}$^{\ast}$"
            first = (r"\multirow{" + str(len(order)) + "}{*}{" + m + "}") if i == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(_row(df, m, v, cols)) + r" \\")
        if m == "MLP":
            lines.append(r"\midrule")
    write("tab_arch.tex", "\n".join(lines) + "\n")


def tab_treino() -> None:
    lines = []
    for group, title, label in (("optim", "Otimizador", lambda v: OPT_LABEL[v]),
                                ("batch", "Lote", lambda v: v)):
        df = FRAMES[group][0]
        order = A.variant_order(group)
        for i, v in enumerate(order):
            cells = []
            for m in MODELS:
                cells += _row(df, m, v, [("test_f1", 3), ("best_epoch", 1), ("time_to_best", 1)])
            first = (r"\multirow{" + str(len(order)) + "}{*}{" + title + "}") if i == 0 else ""
            ref = (v == "adam") if group == "optim" else (v == "32")
            name = label(v) + (r"$^{\ast}$" if ref else "")
            lines.append(f"{first} & {name} & " + " & ".join(cells) + r" \\")
        if group == "optim":
            lines.append(r"\midrule")
    write("tab_treino.tex", "\n".join(lines) + "\n")


def tab_vies() -> None:
    specs = [("res", "Resolução", {"32px": "32 px", "64px": r"64 px$^{\ast}$", "96px": "96 px"}),
             ("aug", "Aumento de dados", {"sem aug.": "sem", "com aug.": r"com$^{\ast}$"}),
             ("perm", "Pixels", {"original": r"originais$^{\ast}$", "permutado": "permutados"}),
             ("datafrac", "Imagens de treino", None)]
    lines = []
    for k, (group, title, names) in enumerate(specs):
        df = FRAMES[group][0]
        order = A.variant_order(group)
        for i, v in enumerate(order):
            cells = []
            for m in MODELS:
                cells += _row(df, m, v, [("n_params", 0), ("test_acc", 3), ("test_f1", 3)])
            if group == "datafrac":
                n = int(df[(df.variant == v)].n_train.iloc[0])
                name = f"{n} ({v.replace('%', r'\%')})" + (r"$^{\ast}$" if v == "100%" else "")
            else:
                name = names[v]
            first = (r"\multirow{" + str(len(order)) + "}{*}{" + title + "}") if i == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(cells) + r" \\")
        if k < len(specs) - 1:
            lines.append(r"\midrule")
    write("tab_vies.tex", "\n".join(lines) + "\n")


def tab_epocas_translacao(budget: pd.DataFrame) -> None:
    lines = [f"{int(r.E)} & " + " & ".join(pmtex(*r[m], 3) for m in MODELS) + r" \\" for _, r in budget.iterrows()]
    write("tab_orcamento.tex", "\n".join(lines) + "\n")
    df = FRAMES["main"][0]
    fr = sorted(float(k.split("_")[1]) for k in df.columns if k.startswith("shift_"))
    lines = []
    for m in MODELS:
        g = df[df.model == m]
        lines.append(f"{m} & " + " & ".join(pmtex(g[f'shift_{f:.2f}'].mean(), g[f'shift_{f:.2f}'].std(), 3)
                                           for f in fr) + r" \\")
    write("tab_translacao.tex", "\n".join(lines) + "\n")


def numeros_texto(info: pd.DataFrame) -> None:
    """Fatos citados no texto, para conferência."""
    aspect = info.w / info.h
    d = dict(
        n_imagens=len(info),
        largura=(int(info.w.min()), int(info.w.max()), int(info.w.median())),
        altura=(int(info.h.min()), int(info.h.max()), int(info.h.median())),
        aspecto=(round(float(aspect.min()), 2), round(float(aspect.max()), 2)),
        nao_quadradas_pct=round(float((np.abs(aspect - 1) > 0.05).mean() * 100), 1),
        modos=info.groupby(["split", "mode"]).size().to_dict(),
        execucoes=len(RUNS),
        tempo_total_min=round(sum(r["time_total"] for r in RUNS.values()) / 60, 1),
        pior_cnn=float(FRAMES["main"][0].query("model=='CNN'").test_f1.min()),
        melhor_mlp=float(FRAMES["main"][0].query("model=='MLP'").test_f1.max()),
    )
    (OUT / "numeros_texto.json").write_text(json.dumps({k: str(v) for k, v in d.items()}, indent=1,
                                                       ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: str(v) for k, v in d.items()}, indent=1, ensure_ascii=False))


def main() -> None:
    for p in (FIG, TILES, TAB):
        p.mkdir(parents=True, exist_ok=True)
    print(f"{len(RUNS)} execuções carregadas")
    info = image_info()
    b = make_bundle(64)
    counts = pd.DataFrame({
        "Classe": LABELS_PT,
        "Treino": np.bincount(b.y_train.numpy(), minlength=4),
        "Validação": np.bincount(b.y_val.numpy(), minlength=4),
        "Teste": np.bincount(b.y_test.numpy(), minlength=4),
    })
    fig_dados(info, counts)
    tiles_amostras()
    tiles_preproc(info)
    fig_curvas()
    per_class = fig_confusao()
    budget = fig_epocas_translacao()
    fig_arquitetura()
    fig_otimizador_lote()
    fig_curvas_varredura()
    fig_vies()
    fig_aumento()
    tab_dados(counts); tab_main(); tab_por_classe(per_class); tab_arch(); tab_treino(); tab_vies()
    tab_epocas_translacao(budget)
    numeros_texto(info)


if __name__ == "__main__":
    main()
