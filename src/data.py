"""Carregamento, pré-processamento, divisão e aumento de dados das imagens de frutas.

Pipeline:
  1. Leitura do JPEG -> conversão para RGB (imagens RGBA/paleta são compostas sobre fundo branco).
  2. Redimensionamento para size x size (interpolação bilinear com antialiasing do Pillow).
  3. Cache em disco como uint8 (N, H, W, 3).
  4. Divisão estratificada treino/validação sobre a pasta de treino; pasta de teste mantida à parte.
  5. Normalização por canal (média/desvio calculados apenas no conjunto de treino).
  6. Aumento de dados (somente no treino, aplicado on-the-fly por lote).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import CACHE_DIR, CLASSES, SPLIT_SEED, TEST_DIR, TRAIN_DIR, VAL_FRACTION

# ---------------------------------------------------------------------------
# Leitura das imagens
# ---------------------------------------------------------------------------

def label_from_filename(path: Path) -> int:
    """'banana_12.jpg' -> índice de 'banana' em CLASSES."""
    return CLASSES.index(path.stem.rsplit("_", 1)[0])


def to_rgb(im: Image.Image) -> Image.Image:
    """Converte para RGB compondo canais alfa sobre fundo branco.

    Converter RGBA direto para RGB descarta o alfa e pode revelar cores arbitrárias
    (geralmente preto) nas regiões transparentes; o fundo branco é coerente com a
    maioria das fotos da base.
    """
    if im.mode == "P":
        im = im.convert("RGBA")
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im.convert("RGBA"))
        return bg.convert("RGB")
    return im.convert("RGB")


def load_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im = to_rgb(im)
        im = im.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_folder(folder: Path, size: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files = sorted(folder.glob("*.jpg"))
    X = np.stack([load_image(p, size) for p in files])
    y = np.array([label_from_filename(p) for p in files], dtype=np.int64)
    return X, y, [p.name for p in files]


def load_dataset(size: int, use_cache: bool = True) -> dict:
    """Retorna dict com arrays uint8 NHWC de treino (pasta train) e teste (pasta test)."""
    cache = CACHE_DIR / f"fruits_{size}px.npz"
    if use_cache and cache.exists():
        d = np.load(cache)
        return {k: (d[k].tolist() if k.endswith("files") else d[k]) for k in d.files}
    Xtr, ytr, ftr = load_folder(TRAIN_DIR, size)
    Xte, yte, fte = load_folder(TEST_DIR, size)
    out = dict(train_X=Xtr, train_y=ytr, train_files=ftr, test_X=Xte, test_y=yte, test_files=fte)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{k: np.asarray(v) for k, v in out.items()})
    return out


def image_hash(img: np.ndarray, size: int = 16) -> str:
    """Hash de uma versão reduzida em tons de cinza (detecção de duplicatas quase exatas)."""
    small = Image.fromarray(img).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    q = (np.asarray(small) // 16).astype(np.uint8)  # quantização tolera recompressão JPEG
    return hashlib.md5(q.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Tensores, divisão e normalização
# ---------------------------------------------------------------------------

def to_tensor(X: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> float32 NCHW em [0, 1]."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div_(255.0).contiguous()


@dataclass
class DataBundle:
    x_train: torch.Tensor  # [0,1], NCHW (normalização é aplicada no lote, após o aumento)
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    mean: torch.Tensor  # (1, 3, 1, 1)
    std: torch.Tensor
    files_train: list[str]
    files_val: list[str]
    files_test: list[str]
    img_size: int

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def make_bundle(img_size: int, train_fraction: float = 1.0, fraction_seed: int = 0,
                val_fraction: float = VAL_FRACTION, split_seed: int = SPLIT_SEED) -> DataBundle:
    d = load_dataset(img_size)
    X, y, files = d["train_X"], d["train_y"], np.asarray(d["train_files"])
    idx = np.arange(len(y))
    idx_tr, idx_val = train_test_split(idx, test_size=val_fraction, stratify=y, random_state=split_seed)
    if train_fraction < 1.0:
        # Subamostragem estratificada só do treino: validação e teste permanecem idênticos.
        idx_tr, _ = train_test_split(idx_tr, train_size=train_fraction, stratify=y[idx_tr],
                                     random_state=fraction_seed)
    idx_tr, idx_val = np.sort(idx_tr), np.sort(idx_val)

    x_train = to_tensor(X[idx_tr])
    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)
    return DataBundle(
        x_train=x_train, y_train=torch.from_numpy(y[idx_tr]),
        x_val=to_tensor(X[idx_val]), y_val=torch.from_numpy(y[idx_val]),
        x_test=to_tensor(d["test_X"]), y_test=torch.from_numpy(d["test_y"]),
        mean=mean, std=std,
        files_train=files[idx_tr].tolist(), files_val=files[idx_val].tolist(),
        files_test=list(d["test_files"]), img_size=img_size,
    )


# ---------------------------------------------------------------------------
# Aumento de dados e transformações geométricas
# ---------------------------------------------------------------------------

def shift_images(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Translada o lote (dx > 0: direita, dy > 0: baixo), preenchendo bordas por replicação."""
    if dx == 0 and dy == 0:
        return x
    p = max(abs(dx), abs(dy))
    H, W = x.shape[-2:]
    xp = F.pad(x, (p, p, p, p), mode="replicate")
    return xp[..., p - dy:p - dy + H, p - dx:p - dx + W]


def augment_batch(x: torch.Tensor, gen: torch.Generator, max_shift_frac: float = 0.10,
                  flip: bool = True, color: float = 0.15) -> torch.Tensor:
    """Aumento leve e plausível para fotos de frutas:
    espelhamento horizontal, translação aleatória (até 10% do lado) e brilho/contraste."""
    B, _, H, W = x.shape
    if flip:
        m = torch.rand(B, generator=gen) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(-1), x)
    s = int(round(max_shift_frac * H))
    if s > 0:
        xp = F.pad(x, (s, s, s, s), mode="replicate")
        ox = torch.randint(0, 2 * s + 1, (B,), generator=gen).tolist()
        oy = torch.randint(0, 2 * s + 1, (B,), generator=gen).tolist()
        x = torch.stack([xp[i, :, oy[i]:oy[i] + H, ox[i]:ox[i] + W] for i in range(B)])
    if color > 0:
        b = (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * color
        c = 1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * color
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mu) * c + mu + b).clamp_(0.0, 1.0)
    return x


def pixel_permutation(img_size: int, seed: int) -> torch.Tensor:
    """Permutação fixa das H*W posições espaciais (os 3 canais de um pixel andam juntos)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(img_size * img_size, generator=g)


def apply_permutation(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x.shape
    return x.reshape(B, C, H * W)[:, :, perm].reshape(B, C, H, W)
