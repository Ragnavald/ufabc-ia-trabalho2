"""Caminhos e constantes globais do projeto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "cenarioBdataset"
TRAIN_DIR = DATA_DIR / "train_zip" / "train"
TEST_DIR = DATA_DIR / "test_zip" / "test"

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Rótulos extraídos do prefixo do nome do arquivo (ex.: "apple_12.jpg").
CLASSES = ("apple", "banana", "mixed", "orange")
CLASS_NAMES_PT = {"apple": "maçã", "banana": "banana", "mixed": "misto", "orange": "laranja"}
N_CLASSES = len(CLASSES)

# Divisão treino/validação feita sobre a pasta de treino (o teste original fica intocado).
VAL_FRACTION = 0.20
SPLIT_SEED = 42

# Semente da permutação fixa de pixels (experimento de viés indutivo espacial).
PERMUTATION_SEED = 1234
