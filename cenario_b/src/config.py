"""Caminhos e constantes globais do Cenário B (séries temporais do Ibovespa)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # pasta cenario_b/

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "ibovespa_bruto.csv"          # OHLCV diário completo, como baixado
DATASET_CSV = DATA_DIR / "ibovespa_dataset.csv"    # dataset derivado (atributos, alvos, divisão)
META_JSON = DATA_DIR / "metadados.json"

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Fonte: API pública de gráficos do Yahoo Finance, índice Ibovespa (^BVSP), barras diárias.
TICKER = "^BVSP"
YAHOO_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/%5EBVSP"
             "?period1={start}&period2={end}&interval=1d")

# Período. As linhas anteriores a TRAIN_START servem só de histórico para as primeiras janelas
# (a maior janela testada tem 250 pregões, ~1 ano). Começar em 2000 deixa de fora a hiperinflação,
# o Plano Real e o câmbio fixo, e mantém só o regime de câmbio flutuante e metas de inflação (1999+).
HISTORY_START = "1998-07-01"
TRAIN_START = "2000-01-01"
VAL_START = "2019-01-01"
TEST_START = "2023-01-01"
SPLITS = ("treino", "validacao", "teste")

TRADING_DAYS = 252  # anualização da volatilidade

# Atributos por pregão (canais da série multivariada de entrada).
#   ret      = retorno logarítmico de fechamento a fechamento, em %
#   log_amp  = log da amplitude diária: ln(100 * ln(máxima / mínima))
FEATURES = ("ret", "log_amp")

# Tarefas de previsão: coluna-alvo no dataset e horizonte em pregões.
#   vol = log da volatilidade realizada anualizada (%) dos próximos 5 pregões (tarefa principal)
#   ret = retorno logarítmico do próximo pregão, em % (tarefa complementar: preço)
TASKS = {
    "vol": {"target": "alvo_vol5", "horizon": 5},
    "ret": {"target": "alvo_ret1", "horizon": 1},
}

# Semente da permutação fixa dos passos de tempo (experimento de viés indutivo temporal).
PERMUTATION_SEED = 1234
