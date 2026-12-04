# Trabalho 2 — IA (UFABC): MLP vs. LSTM em séries temporais do Ibovespa

**Cenário B (séries temporais).** Comparação entre uma rede densa (MLP, *baseline*) e uma rede
recorrente (LSTM, com RNN simples e GRU como variações), ambas construídas e treinadas do zero em
PyTorch, sem modelos pré-treinados.

## Base de dados

Histórico diário do **Ibovespa (`^BVSP`)** com abertura, máxima, mínima, fechamento e volume, obtido
da API pública de gráficos do Yahoo Finance (`query1.finance.yahoo.com/v8/finance/chart/%5EBVSP`).
O script `baixar_dados.py` baixa a série e monta o dataset:

| Arquivo | Conteúdo |
|---|---|
| `data/ibovespa_bruto.csv` | OHLCV de 8.324 pregões, de 27/04/1993 a 03/12/2026, como baixado (feriados sem cotação e o pregão do dia do download, possivelmente incompleto, ficam de fora) |
| `data/ibovespa_dataset.csv` | 7.042 pregões a partir de 01/07/1998: preços, atributos, alvos e divisão |
| `data/metadados.json` | fonte, data e hora do download, contagens e períodos |

Colunas derivadas do dataset (pregão *t*; `r` em %):

| Coluna | Definição |
|---|---|
| `ret` | retorno logarítmico: 100 · ln(C<sub>t</sub> / C<sub>t−1</sub>) |
| `log_amp` | log da amplitude diária: ln(100 · ln(H<sub>t</sub> / L<sub>t</sub>)) |
| `alvo_vol5` | **alvo principal**: ln da volatilidade realizada anualizada dos 5 pregões seguintes, ln √(252/5 · Σ<sub>k=1..5</sub> r<sub>t+k</sub>²) |
| `alvo_ret1` | alvo complementar: retorno do próximo pregão, r<sub>t+1</sub> |
| `divisao` | `historico` (antes de 2000, só para as janelas), `treino`, `validacao`, `teste` |

Os CSVs usados nos experimentos estão incluídos no projeto. Baixar de novo
(`python baixar_dados.py`) estende a série até a data atual e pode trazer pequenas revisões do
Yahoo, então os números publicados podem mudar. Para regerar o dataset a partir do CSV bruto salvo,
sem acessar a internet, use `python baixar_dados.py --so-dataset`.

## Como executar

Requer Python ≥ 3.10 (os experimentos foram rodados com Python 3.14.7, em CPU). O ambiente virtual e
o `requirements.txt` são os da raiz do projeto, compartilhados com o Cenário A.

```bash
python -m venv .venv                     # na raiz do projeto
.venv\Scripts\activate                   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd cenario_b

python -m unittest discover -s tests -v  # 19 testes de sanidade (~5 s)
python baixar_dados.py --so-dataset      # (opcional) regera o dataset do CSV bruto
python run_experiments.py --list         # grupos de experimentos
python run_experiments.py                # todos os grupos (122 execuções, ~40 min em CPU de 6 threads)
python run_experiments.py main           # só a comparação principal (~3 min)
python analyze.py                        # figuras e tabelas
```

`run_experiments.py` salva um JSON por execução em `results/runs/` e pula as que já existem, então
pode ser interrompido e retomado. `analyze.py` gera `results/figures/*.png`,
`results/tables/*.csv` e `results/summary.md`.

## Versões utilizadas

| Biblioteca | Versão | Uso |
|---|---|---|
| torch (CPU) | 2.15.0 | modelos e treino |
| numpy | 2.5.5 | arrays, janelas, regressões lineares de referência (mínimos quadrados) |
| pandas | 3.1.2 | dataset e tabelas |
| scikit-learn | 1.9.1 | métricas (MSE, MAE, R²) |
| matplotlib | 3.11.2 | gráficos |

O download usa só a biblioteca padrão (`urllib`).

## Estrutura

```
baixar_dados.py      download do Yahoo Finance e criação do dataset
src/config.py        caminhos, períodos da divisão, atributos, tarefas, sementes
src/data.py          atributos e alvos, divisão com purga, padronização, janelas deslizantes
src/models.py        MLP e rede recorrente (RNN simples / LSTM / GRU)
src/baselines.py     referências não neurais: média, persistência, HAR-RV, regressão linear
src/train.py         configuração, laço de treino, seleção por validação, métricas, sensibilidade
src/experiments.py   definição dos grupos de experimentos
run_experiments.py   execução dos experimentos
analyze.py           figuras, tabelas, testes de Diebold-Mariano e resumo
tests/               testes do pipeline
```

## Metodologia (resumo)

- **Tarefas.** Principal: prever o log da volatilidade realizada dos próximos 5 pregões, um alvo com
  estrutura temporal real (agrupamento de volatilidade). Complementar: prever o retorno (e daí o
  preço) do próximo pregão, que é próximo de um passeio aleatório.
- **Divisão cronológica.** Treino de 2000 a 2018, validação de 2019 a 2022 (inclui a covid-19) e
  teste de 2023 a 03/12/2026 (inclui a queda de 13,9% de 26/10/2026). Há **purga**: uma origem só entra
  numa divisão se o alvo também terminar nela, então nenhum alvo de treino usa retornos da
  validação. As janelas podem olhar para o passado da divisão anterior, que é informação disponível.
  Todas as janelas (L = 5 a 250) usam exatamente as mesmas amostras.
- **Pré-processamento.** Atributos e alvo padronizados com média e desvio **só do treino**. Entrada:
  janela de L = 60 pregões × 2 atributos (retorno e log da amplitude). A MLP recebe a janela
  **achatada** (vetor de 120 posições); a LSTM recebe a sequência (60 passos × 2).
- **MLP de referência:** `Flatten → [Linear → ReLU → Dropout 0,2] × (128, 64) → Linear(1)`, com 23.809 parâmetros.
- **LSTM de referência:** `LSTM(2 → 64, 1 camada) → último estado → Dropout 0,2 → Linear(1)`, com 17.473 parâmetros,
  que não dependem de L.
- **Treino:** MSE, Adam (lr 1e-3, weight decay 1e-4), lote 64, 60 épocas, recorte da norma do
  gradiente em 1,0 nos dois modelos; fica o checkpoint de menor perda de validação. Cinco sementes
  na comparação principal e três nas varreduras.
- **Métricas:** MSE e MAE na escala do alvo, R², correlação, ganho sobre a previsão ingênua
  (1 − MSE/MSE<sub>ingênuo</sub>), erro em pontos percentuais de volatilidade, acerto de direção e
  erro em pontos do índice (tarefa de retorno), época e tempo até a melhor validação, e teste de
  Diebold-Mariano entre modelos.
- **Referências não neurais:** média do treino, persistência (passeio aleatório), HAR-RV (Corsi,
  2009), HAR-RV com amplitude e regressão linear sobre a janela achatada.
- **Experimentos:** célula recorrente (RNN/LSTM/GRU), arquitetura (camadas e neurônios; unidades e
  camadas recorrentes), otimizador, tamanho do lote, número de épocas, comprimento da janela,
  passos de tempo permutados (destrói a ordem temporal), atributos de entrada, tarefa de retorno e
  sensibilidade do modelo a cada defasagem (|∂ŷ/∂x|).
