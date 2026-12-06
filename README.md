# Trabalho 2 — IA (UFABC): MLP vs. CNN na classificação de imagens de frutas

**Cenário A (visão computacional).** Comparação entre uma rede densa (MLP, *baseline*) e uma rede
convolucional (CNN), ambas construídas e treinadas do zero em PyTorch, sem modelos pré-treinados.

## Base de dados

[*Fruit Images for Object Detection*](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection)
(Kaggle, licença CC0, domínio público): 300 fotos JPEG em 4 classes, com o rótulo no nome do
arquivo (`apple_12.jpg`). Os arquivos `.xml` (caixas delimitadoras no formato Pascal VOC) não são
usados, porque a tarefa aqui é de classificação.

| Classe | `train_zip/train` | `test_zip/test` |
|---|---|---|
| maçã (`apple`) | 75 | 19 |
| banana (`banana`) | 73 | 18 |
| misto (`mixed`, várias frutas) | 20 | 5 |
| laranja (`orange`) | 72 | 18 |

Os dados ficam na pasta `dados/`, com a mesma estrutura do arquivo do Kaggle:

```
dados/train_zip/train/   240 imagens (.jpg) e anotações (.xml)
dados/test_zip/test/      60 imagens (.jpg) e anotações (.xml)
```

Para obter a base do zero: abra o link acima, clique em *Download* (é preciso ter uma conta no
Kaggle) e extraia o arquivo baixado dentro de `dados/`, de modo que existam as pastas
`dados/train_zip/train` e `dados/test_zip/test`. Os caminhos ficam em `src/config.py`.

## Como executar

Requer Python ≥ 3.10 (os experimentos foram rodados com Python 3.14.7, em CPU).

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v   # 17 testes de sanidade (~10 s)
python run_experiments.py --list          # grupos de experimentos
python run_experiments.py                 # todos os grupos (115 execuções, ~45 min em CPU de 6 threads)
python run_experiments.py main            # só a comparação principal (~3 min)
python analyze.py                         # figuras e tabelas
```

`run_experiments.py` salva um JSON por execução em `results/runs/` e pula as que já existem, então
pode ser interrompido e retomado. Execuções com configuração idêntica são compartilhadas entre os
grupos. `analyze.py` gera `results/figures/*.png`, `results/tables/*.csv` e `results/summary.md`.

## Versões utilizadas

| Biblioteca | Versão | Uso |
|---|---|---|
| torch (CPU) | 2.15.0 | modelos e treino |
| numpy | 2.5.5 | arrays |
| pandas | 3.1.2 | tabelas de resultados |
| scikit-learn | 1.9.1 | divisão estratificada e métricas (acurácia, F1, matriz de confusão) |
| matplotlib | 3.11.2 | gráficos |
| pillow | 13.0.0 | leitura dos JPEG (já é dependência do matplotlib) |

## Estrutura

```
src/config.py        caminhos, classes, sementes
src/data.py          leitura, conversão RGB, redimensionamento, divisão, normalização, aumento de dados
src/models.py        MLP e CNN
src/train.py         configuração, laço de treino, seleção por validação, avaliação
src/experiments.py   definição dos grupos de experimentos
run_experiments.py   execução dos experimentos
analyze.py           figuras, tabelas e resumo
tests/               testes do pipeline
relatorio/           artigo final (LaTeX): relatorio.tex, referencias.bib, figuras e tabelas
dados/               base de imagens (ver "Base de dados")
```

## Relatório

O artigo final está em [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf). As figuras (PDF
vetorial) e os corpos das tabelas são gerados a partir de `results/` por
`python relatorio/gerar_figuras.py`, rodado na raiz do projeto. O PDF é compilado com
[Tectonic](https://tectonic-typesetting.github.io): `tectonic -X compile relatorio/relatorio.tex`.

## Metodologia (resumo)

- **Divisão.** A pasta de teste (60 imagens) é usada apenas na avaliação final. A pasta de treino é
  dividida de forma estratificada em 80% treino (192) e 20% validação (48), com semente fixa.
- **Pré-processamento.** Imagens RGBA e de paleta são compostas sobre fundo branco e convertidas
  para RGB. Todas são redimensionadas para 64×64 (bilinear com antialiasing) e normalizadas por
  canal com média e desvio calculados só no treino. Para a MLP, o tensor `3×64×64` é achatado em
  um vetor de 12.288 posições; a CNN recebe o tensor espacial.
- **Aumento de dados** (só no treino, aplicado igualmente aos dois modelos): espelhamento
  horizontal, translação de até 10% e variação de brilho e contraste.
- **MLP de referência:** `Flatten → [Linear → BatchNorm → ReLU → Dropout 0,3] × (512, 256) → Linear(4)`.
- **CNN de referência:** 3 blocos `Conv3×3 → BatchNorm → ReLU → MaxPool2×2` com 32, 64 e 128
  filtros, seguidos de `Global Average Pooling → Dropout 0,3 → Linear(4)`.
- **Treino:** Adam (lr 1e-3, weight decay 1e-4), lote 32, 60 épocas e entropia cruzada com pesos
  inversamente proporcionais à frequência das classes. Fica o checkpoint de menor perda de
  validação. Cada configuração roda com 5 sementes (comparação principal) ou 3 (demais grupos).
- **Métricas:** acurácia, F1 macro (principal, por causa do desbalanceamento), métricas por
  classe, matriz de confusão, época e tempo até a melhor validação.
- **Experimentos:** arquitetura (camadas e neurônios; blocos e filtros), otimizador (SGD,
  SGD+momentum, RMSprop, Adam), tamanho do lote, número de épocas, resolução, aumento de dados,
  pixels permutados (destrói a estrutura espacial), fração dos dados de treino e robustez a
  translações.
