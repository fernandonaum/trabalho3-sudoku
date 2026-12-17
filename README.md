# Sudoku 4×4 com LTN, LBM e reparo MaxSAT

**Equipe 5 · Fundamentos de IA · IComp/UFAM · 2026**  
Professor Edjard Mota

[Relatório SBC](relatorio.pdf) · [Análise e rastros](docs/ANALISE.md) · [Enunciado](ENUNCIADO.pdf) · [Estratégias](docs/estrategias_raciocinio.md) · [Sudoku 9×9](sudoku_9x9/README.md)

## Autoria

| Integrante | Seção da análise |
| --- | --- |
| Luis Felipe Ferreira Cavalcante | 1. Modelagem |
| Guilherme Paiva Orlando e Gilson Almeida Martins Filho | 2. Protocolo e resultados |
| Guilherme Paiva Orlando e Gabriel Lucas Araújo Matos | 3. Comparação e discussão |
| Yuri Garcia e Silva e Gilson Almeida Martins Filho | 4. Rastros de resolução |
| Fernando Naum Santos Batista | 5. Referências consultadas e 6. Estratégias, extensão e conclusão |

## Instalação e testes

Execute os comandos na raiz do projeto, na mesma pasta que `requirements.txt`. Usamos Python 3.12.16, PyTorch para CPU, NumPy e pandas. O [ambiente de referência](results/environment.txt) registra as versões.

```bash
python -m venv .venv
```

Ative o ambiente com `.\.venv\Scripts\Activate.ps1` no PowerShell, `.venv\Scripts\activate.bat` no Prompt de Comando ou `source .venv/bin/activate` no Linux e macOS.

```bash
python -m pip install -r requirements.txt
python -m sudoku.kb
python -m unittest discover -s tests -v
```

A KB vazia tem 64 variáveis e 448 cláusulas. A suíte inclui 22 testes, com o [registro da execução](results/test_log.txt). A implementação da LTN usa operadores diferenciáveis em PyTorch.

### Por que usar PyTorch em `compute_R1`?

R1 exige exatamente um número por célula. Como o domínio tem quatro valores, podemos avaliar em paralelo a existência de um valor e as seis exclusões entre pares. A mesma função `exactly_one` também serve a linhas, colunas e blocos. O PyTorch diferencia todas essas operações automaticamente. Essa escolha preserva o objetivo lógico do exemplo fornecido e dispensa a dependência do pacote `ltn`. A [seção 1.2 da análise](docs/ANALISE.md#12-diferenciação-e-amostragem) descreve os testes de satisfação e gradiente.

## Exemplo 4×4

A primeira instância do arquivo do professor tem solução única. O exemplo usa a semente 1 e verifica as duas saídas contra a KB original.

```python
from sudoku.kb import build_kb
from sudoku.lbm_solver import LogicalBoltzmannMachine
from sudoku.ltn_solver import solve
from sudoku.maxsat_repair import count_violations

board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
kb = build_kb(board)
ltn = solve(board, max_iter=180, seed=1)
lbm = LogicalBoltzmannMachine(kb).solve(board, seed=1)
for result in (ltn, lbm):
    assert count_violations(result["board"], kb) == 0
    print(result["board"])
```

Saída de cada método no ambiente de referência

```text
[[1, 4, 2, 3], [3, 2, 4, 1], [2, 3, 1, 4], [4, 1, 3, 2]]
```

Para testar o reparo em uma entrada comprovadamente inconsistente, execute o trecho abaixo. A grade A2 exige pelo menos uma alteração. A saída exibe `True False 4,3,3`, indicando sucesso na base ativa e uma pista original descartada na linha 4, coluna 3, com valor 3.

```python
from sudoku.experiments import load_benchmark, run_one

a2 = load_benchmark("data/sample_boards.csv").iloc[2].board
row = run_one(a2, "ltn+maxsat:greedy", seed=0)
print(row["solved"], row["solved_original"], row["removed_clues"])
```

## Resultados do experimento principal

Cada linha reúne 30 tabuleiros e três sementes. **Original** conta soluções que preservam todas as pistas recebidas. **Ativa** considera as pistas remanescentes. As médias incluem as falhas. Os tempos estão em milissegundos. Uma iteração corresponde a uma atualização de Adam ou a uma proposta de Metropolis. As chamadas e iterações do `greedy` incluem as avaliações descartadas.

| Método | Ativa | Original | ms | Iterações | Violações | Reparos | Chamadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LTN | 75/90 | 75/90 | 70,76 | 43,9 | 0,933 | 0,000 | 1,00 |
| LBM | 89/90 | 89/90 | 11,18 | 3957,3 | 0,044 | 0,000 | 1,00 |
| LTN + degree | 87/90 | 82/90 | 122,26 | 76,0 | 0,178 | 0,278 | 1,28 |
| LTN + random | 86/90 | 78/90 | 127,10 | 78,9 | 0,222 | 0,289 | 1,29 |
| LTN + greedy | 90/90 | 82/90 | 142,33 | 88,4 | 0,000 | 0,211 | 1,44 |
| LBM + degree | 90/90 | 89/90 | 14,36 | 4426,7 | 0,000 | 0,011 | 1,01 |
| LBM + random | 90/90 | 89/90 | 14,58 | 4187,2 | 0,000 | 0,011 | 1,01 |
| LBM + greedy | 90/90 | 89/90 | 14,32 | 4656,6 | 0,000 | 0,011 | 1,02 |

O LBM ajustado resolveu 89/90 pares com as pistas originais e o LTN resolveu 75/90. O `greedy` testa cada candidata com uma nova inferência, usa a mesma semente na rodada e reaproveita a melhor execução. A comparação das heurísticas em [A2 e A4](docs/ANALISE.md#33-análise-de-instâncias-inconsistentes) usa o mínimo exato obtido por enumeração independente.

### Validação em outras entradas

Com os mesmos parâmetros e 30 novos tabuleiros gerados pela semente 777, o LBM resolveu **88/90** tentativas e o LTN, **75/90**. A bateria utiliza somente os métodos diretos e tem [resultados separados](results/validacao_777/summary_all.csv). O comando `python -m sudoku.validation` regenera as entradas e confere se alguma coincide com os conjuntos anteriores.

## Reprodução dos resultados

Os CSVs e rastros já acompanham o projeto. A sequência completa abaixo regenera os dados nos mesmos caminhos. Ela usa a semente 2026 para gerar a base, as sementes 0, 1 e 2 para todos os métodos e uma thread do PyTorch. Os tempos dependem da máquina. O texto do relatório apresenta as medições arquivadas.

```bash
python -m sudoku.generate_benchmark
python -m sudoku.experiments --benchmark data/benchmark.csv --out results/results.csv --seeds 0 1 2 --repeat-repairs
python -m sudoku.experiments --benchmark data/sample_boards.csv --out results/samples/results.csv --seeds 0 1 2 --repeat-repairs
python -m sudoku.analyze_results
python -m sudoku.ablation
python -m sudoku.validation
python -m sudoku.trace_cases
python -m sudoku_9x9.demo --full --out results/bonus_9x9.csv
python -m sudoku.propagation
```

O LTN usa até 180 atualizações de Adam, taxa 0,08 e peso 10 para as pistas. O LBM mantém os bits das pistas fixos e usa energia com peso 10 e até três cadeias de 20.000 propostas, com temperatura de 5 a 2. O reparo permite retirar até três pistas, uma por rodada. A validação completa espera as duas baterias com oito métodos e três sementes. Para testar parâmetros diferentes, use outro caminho de saída. As formas curtas `ltn+maxsat` e `lbm+maxsat` do roteiro da disciplina selecionam `degree`. Para especificar outra heurística, use, por exemplo, `ltn+maxsat:greedy`.

| Dados | Conteúdo |
| --- | --- |
| [Resultados](results/results.csv) e [resumo](results/summary_all.csv) | 720 execuções e médias por dificuldade |
| [Pares](results/paired_all.csv), [estabilidade](results/stability.csv) e [concordância](results/agreement.csv) | Comparação direta por ID e semente |
| [Semente 0](results/summary.csv) e [pares da semente 0](results/paired.csv) | Recorte com 30 tabuleiros |
| [Estado bruto](results/lbm_raw_rules.csv) e [ablação](results/lbm_ablation.csv) | Violações por família e quatro configurações do LBM |
| [Exemplos do professor](results/samples/results.csv) e [auditoria](results/samples/exact_audit.csv) | 144 execuções, número de soluções e relaxamento mínimo |
| [Validação com semente 777](results/validacao_777/results.csv) e [pares](results/validacao_777/paired_all.csv) | 180 execuções diretas em 30 outras grades |
| [Rastros](results/traces/) | Cinco arquivos JSON compactados e geração a partir da grade vazia |
| [Bônus 9×9](results/bonus_9x9.csv) e [propagação](results/propagation.json) | 24 execuções diretas e deduções simbólicas separadas |

Os IDs e os índices das cláusulas começam em zero. As coordenadas da grade começam em um. Em `results.csv`, `n_viol` conta conflitos ativos, `original_n_viol` inclui as pistas iniciais e `raw_lbm_viol` mede o estado booleano anterior à decodificação nas execuções diretas. Ao ler `raw_bits`, preserve os zeros iniciais com `dtype={"raw_bits": str}`.

## Uso de IA

O ChatGPT (OpenAI) apoiou a implementação, a revisão do código, a elaboração de testes, a análise e a redação. O escopo do uso está registrado em [Referências consultadas](docs/ANALISE.md#5-referências-consultadas). Os resultados experimentais estão disponíveis nos CSVs.

## Relatório

O [fonte LaTeX](docs/relatorio/relatorio.tex) e os estilos SBC estão em `docs/relatorio/`. Para atualizar o PDF da raiz, execute na raiz do repositório com uma instalação do TeX Live que inclua os pacotes usados no fonte.

```bash
cd docs/relatorio
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
python -c "from shutil import copyfile; copyfile('relatorio.pdf', '../../relatorio.pdf')"
```
