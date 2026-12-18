# Sudoku 4×4 e 9×9 com LTN, LBM e MaxSAT

**Fundamentos de IA · Instituto de Computação · Universidade Federal do Amazonas · 2026**

Professor Edjard Mota

[Relatório em português](relatorio.pdf) · [Paper in English](paper.pdf) · [Análise e rastros](docs/ANALISE.md) · [Enunciado](ENUNCIADO.pdf) · [Experimentos](experiments/README.md)

Estudamos quanto a propagação unitária (PU) reduz o trabalho necessário para resolver um Sudoku. O LTN usa otimização por gradiente. O LBM amostra estados segundo uma função de energia. Também avaliamos a busca booleana DPLL e o reparo heurístico MaxSAT.

## Resultados com e sem propagação

Cada acerto preserva todas as pistas originais. As duas condições usam as mesmas grades, sementes e limites por método, sem reparo.

| Sudoku | Grades | Método | Sem PU | Com PU | Ganho líquido |
| --- | ---: | --- | ---: | ---: | ---: |
| 4×4 | 30 | LTN | 75/90 | 85/90 | +10 |
| 4×4 | 30 | LBM | 89/90 | 90/90 | +1 |
| 9×9 | 34 | LTN | 47/102 | 64/102 | +17 |
| 9×9 | 34 | LBM | 39/102 | 74/102 | +35 |

A PU completou 17 das 34 grades 9×9. Nas outras 17, o LBM passou de 0 para 23 acertos em 51 tentativas. Com 60 casas vazias, nem o LTN nem o LBM resolveram qualquer uma das cinco grades dentro dos limites testados. O DPLL com PU resolveu todas. O conjunto contém 33 máscaras de uma única solução e uma grade clássica independente.

Na busca 4×4, a versão básica fez 7.472 tentativas de ramificação. Fixar de saída os bits das pistas reduziu o total a 2.053. Propagar a cada nó reduziu o total a 17. Essa contagem mede decisões de busca, sem incluir o custo de examinar cláusulas.

[Comparação detalhada](docs/ANALISE.md#6-estratégias-extensão-e-conclusão) · [Estratégias de raciocínio](docs/estrategias_raciocinio.md) · [Extensão 9×9](sudoku_9x9/README.md) · [Registros dos artigos](results/article/)

## Autoria

| Integrante | Seções da análise |
| --- | --- |
| Fernando Naum Santos Batista | 5 e 6. Referências, estratégias, extensão e conclusão |
| Gabriel Lucas Araújo Matos | 3. Comparação e discussão |
| Gilson Almeida Martins Filho | 2 e 4. Protocolo, resultados e rastros |
| Guilherme Paiva Orlando | 2 e 3. Protocolo, resultados, comparação e discussão |
| Luis Felipe Ferreira Cavalcante | 1. Modelagem |
| Yuri Garcia e Silva | 4. Rastros de resolução |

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

## Conferência dos artigos

Execute a partir da raiz, com as dependências instaladas.

```bash
python -m experiments check
```

O comando valida as 768 saídas gravadas contra as pistas originais, refaz 210 buscas e verifica a multiplicidade de soluções das 64 grades. Também calcula as tabelas e a figura dos dois artigos. O procedimento não modifica os registros publicados.

Para repetir a inferência nas duas dimensões e medir o tempo em sua máquina, use o comando abaixo. Ele grava os cinco CSVs em `out/article/` e os verifica. Uma nova execução nesse mesmo local substitui apenas os resultados locais.

```bash
python -m experiments run
```

O [guia dos experimentos](experiments/README.md) explica a diferença entre os dois protocolos, as condições de busca e as colunas de cada CSV. A [seção 3.1](docs/ANALISE.md#pares) apresenta as cinco comparações solicitadas no enunciado.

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

## Experimento original de reparo 4×4 sem PU

Esta tabela usa os [registros do experimento de reparo](results/results.csv). O artigo usa uma nova cronometragem em [time4.csv](results/article/time4.csv), que intercala as condições com e sem PU. Compare tempos somente dentro da mesma bateria. Cada linha reúne 30 tabuleiros e três sementes. **Original** conta soluções que preservam todas as pistas recebidas. **Ativa** considera as pistas remanescentes. As médias incluem as falhas. Os tempos estão em milissegundos. Uma iteração corresponde a uma atualização de Adam ou a uma proposta de Metropolis. As chamadas e iterações do `greedy` incluem as avaliações descartadas.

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

## Reprodução dos resultados da disciplina

Os CSVs e rastros já acompanham o projeto. A sequência abaixo sobrescreve os dados da disciplina nos mesmos caminhos. Para preservar os arquivos publicados, execute em outra cópia do projeto. O gerador usa a semente 2026 para a base. Os métodos usam as sementes 0, 1 e 2 e uma thread do PyTorch. Os tempos dependem da máquina. Os arquivos em `results/article/` ficam separados desta sequência.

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

O ChatGPT (OpenAI) apoiou a implementação, a revisão do código, a elaboração de testes, a análise, a redação e a tradução. O escopo do uso está registrado em [Referências consultadas](docs/ANALISE.md#5-referências-consultadas). Os resultados experimentais estão disponíveis nos CSVs.

## Artigos em LaTeX

O [relatório](docs/relatorio/relatorio.tex) e o [paper](docs/relatorio/paper.tex) usam os mesmos estilos SBC. Os gráficos são vetoriais e estão no próprio LaTeX. Para recompilar, use uma instalação do TeX Live com pdfLaTeX, Babel em português brasileiro e inglês, TikZ, microtype, titlesec, booktabs e as fontes Times. Execute estes comandos a partir da raiz. Cada arquivo requer duas passagens para resolver as referências internas.

```bash
cd docs/relatorio
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
python -c "from shutil import copyfile; copyfile('relatorio.pdf', '../../relatorio.pdf'); copyfile('paper.pdf', '../../paper.pdf')"
cd ../..
```

Os dois PDFs de entrega ficam na raiz. O Git ignora os arquivos auxiliares da compilação e os PDFs intermediários.
