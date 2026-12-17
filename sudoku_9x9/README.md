# Sudoku 9×9

A extensão tem 729 variáveis, blocos 3×3 e 11.988 cláusulas estruturais. Cada pista acrescenta uma unitária. Os módulos locais implementam a KB, a LTN e a LBM. O módulo de reparo chama o mesmo laço da versão 4×4 com a KB 9×9, para manter os critérios de seleção e de custo iguais.

## Executar a partir da raiz do repositório

```bash
python -m sudoku_9x9.demo
python -m sudoku_9x9.demo --full --out results/bonus_9x9.csv
python -m unittest tests.test_sudoku_9x9 -v
```

A demonstração curta remove 20 valores e compara as saídas com a KB. Em seguida altera uma pista da grade completa e aciona o reparo `degree` com LTN. A pista 2 de (1,1) é retirada, a grade recupera o 1 e o verificador registra zero violações ativas e uma original.

O ensaio completo usa quatro entradas definidas em [demo.py](demo.py). Nas três primeiras, uma permutação de posições gerada com a semente 2026 determina quais valores ficam ocultos. Cada máscara contém todas as posições da anterior. A quarta entrada é uma grade clássica com 30 pistas. Para cada método, foram usadas as sementes 0, 1 e 2. Os limites são 180 atualizações Adam e até três cadeias de 20.000 propostas.

| Vazias | Pistas | Êxitos LTN | Êxitos LBM | Violações finais LTN por semente | Violações finais LBM por semente |
| --- | --- | --- | --- | --- | --- |
| 1 | 80 | 3/3 | 3/3 | 0, 0, 0 | 0, 0, 0 |
| 20 | 61 | 2/3 | 3/3 | 0, 0, 6 | 0, 0, 0 |
| 40 | 41 | 1/3 | 0/3 | 0, 18, 10 | 4, 26, 14 |
| 51 | 30 | 0/3 | 0/3 | 24, 14, 12 | 24, 18, 34 |

A taxa de sucesso refere-se à grade decodificada. Em [bonus_9x9.csv](../results/bonus_9x9.csv), a coluna `raw_lbm_viol` permite comparar os conflitos brutos com os finais. Por exemplo, na grade clássica com semente 0, a LBM passou de 16 conflitos nos bits a 24 na grade.

Em uma avaliação separada, `python -m sudoku.propagation` deduziu a solução da grade clássica e deixou dez posições abertas na máscara de 40 vazias. As deduções não alimentam os métodos diretos. Quatro entradas e três sementes por entrada permitem verificar o funcionamento e os limites deste ensaio, sem garantir desempenho em outras grades.

## Uso direto

```python
from sudoku_9x9.demo import cases
from sudoku_9x9.kb import build_kb
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine
from sudoku_9x9.ltn_solver import solve
from sudoku_9x9.maxsat_repair import count_violations

puzzle = dict(cases())["mask_20"]
kb = build_kb(puzzle)
ltn = solve(puzzle, max_iter=180, seed=0)
lbm = LogicalBoltzmannMachine(kb).solve(puzzle, seed=0)
for result in (ltn, lbm):
    print(count_violations(result["board"], kb), result["board"])
```
