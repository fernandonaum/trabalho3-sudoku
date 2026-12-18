# Experimentos de propagação unitária

[Relatório](../relatorio.pdf) · [Paper](../paper.pdf) · [Análise](../docs/ANALISE.md) · [Resultados publicados](../results/article/)

## Execução

Execute os comandos na raiz do repositório, na pasta de `requirements.txt`. O ambiente usado nas medições foi Linux x86-64 com AMD EPYC 9V74, Python 3.12.16, PyTorch 2.15.0 para CPU, NumPy 2.3.5 e pandas 2.2.3. Os limites mínimos no arquivo de dependências permitem outras versões. Diferenças de versão, máquina e carga podem afetar trajetórias numéricas e tempos.

| Comando | O que faz | Onde grava |
| --- | --- | --- |
| `python -m unittest discover -s tests -v` | Executa os 22 testes dos módulos da disciplina | Terminal |
| `python -m experiments check` | Recalcula as métricas a partir dos CSVs, revalida cada grade, refaz a busca e a auditoria de unicidade | Terminal e arquivos temporários |
| `python -m experiments run` | Repete os ensaios pareados e a cronometragem, depois verifica os novos dados | `out/article/`, ignorado pelo Git |

O comando `check` usa os registros publicados. O comando `run` leva alguns minutos em CPU e substitui os arquivos de uma repetição local anterior. Ambas usam os dados da disciplina para as comparações com reparo e a validação adicional. Para refazer também esses ensaios, consulte a [sequência da disciplina](../README.md#reprodução-dos-resultados-da-disciplina). O programa informa divergências de resultados com relação aos artigos. Os tempos são calculados das medições disponíveis em cada execução.

## Como conferir cada afirmação

| Parte dos artigos | Fonte | Conferência |
| --- | --- | --- |
| Tabela 1 | [dpll.csv](../results/article/dpll.csv) | Some `decisions` por conjunto e condição. Nas grades 9×9, separe a clássica das 33 máscaras. |
| Tabela 2, acertos e passos | [pairs4.csv](../results/article/pairs4.csv) | Agrupe por `method`, `pu` e nível. Os IDs de cada nível formam intervalos de dez, a partir de zero. |
| Tabela 2, distâncias | [paired_all.csv](../results/paired_all.csv) | Use `different_cells` na ordem das sementes 0, 1 e 2. A grade B23, por exemplo, fica na linha 20–29 e na coluna 3. |
| Seção 4, tempos | [time4.csv](../results/article/time4.csv) | Combine com os pares 4×4 pela chave conjunta de ID, método, semente e condição. A Tabela 2 inclui todas as tentativas. A comparação de velocidade da seção 4.2 usa os 75 acertos conjuntos sem PU. |
| Tabela 3 | [Reparo](../results/results.csv) e [pares](../results/article/pairs4.csv) | Compare `solved` e `solved_original`. A coluna com PU usa os pares pré-processados sem reparo. |
| Tabela 4 e Figura 1 | [pairs9.csv](../results/article/pairs9.csv) e [dpll.csv](../results/article/dpll.csv) | Selecione os 30 IDs com sublinhado. Conte uma vez cada grade para a dedução. Para as taxas, conte três sementes por grade, método e condição. |
| Discussão | [multiplicity.csv](../results/article/multiplicity.csv) | Confira as soluções testemunhas e separe os acertos das grades completas e incompletas após a PU. |

## Protocolo e campos

**Entradas.** [puzzles.py](puzzles.py) lê os dados 4×4 e as quatro entradas de [demo.py](../sudoku_9x9/demo.py). Para as outras 30 entradas 9×9, um novo gerador de Python com semente 2026 sorteia uma permutação das 81 posições por grade. Ele remove um prefixo do tamanho desejado, com cinco grades por nível de 10 a 60 casas vazias. A permutação inicial da primeira máscara reaproveita a ordem das três referências aninhadas, com outro número de casas removidas.

**Busca.** [exact.py](exact.py) compara três condições em 70 entradas. O campo `up` vale 0 na busca básica, 2 quando todos os bits das casas dadas são fixados antes da busca e 1 na versão que propaga em cada nó. Cada tentativa de atribuir verdadeiro ou falso conta uma decisão. O campo `nodes` conta pontos de ramificação. `status=cap` indica o limite de 20.000 decisões sem veredito. A ordem das cláusulas na pilha do DPLL pode diferir da ordem dos certificados em [propagation.json](../results/propagation.json).

**Inferência.** [paired.py](paired.py) executa cada método com e sem PU para as sementes 0, 1 e 2. Nas colunas de grade, as barras separam linhas e zero significa casa vazia. `original` guarda a entrada e `propagated` registra o ponto fixo mesmo na condição de controle. `pu=1` indica que os dígitos deduzidos foram fornecidos ao método. `closed=1` indica que a PU já preencheu toda a grade. `added` conta os dígitos adicionais. `ok` e `violations` usam a grade final `answer` e as regras originais. `steps` conta atualizações de Adam ou propostas de Metropolis.

**Medição.** [timing.py](timing.py) repete as 360 execuções 4×4 em ordem embaralhada com semente 2026 após aquecimento, com uma thread do PyTorch. O intervalo inclui a PU quando aplicada e a chamada de inferência com suas verificações internas. A conferência posterior da grade e do total de passos fica fora da janela. Os tempos da bateria anterior, usados nas seções 2 e 3 da análise, estão em segundos no arquivo `results/results.csv`. Os tempos dos artigos estão em milissegundos em `time4.csv`.

**Multiplicidade.** [multiplicity.py](multiplicity.py) faz uma busca independente por casas, priorizando o menor número de candidatos. O valor 2 em `solutions_capped_at_2` indica pelo menos duas soluções. A busca termina ao obter a segunda ou esgotar as alternativas. Os exemplos A0 a A5 também são confrontados com as 288 soluções estruturais 4×4. A auditoria não fornece respostas aos métodos de inferência.

**Escopo.** Os 768 registros combinam 64 grades, três sementes, dois métodos e duas condições. As 360 medições de tempo repetem o conjunto 4×4. Os controles diretos se sobrepõem às execuções da disciplina. Somar os arquivos como se cada linha fosse uma nova grade independente inflaria a amostra.

## Quick verification in English

From the repository root, install the dependencies with `python -m pip install -r requirements.txt`. Run `python -m experiments check` to verify the archived outputs, repeat the symbolic searches and reconstruct the article metrics. Run `python -m experiments run` to repeat all paired trials and remeasure the 4×4 timings in `out/article/`. The archived inputs and outputs remain unchanged. The four reference puzzles are included in the 34-puzzle totals but excluded from the 30-puzzle sweep. The field `pu` denotes preprocessing. The field `closed` records whether propagation alone filled the puzzle. All success counts use the original clues unless an active constraint set is explicitly identified.
