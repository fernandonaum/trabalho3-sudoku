# Análise experimental do Sudoku 4×4

**Equipe 5 · Fundamentos de IA · IComp/UFAM · 2026**  
Professor Edjard Mota  
[Repositório da equipe](https://github.com/ultrasomi/trabalho3-sudoku) · [Enunciado](../ENUNCIADO.pdf) · [Relatório SBC](../relatorio.pdf) · [Dados das execuções](../results/results.csv)

| Seção | Autoria |
| --- | --- |
| 1. Modelagem | Luis Felipe Ferreira Cavalcante |
| 2. Protocolo e resultados | Guilherme Paiva Orlando e Gilson Almeida Martins Filho |
| 3. Comparação e discussão | Guilherme Paiva Orlando e Gabriel Lucas Araújo Matos |
| 4. Rastros de resolução | Yuri Garcia e Silva e Gilson Almeida Martins Filho |
| 5. Referências consultadas e 6. Estratégias, extensão e conclusão | Fernando Naum Santos Batista |

## 1. Modelagem

Uma grade completa pode respeitar todas as linhas, colunas e blocos e mesmo assim ser uma resposta errada para a instância recebida. Basta que tenha trocado uma das pistas. Esse problema aparece no tabuleiro 24 da base experimental. Com a semente 0, o LBM falhou em duas colunas. Depois do reparo, devolveu uma grade estruturalmente correta, mas com outro valor em uma posição dada. Usamos esse caso para distinguir duas perguntas ao longo do trabalho. O método conseguiu preencher a grade que recebeu? Se a entrada era inconsistente, quantas pistas foi preciso abandonar para restaurar a consistência?

### 1.1 Uma base comum de conhecimento

Seguimos o enunciado de Mota (2026) e a discussão de raciocínio neurossimbólico de Tran, Mota e d’Avila Garcez (2026). A variável $x_{r,c,k}$ significa que a linha $r$ e a coluna $c$ contêm o número $k$. As três dimensões variam de 1 a 4, o que produz 64 variáveis. O valor zero na entrada indica informação ausente. O verificador aceita como solução apenas uma atribuição completa que satisfaça cada cláusula da base de conhecimento (KB) avaliada.

Para cada grupo de quatro proposições, uma disjunção exige pelo menos uma verdadeira. Seis cláusulas binárias negativas impedem que duas sejam verdadeiras ao mesmo tempo. R1 aplica essa construção aos quatro valores de uma célula. R2 fixa uma linha e um valor e varia a coluna. R3 fixa uma coluna e um valor e varia a linha. R4 percorre as quatro posições de um bloco 2×2 para cada valor. Cada família contém 16 grupos e 112 cláusulas. Preservamos as 448 ocorrências estruturais, inclusive quando uma exclusão aparece tanto na linha quanto no bloco, para manter o peso e a contagem definidos no enunciado. R5 acrescenta uma cláusula unitária para cada pista.

### 1.2 Diferenciação e amostragem

No LTN, a sigmoide de cada parâmetro real produz um grau de verdade $p$. Usamos operações diferenciáveis em PyTorch, com uma escolha de operadores fuzzy inspirada em Badreddine et al. (2022). O [material teórico](teoria.md) apresenta também as versões dos quantificadores por mínimo e máximo. A existência no grupo recebe o valor $1-\prod_j(1-p_j)$. A exclusão de um par recebe $1-p_i p_j$. Agregamos os pares pela média quadrática dos erros subtraída de um, com estabilização numérica, e multiplicamos o resultado pela existência. O mesmo tipo de agregação combina grupos e depois famílias. Adam minimiza $1-\mathrm{SatAgg}(R_1,\ldots,R_4)+10\sum_{\text{pistas}}(1-p_{r,c,k})^2$.

**Por que implementar R1 em PyTorch?** O modelo da disciplina apresenta `compute_R1` com quantificadores do pacote `ltn`. O domínio é pequeno e fixo. Podemos enumerar os quatro candidatos e os seis pares distintos de cada célula diretamente em um tensor, sem materializar variáveis lógicas auxiliares. Com isso, R1–R4 compartilham o operador `exactly_one` e a diferenciação automática do PyTorch. A forma de agrupar os valores é o que muda entre as quatro regras.

A assinatura de `compute_R1` aceita os argumentos do modelo. O domínio completo é construído dentro de `_grid`. Para R1, o teste percorre as 16 combinações booleanas de uma célula e confirma satisfação plena somente nas quatro com um único bit ativo. Outro teste compara o valor agregado e os gradientes das quatro funções com os da perda vetorizada usada no treinamento. Esses testes verificam a semântica discreta e a coerência interna da implementação. Operadores fuzzy diferentes podem produzir graus intermediários diferentes. O corretor `_grader.py` citado pelo modelo não acompanha o material fornecido, por isso a compatibilidade com ele permanece sem verificação.

O maior parâmetro de cada célula também maximiza sua sigmoide. Ao decodificar, restauramos as pistas ativas e verificamos a grade inteira. Guardamos a proposta com menos violações e usamos a menor perda para desempatar. Uma perda contínua menor pode coexistir com mais conflitos após a discretização. O rastro B23 permite observar esse efeito.

No LBM, a energia é $E(x)=10\sum_i\prod_{\ell\in C_i}(1-\mathrm{val}_x(\ell))$. Em bits, cada produto vale um exatamente se todos os literais daquela cláusula forem falsos. A energia coincide com dez vezes o número de violações. Cada movimento atualiza por máscaras de bits as contagens dos literais verdadeiros. Os testes comparam esse cálculo incremental ao exame direto das cláusulas.

A cadeia condiciona a busca às pistas vigentes. Todos os quatro bits de uma célula preenchida ficam fixos, inclusive os três zeros. Nas posições vazias, a inicialização escolhe um valor e inverte cada bit com probabilidade 0,05. Cada proposta sorteia uma célula livre e um bit. Em 75% das propostas, inverte também outro bit distinto da mesma célula. O movimento inverso tem a mesma probabilidade. O critério de Metropolis aceita reduções e empates e aceita aumentos com probabilidade $\exp(-\Delta E/\tau)$. A temperatura segue uma progressão geométrica. A projeção final usa o maior bit por célula e mantém as pistas. Medimos o estado booleano bruto e a grade projetada separadamente.

### 1.3 O que o reparo pode mudar

O laço inspirado em MaxSAT mantém R1–R4 rígidas. Entre as cláusulas falsas da proposta, identifica as células que ainda são pistas. Uma candidata pode participar, por exemplo, da disjunção que exige um número ausente em uma linha. Sua presença nessa cláusula indica que mudar a célula pode ajudar. Isso não prova que a pista esteja errada. Se não houver candidata, a busca informa `sem_pista_candidata`. Se o orçamento terminar com conflitos, a saída continua registrada como falha.

A cada rodada, o algoritmo retira uma pista, reconstrói R5 e executa o método de origem com a semente inicial acrescida do número de pistas retiradas. Isso libera a célula correspondente no LBM. O limite é de três retiradas. A KB ativa é a base restante. A KB original conserva todas as pistas desde o início. Em cada término, o verificador calcula os dois resultados.

## 2. Protocolo e resultados

O arquivo [benchmark.csv](../data/benchmark.csv) contém 30 instâncias distintas e consistentes. Foram geradas com semente 2026, ocultando valores de grades válidas. A contagem de pistas define três níveis operacionais com dez instâncias cada. Há 9 a 11 pistas no fácil, 6 a 8 no médio e 4 ou 5 no difícil. A enumeração independente das 288 grades 4×4 encontrou 18 instâncias com solução única e 12 com várias. Todas as grades fáceis têm solução única. As médias admitem de uma a três soluções e as difíceis, de uma a seis. Uma entrada com menos pistas pode admitir mais saídas corretas. O rótulo de dificuldade mede apenas a quantidade de informação inicial.

Combinamos os dois métodos diretos e os seis métodos com reparo com as sementes 0, 1 e 2. São 720 execuções principais e 90 pares para a comparação direta. A semente numérica de cada par é a mesma, embora PyTorch e NumPy gerem sequências distintas. Os seis exemplos do professor receberam o mesmo protocolo em uma bateria separada de 144 execuções. Nenhum método recebe respostas da enumeração ou da propagação unitária. Os dados de auditoria só entram na análise.

O LTN dispõe de 180 atualizações de Adam, com taxa 0,08. O LBM realiza até três cadeias de 20.000 propostas, com temperatura de 5 a 2. A primeira grade válida encerra o LTN. A energia zero encerra o LBM. A aferição usa `perf_counter`, em CPU, após aquecimento e com uma thread do PyTorch. A duração inclui as chamadas de avaliação do `greedy`. O limite de 120 segundos por execução não foi atingido. O [ambiente](../results/environment.txt) e as [instruções](../README.md) permitem repetir a bateria.

Nas tabelas, **Ativa** e **Original** contam êxitos nas respectivas bases. As demais colunas são médias sobre sucessos e falhas. O tempo está em milissegundos. Uma iteração equivale a uma atualização de Adam ou a uma proposta de Metropolis. As iterações incluem tentativas descartadas. Violações referem-se à grade decodificada na KB ativa. Reparos contam pistas removidas, e chamadas contam todas as invocações do método de inferência. Cada nível contém 30 execuções por método, em dez tabuleiros.

### 2.1 Nível fácil

| Método | Ativa | Original | ms | Iterações | Violações | Reparos | Chamadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LTN | 30/30 | 30/30 | 15,29 | 8,9 | 0,000 | 0,000 | 1,00 |
| LBM | 30/30 | 30/30 | 3,07 | 613,2 | 0,000 | 0,000 | 1,00 |
| LTN + degree | 30/30 | 30/30 | 16,17 | 8,9 | 0,000 | 0,000 | 1,00 |
| LTN + random | 30/30 | 30/30 | 16,04 | 8,9 | 0,000 | 0,000 | 1,00 |
| LTN + greedy | 30/30 | 30/30 | 15,86 | 8,9 | 0,000 | 0,000 | 1,00 |
| LBM + degree | 30/30 | 30/30 | 3,98 | 613,2 | 0,000 | 0,000 | 1,00 |
| LBM + random | 30/30 | 30/30 | 3,69 | 613,2 | 0,000 | 0,000 | 1,00 |
| LBM + greedy | 30/30 | 30/30 | 7,71 | 613,2 | 0,000 | 0,000 | 1,00 |

Todos os métodos diretos resolveram todas as instâncias. Nenhuma heurística chegou a selecionar uma pista. A variação de tempo entre as linhas com reparo inclui o custo de verificação e oscilações de medição. Seria incorreto associá-la a decisões de seleção que não ocorreram.

### 2.2 Nível médio

| Método | Ativa | Original | ms | Iterações | Violações | Reparos | Chamadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LTN | 27/30 | 27/30 | 57,26 | 35,6 | 0,467 | 0,000 | 1,00 |
| LBM | 30/30 | 30/30 | 12,29 | 4483,7 | 0,000 | 0,000 | 1,00 |
| LTN + degree | 29/30 | 29/30 | 98,37 | 60,9 | 0,133 | 0,200 | 1,20 |
| LTN + random | 29/30 | 28/30 | 120,99 | 75,1 | 0,133 | 0,267 | 1,27 |
| LTN + greedy | 30/30 | 30/30 | 112,92 | 69,3 | 0,000 | 0,133 | 1,33 |
| LBM + degree | 30/30 | 30/30 | 16,99 | 4483,7 | 0,000 | 0,000 | 1,00 |
| LBM + random | 30/30 | 30/30 | 12,32 | 4483,7 | 0,000 | 0,000 | 1,00 |
| LBM + greedy | 30/30 | 30/30 | 12,23 | 4483,7 | 0,000 | 0,000 | 1,00 |

O LTN falhou em B10 e B13 com semente 1 e em B18 com semente 2. O `greedy` recuperou os três casos respeitando as pistas originais. O LBM acertou todos os pares desse nível.

### 2.3 Nível difícil

| Método | Ativa | Original | ms | Iterações | Violações | Reparos | Chamadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LTN | 18/30 | 18/30 | 139,73 | 87,3 | 2,333 | 0,000 | 1,00 |
| LBM | 29/30 | 29/30 | 18,17 | 6775,1 | 0,133 | 0,000 | 1,00 |
| LTN + degree | 28/30 | 23/30 | 252,24 | 158,3 | 0,400 | 0,633 | 1,63 |
| LTN + random | 27/30 | 20/30 | 244,26 | 152,7 | 0,533 | 0,600 | 1,60 |
| LTN + greedy | 30/30 | 22/30 | 298,20 | 187,0 | 0,000 | 0,500 | 2,00 |
| LBM + degree | 30/30 | 29/30 | 22,11 | 8183,1 | 0,000 | 0,033 | 1,03 |
| LBM + random | 30/30 | 29/30 | 27,74 | 7464,8 | 0,000 | 0,033 | 1,03 |
| LBM + greedy | 30/30 | 29/30 | 23,02 | 8872,8 | 0,000 | 0,033 | 1,07 |

O LBM acertou 29 de 30 tentativas e o LTN acertou 18. Com `degree`, o LTN chegou a 23 soluções originais. Com `greedy`, obteve 30 soluções ativas e 22 originais. Portanto, o método que completou mais grades relaxadas perdeu uma solução original em relação ao `degree` neste nível.

### 2.4 Comparação das heurísticas

O `degree` escolhe a pista presente em mais cláusulas falsas, com desempate por linha e coluna. O `random` sorteia uniformemente entre as pistas elegíveis, sem repetir uma célula em razão de seu grau. O `greedy` testa a retirada de cada candidata em uma cópia independente e executa o solver sobre a nova KB. A proposta vencedora minimiza, em ordem, violações ativas, violações originais e coordenadas. Todas as candidatas de uma rodada usam a mesma semente. O algoritmo reutiliza o resultado vencedor, sem uma segunda chamada que poderia mudar a decisão.

As heurísticas seguem as adaptações propostas por Mota (2026). A contagem de conflitos do `degree` relaciona a ordenação de variáveis em problemas de restrições (Dechter, 2003) ao tratamento de restrições violadas na busca local (Morris, 1993). O sorteio de `random` explora a diversificação estudada por Selman, Kautz e Cohen (1994). O `greedy` avalia o efeito de uma mudança sobre as cláusulas, ideia também presente na busca local para MaxSAT de Cai e Lei (2020). Aqui, cada mudança consiste em retirar uma pista e resolver novamente. O procedimento não reproduz integralmente o método Breakout ou o SATLike.

Há uma razão matemática para exigir a reinferência. Se apenas apagarmos a célula $c$ de uma grade completa e contarmos as cláusulas definitivamente falsas, cada cláusula falsa que menciona $c$ passa a conter um valor desconhecido. As demais cláusulas falsas continuam falsas. Nenhuma cláusula satisfeita passa a ser definitivamente falsa. Assim, o total se torna $V-d(c)$, em que $d(c)$ conta as cláusulas falsas incidentes em $c$. Com uma retirada por rodada e o mesmo desempate, minimizar esse valor é exatamente maximizar o grau. A reinferência permite que outras células mudem e rompe a equivalência.

Na primeira retirada dos 15 casos em que o LTN falhou, `degree` e `greedy` fizeram escolhas diferentes em sete. O caso B29, detalhado na seção 4, mostra as duas pontuações. No agregado, ambos chegaram a 82 soluções originais. O `greedy` precisou de 19 retiradas e 130 chamadas, contra 25 retiradas e 115 chamadas do `degree`. Retirar menos pistas custou mais inferências. O `random` obteve 78 soluções originais. O reparo trouxe o maior ganho ao LTN. No LBM, a única falha foi convertida em solução da base relaxada, sem aumentar o número de sucessos originais.

**Agregado das três sementes**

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

**Recorte da semente 0**

| Método | Ativa | Original | ms | Iterações | Violações | Reparos | Chamadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LTN | 25/30 | 25/30 | 72,10 | 44,4 | 0,933 | 0,000 | 1,00 |
| LBM | 29/30 | 29/30 | 14,58 | 5100,0 | 0,133 | 0,000 | 1,00 |
| LTN + degree | 28/30 | 26/30 | 146,63 | 91,1 | 0,400 | 0,333 | 1,33 |
| LTN + random | 27/30 | 25/30 | 152,26 | 94,6 | 0,533 | 0,333 | 1,33 |
| LTN + greedy | 30/30 | 25/30 | 173,35 | 109,0 | 0,000 | 0,233 | 1,50 |
| LBM + degree | 30/30 | 29/30 | 18,30 | 6508,0 | 0,000 | 0,033 | 1,03 |
| LBM + random | 30/30 | 29/30 | 19,82 | 5789,7 | 0,000 | 0,033 | 1,03 |
| LBM + greedy | 30/30 | 29/30 | 23,10 | 7197,7 | 0,000 | 0,033 | 1,07 |

### 2.5 O efeito da configuração do LBM

Repetimos os mesmos 90 pares por configuração. A [ablação](../results/lbm_ablation.csv) usa três controles e reaproveita as 90 execuções diretas da configuração final. A primeira linha reproduz o regime com propostas livres. A segunda restringe a busca às células vazias, passando a sortear célula e bit separadamente. A terceira muda o resfriamento. A quarta amplia o orçamento. A temperatura inicial é 5 em todas as linhas.

| Pistas durante a busca | Temperatura final | Cadeias × propostas | Válidas | Propostas médias |
| --- | --- | --- | --- | --- |
| Livres | 0,05 | 2 × 4.000 | 35/90 | 5.991,0 |
| Fixas | 0,05 | 2 × 4.000 | 57/90 | 3.905,4 |
| Fixas | 2 | 2 × 4.000 | 69/90 | 2.897,1 |
| Fixas | 2 | 3 × 20.000 | 89/90 | 3.957,3 |

Uma proposta que cria uma violação adicional custa dez unidades de energia. A aceitação no último passo vale $e^{-200}$ com temperatura 0,05 e $e^{-5}$ com temperatura 2. A segunda ainda permite sair de certos mínimos locais. O aumento do orçamento também muda a velocidade de resfriamento por proposta. A passagem de 69 a 89 acertos reúne a mudança no comprimento das cadeias e na quantidade de tentativas. Os efeitos individuais desses dois fatores não foram isolados. A parada antecipada explica por que o orçamento máximo de 60.000 propostas resulta em uma média menor que 4.000.

## 3. Comparação e discussão

### 3.1 Comparação direta LTN × LBM

#### 1. Os métodos chegaram à mesma solução?

A tabela traz a distância de Hamming entre as grades, de 0 a 16 células, seguida pela validade **LTN/LBM** entre parênteses. S indica que a grade satisfaz a KB original e N indica falha. Todos os pares usam o mesmo ID de tabuleiro e a mesma semente. As grades e os tempos estão no [arquivo pareado](../results/paired_all.csv).

| ID | Nível | Semente 0 | Semente 1 | Semente 2 |
| --- | --- | --- | --- | --- |
| 0 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 1 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 2 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 3 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 4 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 5 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 6 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 7 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 8 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 9 | Fácil | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 10 | Médio | 0 (S/S) | 6 (N/S) | 0 (S/S) |
| 11 | Médio | 4 (S/S) | 0 (S/S) | 4 (S/S) |
| 12 | Médio | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 13 | Médio | 0 (S/S) | 6 (N/S) | 0 (S/S) |
| 14 | Médio | 7 (S/S) | 0 (S/S) | 4 (S/S) |
| 15 | Médio | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 16 | Médio | 0 (S/S) | 4 (S/S) | 4 (S/S) |
| 17 | Médio | 0 (S/S) | 4 (S/S) | 4 (S/S) |
| 18 | Médio | 0 (S/S) | 0 (S/S) | 2 (N/S) |
| 19 | Médio | 0 (S/S) | 0 (S/S) | 0 (S/S) |
| 20 | Difícil | 4 (N/S) | 3 (N/S) | 0 (S/S) |
| 21 | Difícil | 4 (S/S) | 0 (S/S) | 0 (S/S) |
| 22 | Difícil | 0 (S/S) | 0 (S/S) | 9 (N/S) |
| 23 | Difícil | 7 (N/S) | 10 (N/S) | 4 (S/S) |
| 24 | Difícil | 11 (N/N) | 9 (N/S) | 4 (N/S) |
| 25 | Difícil | 8 (S/S) | 4 (S/S) | 0 (S/S) |
| 26 | Difícil | 0 (S/S) | 8 (S/S) | 7 (S/S) |
| 27 | Difícil | 2 (N/S) | 3 (N/S) | 0 (S/S) |
| 28 | Difícil | 4 (S/S) | 4 (S/S) | 8 (S/S) |
| 29 | Difícil | 2 (N/S) | 5 (N/S) | 4 (S/S) |

Houve 57 saídas idênticas em 90 pares, todas válidas. Entre os 75 pares de sucesso conjunto, 18 produziram soluções diferentes. Na semente 0, 20 pares coincidiram e cinco pares válidos divergiram, B11, B14, B21, B25 e B28. Em B11 o LTN devolveu `4213/1324/3142/2431` e o LBM devolveu `4231/1324/3142/2413`. As quatro diferenças ficam nas duas últimas colunas das linhas 1 e 4. A enumeração encontrou exatamente essas duas soluções.

#### 2. Qual convergiu primeiro?

Comparar a duração de uma falha com o tempo de um sucesso confundiria encerrar o orçamento com resolver o problema. A tabela separa todas as tentativas dos pares em que ambos acertaram. Os tempos médios estão em milissegundos. As duas últimas colunas contam vitórias de tempo apenas nesses pares de sucesso conjunto.

| Nível | Pares válidos | LTN geral | LBM geral | LTN no par | LBM no par | LTN primeiro | LBM primeiro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fácil | 30 | 15,29 | 3,07 | 15,29 | 3,07 | 0 | 30 |
| Médio | 27 | 57,26 | 12,29 | 32,25 | 13,09 | 5 | 22 |
| Difícil | 18 | 139,73 | 18,17 | 41,78 | 10,48 | 2 | 16 |
| Geral | 75 | 70,76 | 11,18 | 27,75 | 8,46 | 7 | 68 |

O LBM foi mais rápido em 68 dos 75 pares válidos, com menor média nas três dificuldades. Na semente 0, venceu 22 de 25 pares válidos. Restritas aos sucessos próprios de cada método, as médias gerais foram 27,75 ms e 16,71 atualizações para LTN, contra 9,50 ms e 3.327,65 propostas para LBM. Uma proposta modifica no máximo dois bits e aproveita contagens incrementais. Uma atualização do LTN diferencia as quatro famílias e verifica uma grade completa. As duas unidades de trabalho não são intercambiáveis.

#### 3. Quanto as soluções variam com a semente?

Para cada tabuleiro calculamos a variância amostral das três medidas de tempo e das três contagens residuais, com divisor dois. A tabela apresenta as médias dessas variâncias. As três últimas colunas contam tabuleiros. Cada nível tem dez tabuleiros e a linha geral reúne trinta.

| Método | Nível | Var. tempo (s²) | Var. violações | Saída mudou | Válidas distintas¹ | Êxito oscilou |
| --- | --- | --- | --- | --- | --- | --- |
| LTN | Fácil | 0,00005810 | 0,0000 | 0 | 0 | 0 |
| LTN | Médio | 0,00701610 | 2,2667 | 7 | 4 | 3 |
| LTN | Difícil | 0,01051280 | 6,5333 | 10 | 5 | 5 |
| LTN | Geral | 0,00586233 | 2,9333 | 17 | 9 | 8 |
| LBM | Fácil | 0,00000386 | 0,0000 | 0 | 0 | 0 |
| LBM | Médio | 0,00028517 | 0,0000 | 4 | 4 | 0 |
| LBM | Difícil | 0,00132119 | 0,5333 | 7 | 6 | 1 |
| LBM | Geral | 0,00053674 | 0,1778 | 11 | 10 | 1 |

¹ Tabuleiros com pelo menos duas soluções válidas diferentes. A coluna “Saída mudou” inclui também candidatos inválidos.

O LTN variou em 17 tabuleiros, mas só nove admitiram pelo menos duas respostas válidas observadas pelo método. No LBM, foram 11 e dez, respectivamente. O êxito oscilou em oito entradas do LTN e em apenas uma do LBM. B24 foi o único caso de oscilação do LBM e o único em que o LTN falhou nas três sementes. Os resultados por instância estão em [stability.csv](../results/stability.csv).

#### 4. Quando ambos resolvem, a qualidade é igual? As falhas coincidem?

A validação usa as mesmas 448 cláusulas estruturais e as mesmas pistas. Nos 75 sucessos conjuntos, ambos têm zero violações. A matriz usa o LTN nas linhas e o LBM nas colunas. Entre parênteses aparece o recorte da semente 0.

| LTN × LBM | LBM válido | LBM inválido | Total |
| --- | --- | --- | --- |
| LTN válido | 75 (25) | 0 (0) | 75 (25) |
| LTN inválido | 14 (4) | 1 (1) | 15 (5) |
| Total | 89 (29) | 1 (1) | 90 (30) |

A única falha simultânea foi B24 com semente 0. A grade tem solução única. O LBM a encontrou nas sementes 1 e 2. O fato de ambos falharem na semente inicial não constitui evidência de inconsistência.

#### 5. Quais regras são violadas?

Cada valor da tabela soma cláusulas falsas, sem contar duas vezes a mesma ocorrência dentro de uma execução. Uma coluna com um valor repetido e outro faltando pode violar ao mesmo tempo a exclusão e a existência.

| Estado, três sementes | R1 | R2 | R3 | R4 | R5 |
| --- | --- | --- | --- | --- | --- |
| LTN decodificado | 0 | 26 | 40 | 18 | 0 |
| LBM decodificado | 0 | 0 | 4 | 0 | 0 |
| LBM bruto | 0 | 0 | 4 | 0 | 0 |

No LTN, as colunas concentram 40 das 84 violações. A escolha local por `argmax` garante um único valor em cada célula, mas pode produzir máximos incompatíveis na mesma coluna. A restauração das pistas garante R5. O LBM já preserva R5 durante a amostragem. Na única falha, até o estado bruto respeitou R1, R2 e R4. Os quatro conflitos de coluna persistiram na decodificação. Com um só fracasso, não há base para atribuir ao LBM uma tendência geral a errar colunas.

### 3.2 Discussão geral

**6. Em que situações o LTN foi melhor?** No conjunto principal, o LTN terminou primeiro em sete pares de sucesso conjunto. Por exemplo, em B10 com semente 0, levou 21,39 ms, contra 61,59 ms do LBM. O gradiente pode alinhar as escolhas de várias células em poucas atualizações. Nesse conjunto não houve sucesso exclusivo do LTN.

**7. Em que situações o LBM foi melhor?** O LBM foi o único a resolver 14 pares do conjunto principal, 11 deles difíceis. A combinação de pistas fixas, temperatura final mais alta e múltiplas cadeias reduziu as falhas observadas. A ablação da seção 2.5 mostra o ganho por etapa.

**8. Qual heurística teve melhor desempenho?** No LTN, `greedy` zerou os conflitos ativos em 90 tentativas e `degree` em 87. Os dois preservaram a solução original em 82. Para quem prioriza o problema original, `degree` alcançou o mesmo total com 15 chamadas a menos. Com LBM, as três heurísticas empataram em validade.

**9. Qual método mais se beneficiou do reparo?** O LTN recuperou sete soluções originais com `degree` ou `greedy`. No LBM, a única falha virou sucesso apenas na base relaxada. A margem para melhora era menor porque o LBM direto já tinha 89 acertos.

**10. É possível gerar soluções sem pistas?** Sim. As três execuções iniciadas com sementes distintas produziram três grades válidas diferentes. A seção 3.4 apresenta as saídas e os custos.

**11. Quais são os limites?** A perda contínua do LTN pode diminuir sem eliminar conflitos na projeção. O LBM depende da trajetória e do resfriamento. O reparo pode alterar pistas corretas e não certifica custo mínimo. Para avaliar essa última limitação, comparamos o resultado das heurísticas a uma enumeração exata.

### 3.3 Análise de instâncias inconsistentes

Os exemplos de [sample_boards.csv](../data/sample_boards.csv) têm IDs A0 a A5, independentes dos IDs B0 a B29. A enumeração encontrou, nessa ordem, 1, 1, 0, 1, 0 e 2 completações. Para cada uma das 288 grades estruturais, contamos quantas pistas originais seriam desrespeitadas. O menor custo foi um tanto para A2 quanto para A4. Houve seis grades de custo mínimo para A2 e doze para A4. Essa auditoria estabelece uma referência exata de MaxSAT parcial com pesos unitários para as pistas.

Cada linha abaixo inclui duas entradas inconsistentes e três sementes. “Uma retirada” exige uma grade ativa válida e apenas uma pista removida. “Custo ótimo” exige validade estrutural e exatamente uma pista original desrespeitada. Uma pista retirada pode reaparecer com seu valor antigo, o que torna os critérios diferentes.

| Método | Ativa válida | Uma retirada | Custo ótimo | Total de retiradas | Chamadas |
| --- | --- | --- | --- | --- | --- |
| LTN + degree | 4/6 | 2/6 | 2/6 | 11 | 17 |
| LTN + random | 5/6 | 4/6 | 5/6 | 8 | 14 |
| LTN + greedy | 6/6 | 5/6 | 6/6 | 7 | 23 |
| LBM + degree | 6/6 | 6/6 | 6/6 | 6 | 12 |
| LBM + random | 6/6 | 6/6 | 6/6 | 6 | 12 |
| LBM + greedy | 6/6 | 6/6 | 6/6 | 6 | 19 |

Os dois métodos diretos falharam nas seis tentativas de cada um, como a inconsistência exige. Com LTN, o `greedy` foi o único a obter custo ótimo em todos os casos. Com LBM, as três heurísticas atingiram o ótimo, e a avaliação de candidatas acrescentou sete chamadas ao `greedy`. O desempenho observado em duas entradas não garante minimalidade em outras bases.

### 3.4 Geração a partir da grade vazia

A energia define uma distribuição de Boltzmann proporcional a $\exp(-E(x)/\tau)$ para temperatura fixa. Ao retirar todas as pistas, a cadeia continua tendo uma função que distingue grades estruturadas de atribuições arbitrárias. O LBM pode, portanto, gerar grades sem alvo fornecido. Usamos a energia lógica especificada no enunciado, sem treinar uma camada oculta de RBM. Com resfriamento e seleção do melhor estado, as frequências finais não estimam uma distribuição uniforme sobre as 288 soluções.

| Semente | Grade gerada | Propostas | Energia | Violações |
| --- | --- | --- | --- | --- |
| 0 | `4312/2143/1234/3421` | 500 | 0 | 0 |
| 1 | `3124/4231/1342/2413` | 2.501 | 0 | 0 |
| 2 | `4231/3142/2413/1324` | 27.930 | 0 | 0 |

### 3.5 Validação com novos tabuleiros

Para verificar se a vantagem observada dependia das entradas usadas no ajuste, mantivemos os parâmetros fixos e geramos [30 outras grades](../data/validacao_777/benchmark.csv) com a semente 777. Conferimos as 16 células de cada entrada. Nenhuma grade parcial coincide com uma das 30 do conjunto principal ou com uma das seis fornecidas pelo professor. Mantivemos dez instâncias por nível e as sementes de execução 0, 1 e 2. Cada método direto foi executado 90 vezes, sem reparo. Essas 180 medições estão separadas das 720 principais.

| Método | Fácil | Médio | Difícil | Total |
| --- | --- | --- | --- | --- |
| LTN | 28/30 | 26/30 | 21/30 | 75/90 (83,3%) |
| LBM | 30/30 | 30/30 | 28/30 | 88/90 (97,8%) |

Ambos resolveram 74 pares. Em 14, só o LBM resolveu. Em um, só o LTN resolveu, no ID 23 desta nova base com semente 1. Houve uma falha conjunta. A vantagem do LBM passou de 14 para 13 acertos em 90 pares. O resultado se repetiu em outras entradas do mesmo gerador. Ainda seria necessário estudar grades produzidas por outros processos para avaliar uma generalização mais ampla.

Os [resultados brutos](../results/validacao_777/results.csv), a [comparação por par](../results/validacao_777/paired_all.csv) e o [resumo por nível](../results/validacao_777/summary_all.csv) são reproduzidos com `python -m sudoku.validation`.

## 4. Rastros de resolução

Cada grupo de quatro algarismos representa uma linha, com zero para uma célula vazia. Os índices de tabuleiros, cláusulas, cadeias e rodadas começam em zero. Linhas e colunas começam em um. Cada link leva ao JSON compactado com o registro de todas as atualizações ou propostas dos caminhos selecionados. As tabelas reproduzem todas as rodadas de reparo e todas as avaliações das candidatas do `greedy`, incluindo os ramos descartados. A validação de cada rastro confronta saída, conflitos, pistas retiradas, custo e estado de término com a linha de referência.

### 4.1 B23 · LTN com degree

**Entrada** `3000/0403/2000/0002` · **Saída** `3241/1423/2314/4132` · [Rastro integral](../results/traces/bench_23_ltn_degree.json.gz)

Os registros mostram atualização, perda, satisfação e violações, nessa ordem. O destaque indica a proposta retida. Se o último estado for diferente, ele aparece à direita.

| Rodada | Semente | Iterações | Rastro do solver |
| --- | --- | --- | --- |
| 0 | 0 | 180 | 0 · 1,01176 · 0,69871 · 34 → **27 · 0,23849 · 0,80055 · 8** → 180 · 0,14538 · 0,85837 · 18 |
| 1 | 1 | 180 | 0 · 0,86155 · 0,70683 · 38 → **55 · 0,13282 · 0,87891 · 4** → 180 · 0,09852 · 0,90453 · 6 |
| 2 | 2 | 60 | 0 · 0,71597 · 0,71031 · 29 → **60 · 0,12819 · 0,87981 · 0** |

| Rodada | Entrada ativa | Proposta | V | Regras | Índices das cláusulas falsas | Pista retirada |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `3000/0403/2000/0002` | `3214/1423/2331/1342` | 8 | R2 × 2, R3 × 4, R4 × 2 | 186, 189, 229, 245, 252, 272, 411, 413 | (3,1) = 2 |
| 1 | `3000/0403/0000/0002` | `3124/2413/1241/4332` | 4 | R2 × 4 | 171, 182, 196, 214 | (4,4) = 2 |
| 2 | `3000/0403/0000/0000` | `3241/1423/2314/4132` | 0 | — | — | — |

**Balanço** · 3 chamadas, 420 passos, 2 pistas retiradas, 0 violações ativas e 0 na base original.

Na primeira proposta, a pista (3,1) participa de três conflitos. As demais candidatas têm grau um. A segunda execução ainda tem quatro violações de linha e só uma candidata elegível, (4,4). O LTN recuperou os valores das duas pistas retiradas. Na primeira chamada, a atualização 27 forneceu a proposta retida, com oito violações. A última atualização da mesma chamada terminou com 18. Este caso mostra por que guardar apenas o último estado perderia informação.

### 4.2 B29 · LTN com greedy

**Entrada** `2010/0000/0042/0001` · **Saída** `3214/4123/1342/2431` · [Rastro integral](../results/traces/bench_29_ltn_greedy.json.gz)

Os registros mostram atualização, perda, satisfação e violações, nessa ordem. O destaque indica a proposta retida. Se o último estado for diferente, ele aparece à direita.

| Rodada | Semente | Iterações | Rastro do solver |
| --- | --- | --- | --- |
| 0 | 0 | 180 | 0 · 1,00606 · 0,70441 · 36 → **61 · 0,13579 · 0,87727 · 4** → 180 · 0,11972 · 0,88401 · 12 |
| 1 | 1 | 38 | 0 · 0,85591 · 0,71246 · 37 → **38 · 0,17581 · 0,84280 · 0** |

| Rodada | Entrada ativa | Proposta | V | Regras | Índices das cláusulas falsas | Pista retirada |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `2010/0000/0042/0001` | `2113/3424/1342/4231` | 4 | R2 × 4 | 116, 133, 140, 166 | (1,1) = 2 |
| 1 | `0010/0000/0042/0001` | `3214/4123/1342/2431` | 0 | — | — | — |

| Candidata | Semente | Grade após reinferência | V ativa | V original | Passos | Escolhida |
| --- | --- | --- | --- | --- | --- | --- |
| (1,1) | 1 | `3214/4123/1342/2431` | 0 | 1 | 38 | S |
| (1,3) | 1 | `2113/3424/1342/4231` | 4 | 4 | 180 | N |

**Balanço** · 3 chamadas, 398 passos, 1 pista retirada, 0 violações ativas e 1 na base original.

A célula (1,3) tem grau dois e (1,1) tem grau um. A primeira levaria a quatro violações depois da reinferência. A segunda produz zero e vence. O custo total de 398 atualizações inclui 180 da chamada inicial, 38 do ensaio vencedor e 180 do outro ensaio. A grade final troca o 2 de (1,1) por 3. O ganho na base relaxada não resolve B29 com todas as pistas.

### 4.3 B24 · LBM com random

**Entrada** `0100/0201/0000/0040` · **Saída** `3142/4231/2413/1324` · [Rastro integral](../results/traces/bench_24_lbm_random.json.gz)

Cada cadeia C registra energia inicial, mínimo, primeiro passo que atinge o mínimo e último passo. A energia refere-se aos bits. A tabela de reparo usa a saída decodificada.

| Rodada | Semente | Iterações | Rastro do solver |
| --- | --- | --- | --- |
| 0 | 0 | 60000 | C0 · 320 → 40 no passo 710 (fim 20000)<br>C1 · 340 → 60 no passo 539 (fim 20000)<br>C2 · 410 → 40 no passo 1673 (fim 20000) |
| 1 | 1 | 20691 | C0 · 480 → 40 no passo 176 (fim 20000)<br>C1 · 280 → 0 no passo 691 (fim 691) |

| Rodada | Entrada ativa | Proposta | V | Regras | Índices das cláusulas falsas | Pista retirada |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `0100/0201/0000/0040` | `4132/3241/1423/2341` | 4 | R3 × 4 | 280, 306, 313, 329 | (4,3) = 4 |
| 1 | `0100/0201/0000/0000` | `3142/4231/2413/1324` | 0 | — | — | — |

**Balanço** · 2 chamadas, 80691 passos, 1 pista retirada, 0 violações ativas e 1 na base original.

A proposta inicial contém dois 4 na terceira coluna e dois 1 na quarta. Faltam, respectivamente, 1 e 4. Isso explica as quatro cláusulas de coluna. As duas pistas elegíveis têm grau dois. O sorteio retirou o 4 de (4,3). A nova cadeia colocou 2 nessa posição e satisfez a base ativa, mas deixou de respeitar a entrada original, que tinha solução única.

### 4.4 A2 · LTN com greedy

**Entrada** `0001/3000/0200/0030` · **Saída** `2431/3124/1243/4312` · [Rastro integral](../results/traces/sample_02_ltn_greedy.json.gz)

Os registros mostram atualização, perda, satisfação e violações, nessa ordem. O destaque indica a proposta retida. Se o último estado for diferente, ele aparece à direita.

| Rodada | Semente | Iterações | Rastro do solver |
| --- | --- | --- | --- |
| 0 | 0 | 180 | 0 · 0,86515 · 0,70322 · 37 → **180 · 0,14046 · 0,86288 · 12** |
| 1 | 1 | 36 | 0 · 0,71968 · 0,70660 · 46 → **36 · 0,17732 · 0,83775 · 0** |

| Rodada | Entrada ativa | Proposta | V | Regras | Índices das cláusulas falsas | Pista retirada |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `0001/3000/0200/0030` | `2341/3432/4213/3134` | 12 | R2 × 4, R3 × 4, R4 × 4 | 140, 156, 203, 212, 224, 243, 287, 299, 336, 354, 427, 438 | (4,3) = 3 |
| 1 | `0001/3000/0200/0000` | `2431/3124/1243/4312` | 0 | — | — | — |

| Candidata | Semente | Grade após reinferência | V ativa | V original | Passos | Escolhida |
| --- | --- | --- | --- | --- | --- | --- |
| (2,1) | 1 | `2341/4123/3244/1432` | 6 | 7 | 180 | N |
| (4,3) | 1 | `2431/3124/1243/4312` | 0 | 1 | 36 | S |

**Balanço** · 3 chamadas, 396 passos, 1 pista retirada, 0 violações ativas e 1 na base original.

As duas candidatas têm grau seis. A ordem lexicográfica escolheria (2,1), mas a reinferência ainda deixa seis conflitos ativos nesse ramo. A retirada de (4,3) permite trocar 3 por 1 e resolver com uma única alteração. A enumeração certifica que nenhuma solução respeita as quatro pistas originais.

### 4.5 A4 · LBM com random

**Entrada** `0002/1000/0030/0040` · **Saída** `4312/1243/2431/3124` · [Rastro integral](../results/traces/sample_04_lbm_random.json.gz)

Cada cadeia C registra energia inicial, mínimo, primeiro passo que atinge o mínimo e último passo. A energia refere-se aos bits. A tabela de reparo usa a saída decodificada.

| Rodada | Semente | Iterações | Rastro do solver |
| --- | --- | --- | --- |
| 0 | 0 | 60000 | C0 · 380 → 80 no passo 562 (fim 20000)<br>C1 · 330 → 40 no passo 442 (fim 20000)<br>C2 · 430 → 80 no passo 1535 (fim 20000) |
| 1 | 1 | 1054 | C0 · 460 → 0 no passo 1054 (fim 1054) |

| Rodada | Entrada ativa | Proposta | V | Regras | Índices das cláusulas falsas | Pista retirada |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `0002/1000/0030/0040` | `3412/1213/4132/2341` | 8 | R2 × 2, R3 × 4, R4 × 2 | 142, 161, 281, 287, 317, 329, 366, 385 | (4,3) = 4 |
| 1 | `0002/1000/0030/0000` | `4312/1243/2431/3124` | 0 | — | — | — |

**Balanço** · 2 chamadas, 61054 passos, 1 pista retirada, 0 violações ativas e 1 na base original.

Antes do reparo, a melhor energia foi 40, equivalente a quatro violações nos bits. A projeção em uma grade completa elevou a contagem para oito. A pista (1,4) tem grau três. O sorteio seleciona (4,3), de grau um, e o LBM coloca 2 onde havia 4. A nova solução satisfaz todas as cláusulas rígidas e viola somente a pista removida. Como o mínimo exato é um, a solução atinge o ótimo nesse caso mesmo sem priorizar a pista de maior grau.

## 5. Referências consultadas

### 5.1 Literatura e material da disciplina

Badreddine, S., d’Avila Garcez, A., Serafini, L. e Spranger, M. (2022). [Logic Tensor Networks](https://doi.org/10.1016/j.artint.2021.103649). *Artificial Intelligence*, 303, 103649.

Cai, S. e Lei, Z. (2020). [Old techniques in new ways: Clause weighting, unit propagation and hybridization for maximum satisfiability](https://doi.org/10.1016/j.artint.2020.103354). *Artificial Intelligence*, 287, 103354.

Dechter, R. (2003). [Constraint Processing](https://www.sciencedirect.com/book/monograph/9781558608900/constraint-processing). Morgan Kaufmann.

Morris, P. (1993). [The Breakout Method for Escaping from Local Minima](https://cdn.aaai.org/AAAI/1993/AAAI93-007.pdf). *Proceedings of the Eleventh National Conference on Artificial Intelligence*, AAAI Press.

Mota, E. (2026). [Trabalho 3 — Raciocínio em NeSy AI](../ENUNCIADO.pdf). Fundamentos de IA, IComp/UFAM. Enunciado, código de referência e [material teórico](teoria.md).

Selman, B., Kautz, H. A. e Cohen, B. (1994). [Noise Strategies for Improving Local Search](https://cdn.aaai.org/AAAI/1994/AAAI94-051.pdf). *Proceedings of the Twelfth National Conference on Artificial Intelligence*, AAAI Press.

Tran, S., Mota, E. e d’Avila Garcez, A. (2026). [Reasoning in Neurosymbolic AI](https://doi.org/10.1002/9781394302406.ch02). Em *Neurosymbolic AI: Foundations and Applications*, cap. 2, seção 2.3.4, “Logical Boltzmann Machines”. Wiley.

### 5.2 Uso de modelos de linguagem

**ChatGPT (OpenAI).** Usado como apoio à implementação e à revisão do código, à elaboração de testes, à análise dos resultados e à redação da documentação e do relatório. Os valores das tabelas foram obtidos pela execução dos programas e podem ser conferidos nos arquivos de resultados.

## 6. Estratégias, extensão e conclusão

### 6.1 O que pode ser provado antes da busca

A [propagação unitária](estrategias_raciocinio.md) constitui um experimento independente. Quando todos os literais de uma cláusula menos um estão falsos, o último precisa ser verdadeiro. O programa guarda a cláusula que justifica cada dedução. Se uma cláusula ficar inteiramente falsa, a sequência fornece uma prova de contradição. Se ainda houver células vazias no ponto fixo, o resultado permanece indeterminado.

A estratégia completou 18 instâncias principais e deixou 12 indeterminadas. A enumeração confirmou que as 18 tinham solução única e que as outras 12 admitiam mais de uma. Essa coincidência na amostra não transforma a propagação unitária em teste geral de unicidade. Em A2 e A4, as contradições surgiram nas cláusulas 354 e 375. Os testes reconstroem cada passo até a contradição, permitindo conferir a justificativa sem depender da ordem aleatória de um solver.

### 6.2 Extensão para 9×9

A [extensão](../sudoku_9x9/README.md) possui 729 variáveis. Cada uma das quatro famílias contém 81 grupos, com uma disjunção de existência e 36 exclusões por grupo. São 2.997 cláusulas por família e 11.988 ao todo, além de R5. O módulo reutiliza o laço de reparo, passando a KB 9×9. As máscaras de contagem da LBM usam quatro planos binários para representar até nove literais verdadeiros.

Três entradas removem 1, 20 e 40 valores da mesma solução, em posições aninhadas sorteadas com semente 2026. A quarta é uma grade clássica com 30 pistas. Os dois métodos diretos usaram os orçamentos do experimento 4×4, nas sementes 0, 1 e 2. A propagação é determinística e foi executada separadamente.

| Células vazias | Pistas | LTN | LBM | Propagação unitária |
| --- | --- | --- | --- | --- |
| 1 | 80 | 3/3 | 3/3 | Completa |
| 20 | 61 | 2/3 | 3/3 | Completa |
| 40 | 41 | 1/3 | 0/3 | 10 vazias no ponto fixo |
| 51, clássica | 30 | 0/3 | 0/3 | Completa |

O LTN conseguiu resolver uma vez a entrada com 40 vazias, embora tenha falhado em uma tentativa com apenas 20. O LBM resolveu a máscara de 20 vazias nas três sementes testadas, mas falhou nas máscaras mais esparsas. Na clássica, o LTN deixou 24, 14 e 12 violações. O LBM deixou 24, 18 e 34 depois da projeção. A propagação completou todas as 51 posições por implicações locais. Esse contraste mostra que o número de pistas, sozinho, não prevê a facilidade de inferência. As [24 medições](../results/bonus_9x9.csv) pertencem a quatro grades, o que limita a generalização.

### 6.3 Conclusão e reprodutibilidade

A configuração ajustada do LBM resolveu 89 dos 90 pares originais, contra 75 do LTN. O LBM também teve o menor tempo médio nos pares em que ambos acertaram. Os resultados dependem do orçamento e da parametrização. A configuração com propostas livres resolveu somente 35 pares. A bateria adicional da seção 3.5 manteve a vantagem em novas grades do mesmo gerador, com 88 acertos do LBM e 75 do LTN. Três repetições de uma grade compartilham a mesma estrutura e não equivalem a três novos tabuleiros.

Para uma grade consistente com pistas confiáveis, o caso B24 favorece repetir a amostragem antes de alterar a entrada. Para uma grade contraditória, o objetivo muda. Em A2 e A4, o custo ótimo de uma pista foi atingido em todos os ensaios do LBM com reparo e do LTN com `greedy`. A reconstrução da KB original ao fim da execução permite distinguir esses dois usos do reparo.

A [suíte de 22 testes](../results/test_log.txt) cobre a KB, os operadores fuzzy, as atualizações incrementais de energia, a preservação dos bits das pistas, o custo do `greedy`, as contradições e a extensão. As instruções de reprodução estão no [README](../README.md). Os arquivos [agreement.csv](../results/agreement.csv), [exact_audit.csv](../results/samples/exact_audit.csv) e [propagation.json](../results/propagation.json) permitem conferir as comparações, o custo mínimo dos exemplos e as deduções.
