# Estratégias de raciocínio no Sudoku

[Análise experimental](ANALISE.md) · [Propagação unitária](../sudoku/propagation.py) · [Deduções registradas](../results/propagation.json)

## Uma mesma regra em três representações

Considere a proibição de dois números 3 no bloco superior esquerdo, nas posições (1,2) e (2,1). Definindo $a=x_{1,2,3}$ e $b=x_{2,1,3}$, a cláusula 354 é $\neg a\lor\neg b$. Ela participa da contradição detectada no exemplo A2 do professor.

| Estratégia | Cálculo ou operação | Interpretação |
| --- | --- | --- |
| Diferenciação | $1-p_a p_b$ | Se os graus forem 0,8 e 0,9, a exclusão tem satisfação 0,28. A perda orienta a atualização dos parâmetros. |
| Amostragem | $10ab$ | Com os dois bits ativos, essa cláusula custa 10. Desativar um deles zera sua parcela, mas pode afetar outras cláusulas. |
| Dedução | $\neg a\lor\neg b$ e $b$ implicam $\neg a$ | Uma pista 3 em (2,1) exclui o 3 de (1,2). Se outras regras forçarem $a$, a base é contraditória. |
| Reparo | Examinar pistas ligadas às cláusulas falsas | O método escolhe uma hipótese de relaxamento, refaz a inferência e mede o custo original. |

A contribuição de uma cláusula isolada não determina o resultado da otimização. A LTN agrega todas as regras e o LBM usa a variação da energia total. O reparo considera somente as pistas ativas ligadas a conflitos da proposta que recebeu.

## Quando a decisão pode ser justificada por dedução

A propagação unitária percorre a fórmula em forma normal conjuntiva. Se uma cláusula já tem um literal verdadeiro, ela está satisfeita. Se todos forem falsos, existe uma contradição sob as atribuições atuais. Se restar um único literal desconhecido e todos os demais forem falsos, esse literal é obrigatório. O processo continua até que uma passagem não produza atribuições novas.

No Sudoku, essa operação contempla duas estratégias conhecidas. Quando uma célula tem apenas um valor possível, a cláusula de existência de R1 se torna unitária. Quando um número só cabe em uma posição de uma linha, coluna ou bloco, a cláusula de R2, R3 ou R4 força essa posição. As exclusões binárias retiram valores incompatíveis de outras células.

O arquivo de deduções registra, em ordem, o índice de cada cláusula e o literal forçado, com linha, coluna, valor e sinal. Em A2, após 42 atribuições, a cláusula 354 detecta dois números 3 no mesmo bloco. Em A4, também após 42 atribuições, a cláusula 375 detecta dois números 2 em (1,4) e (2,3). O teste `test_propagation_certificates` reconstrói cada explicação desde a atribuição vazia e verifica se a cláusula indicada realmente força o literal escolhido.

Uma execução sem contradição pode terminar incompleta. A entrada vazia exemplifica esse limite. Nenhum literal está inicialmente forçado e existem 288 soluções possíveis. A LBM consegue gerar respostas nesse cenário porque pode escolher entre configurações possíveis sem exigir que cada escolha seja consequência lógica das pistas.

## Quando vale a pena relaxar uma pista

**B24, consistente.** O LBM falha na semente 0 e resolve com as sementes 1 e 2. A propagação também completa a grade. Uma tentativa adicional conserva o problema recebido. O reparo com `random` na semente 0 devolve uma grade que troca uma pista válida.

**A2, inconsistente.** Toda grade estruturalmente válida desrespeita pelo menos uma pista. O LTN com `greedy` testa a retirada dos dois números 3 candidatos. Com a mesma semente, um ramo mantém seis conflitos e o outro termina sem conflitos ativos. A escolha de (4,3) atinge custo um. Aqui existe evidência independente de que nenhuma busca conseguiria preservar todas as pistas.

**B29, heurísticas distintas.** A pista (1,3) tem grau dois e a pista (1,1) tem grau um. Apagar apenas um valor e contar as cláusulas ainda falsas escolheria a primeira. A reinferência mostra que a segunda é a única das duas que zera os conflitos ativos nessa rodada. A análise apresenta a proposta completa de cada ramo e contabiliza as chamadas de ambos.

## Repetição independente

```bash
python -m sudoku.propagation
python -m unittest tests.test_protocol.ProtocolTests.test_propagation_certificates -v
```

## Como medir o trabalho evitado

O comando acima registra apenas as deduções iniciais. O estudo dos artigos usa duas formas adicionais de aplicar a mesma regra.

1. **Antes da inferência.** [paired.py](../experiments/paired.py) fornece as pistas originais e os valores positivos deduzidos ao LTN ou ao LBM. A comparação direta usa a mesma grade sem essas deduções. Em ambas as condições, a validação consulta a fórmula original.
2. **Durante a busca.** [exact.py](../experiments/exact.py) mantém a ordem de escolha das variáveis, testa verdadeiro antes de falso e aplica PU até o ponto fixo em cada nó da variante com propagação. Contamos apenas os valores tentados por ramificação. Os outros dois controles detectam conflitos sem realizar novas deduções.

A propagação não remove pistas. O estudo de reparo avalia separadamente quando relaxar uma pista produz uma solução válida apenas para a base ativa. As [medições pareadas](../results/article/) e o [guia experimental](../experiments/README.md) permitem verificar ambos os protocolos.
