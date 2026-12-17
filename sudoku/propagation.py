"""Experimento separado de dedução por propagação unitária na própria CNF."""

import json
from pathlib import Path

from . import kb
from .maxsat_repair import count_violations


def propagate(board, rules=kb):
    """Deduz literais forçados sem busca nem remoção de pistas.

    Registra cada atribuição com a cláusula que a justifica. Um ponto fixo
    incompleto permanece indeterminado, nunca é classificado como solução.
    """
    clauses = rules.build_kb(board)
    assignment = {}
    trace = []
    out = [[0] * rules.N for _ in board]
    while True:
        before = len(assignment)
        for idx, clause in enumerate(clauses):
            unknown = []
            for r, c, k, sign in clause:
                var = (r, c, k)
                if var not in assignment:
                    unknown.append((var, sign))
                elif assignment[var] == sign:
                    break
            else:
                if not unknown:
                    return dict(
                        board=out, status="contradicao", conflict=idx, trace=trace
                    )
                if len(unknown) == 1:
                    var, sign = unknown[0]
                    assignment[var] = sign
                    r, c, k = var
                    if sign == 1:
                        out[r - 1][c - 1] = k
                    trace.append(
                        dict(clause=idx, rule=rules.rule_of(idx), literal=(*var, sign))
                    )
        if len(assignment) == before:
            break
    complete = not any(0 in row for row in out)
    valid = complete and count_violations(out, clauses) == 0
    return dict(
        board=out, status="resolvido" if valid else "indeterminado", trace=trace
    )


def main():
    from collections import Counter

    from sudoku_9x9 import kb as kb9
    from sudoku_9x9.demo import cases

    from .experiments import load_benchmark

    folder = Path("results")
    folder.mkdir(exist_ok=True)
    logs = {}
    for name in ("benchmark", "sample_boards"):
        source = load_benchmark(f"data/{name}.csv")
        logs[name] = [propagate(b) for b in source.board]
        print(name, Counter(row["status"] for row in logs[name]))
    logs["9x9"] = {name: propagate(b, kb9) for name, b in cases()}
    for name, r in logs["9x9"].items():
        print(name, r["status"], len(r["trace"]))
    (folder / "propagation.json").write_text(
        json.dumps(logs, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
