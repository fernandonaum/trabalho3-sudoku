"""Comparação com e sem a estratégia de Davis-Putnam (propagação unitária).

Dois experimentos sobre a mesma CNF (R1--R5):

1. Busca DPLL completa (ramificação + retrocesso cronológico) com e sem a
   regra da cláusula unitária. Sem a regra, a busca só poda quando alguma
   cláusula fica totalmente falsa.
2. LTN e LBM com e sem pré-processamento: os literais positivos deduzidos por
   propagação unitária entram como pistas adicionais antes da inferência.
"""

import json
import time
from pathlib import Path

import pandas as pd
import torch

from .experiments import load_benchmark, run_one
from .kb import build_kb, validate_board
from .maxsat_repair import count_violations
from .propagation import propagate


def _clause_status(clause, assignment):
    """Retorna ('sat'|'falsa'|'aberta', literais desconhecidos)."""
    unknown = []
    for r, c, k, sign in clause:
        v = assignment.get((r, c, k))
        if v is None:
            unknown.append(((r, c, k), sign))
        elif v == sign:
            return "sat", None
    return ("falsa", None) if not unknown else ("aberta", unknown)


def dpll(board, unit=True):
    """DPLL sobre a CNF do tabuleiro. Conta decisões, propagações e nós."""
    clauses = build_kb(board)
    variables = sorted({(r, c, k) for cl in clauses for r, c, k, _ in cl})
    stats = dict(decisions=0, propagations=0, conflicts=0)

    def simplify(assignment):
        # Regra da cláusula unitária até o ponto fixo (Davis & Putnam 1960).
        while True:
            changed = False
            for cl in clauses:
                st, unknown = _clause_status(cl, assignment)
                if st == "falsa":
                    return False
                if unit and st == "aberta" and len(unknown) == 1:
                    var, sign = unknown[0]
                    assignment[var] = sign
                    stats["propagations"] += 1
                    changed = True
            if not changed:
                return True

    def search(assignment):
        if not simplify(assignment):
            stats["conflicts"] += 1
            return None
        free = [v for v in variables if v not in assignment]
        if not free:
            return assignment
        var = free[0]
        for sign in (1, -1):  # ramificação (Davis, Logemann & Loveland 1962)
            stats["decisions"] += 1
            child = dict(assignment)
            child[var] = sign
            res = search(child)
            if res is not None:
                return res
        return None

    start = time.perf_counter()
    model = search({})
    elapsed = time.perf_counter() - start
    out = None
    if model is not None:
        out = [[0] * 4 for _ in range(4)]
        for (r, c, k), s in model.items():
            if s == 1:
                out[r - 1][c - 1] = k
        assert count_violations(out, clauses) == 0
    return dict(
        sat=model is not None, board=out, time=elapsed, unit=unit, **stats
    )


def preprocess(board):
    """Acrescenta como pistas as atribuições positivas forçadas."""
    start = time.perf_counter()
    res = propagate(board)
    elapsed = time.perf_counter() - start
    if res["status"] == "contradicao":
        return board, res["status"], elapsed, 0
    new = [
        [board[r][c] or res["board"][r][c] for c in range(4)] for r in range(4)
    ]
    validate_board(new)
    added = sum(
        int(new[r][c] != 0 and board[r][c] == 0) for r in range(4) for c in range(4)
    )
    return new, res["status"], elapsed, added


def main():
    torch.set_num_threads(1)
    out = Path("results/dpll")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in ("benchmark", "sample_boards"):
        bench = load_benchmark(f"data/{name}.csv")
        for i, r in bench.iterrows():
            for unit in (True, False):
                d = dpll(r.board, unit)
                d.pop("board")
                rows.append(dict(set=name, board_idx=i, difficulty=r.difficulty, **d))
    search = pd.DataFrame(rows)
    search.to_csv(out / "dpll_search.csv", index=False)
    print(
        search.groupby(["set", "unit"])
        .agg(
            n=("sat", "size"),
            sat=("sat", "sum"),
            decisions=("decisions", "mean"),
            max_dec=("decisions", "max"),
            conflicts=("conflicts", "mean"),
            propagations=("propagations", "mean"),
            ms=("time", lambda s: 1000 * s.mean()),
        )
        .to_string()
    )

    bench = load_benchmark("data/benchmark.csv")
    run_one(bench.iloc[0].board, "lbm", lbm_steps=100, lbm_restarts=1)
    run_one(bench.iloc[0].board, "ltn", ltn_iters=1)
    rows = []
    for i, r in bench.iterrows():
        pre, status, t_pre, added = preprocess(r.board)
        for seed in (0, 1, 2):
            for method in ("ltn", "lbm"):
                for mode, b in (("sem", r.board), ("com", pre)):
                    row = run_one(b, method, seed=seed)
                    orig = count_violations(
                        [list(map(int, row["board"].split()[j : j + 4]))
                         for j in range(0, 16, 4)],
                        build_kb(r.board),
                    )
                    rows.append(
                        dict(
                            board_idx=i,
                            difficulty=r.difficulty,
                            seed=seed,
                            method=method,
                            propagation=mode,
                            prop_status=status,
                            added_clues=added if mode == "com" else 0,
                            solved_original=orig == 0,
                            time=row["time"] + (t_pre if mode == "com" else 0.0),
                            iters=row["iters"],
                            n_viol=row["n_viol"],
                        )
                    )
        print(f"Concluído {i + 1}/{len(bench)}", flush=True)
    hybrid = pd.DataFrame(rows)
    hybrid.to_csv(out / "hybrid.csv", index=False)
    summary = (
        hybrid.groupby(["method", "propagation", "difficulty"])
        .agg(
            n=("solved_original", "size"),
            solved=("solved_original", "sum"),
            ms=("time", lambda s: 1000 * s.mean()),
            iters=("iters", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "hybrid_summary.csv", index=False)
    print(summary.to_string(index=False))
    (out / "README.json").write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                note="python -m sudoku.dpll_comparison; sementes 0,1,2; limites padrão",
            ),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
