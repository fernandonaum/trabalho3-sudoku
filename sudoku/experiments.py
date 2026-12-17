"""Benchmark pareado, sementes explícitas, métricas e resultados brutos."""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

from .kb import build_kb, rule_of, validate_board
from .lbm_solver import LogicalBoltzmannMachine
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import repair, violated_clauses

METHODS = ["ltn", "lbm"] + [
    f"{m}+maxsat:{h}" for m in ("ltn", "lbm") for h in ("degree", "random", "greedy")
]


def load_benchmark(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for line in csv.reader(f):
            if not line:
                continue
            if len(line) != 17 or line[-1] not in ("easy", "medium", "hard"):
                raise ValueError(f"Linha inválida: {line}")
            a = list(map(int, line[:16]))
            board = [a[i : i + 4] for i in range(0, 16, 4)]
            validate_board(board)
            rows.append({"board": board, "difficulty": line[-1]})
    return pd.DataFrame(rows)


def run_one(
    board,
    method,
    timeout=120.0,
    seed=0,
    ltn_iters=180,
    lbm_steps=20000,
    lbm_restarts=3,
    max_repairs=3,
    return_detail=False,
):
    base = method.split("+")[0]
    h = method.split(":")[-1] if ":" in method else "degree"
    # As formas curtas do roteiro do professor usam o reparo padrão (degree).
    if method not in (*METHODS, "ltn+maxsat", "lbm+maxsat") or timeout <= 0 or seed < 0:
        raise ValueError(method)
    start = time.perf_counter()
    deadline = start + timeout

    def clue_count(b):
        return sum(int(value != 0) for row in b for value in row)

    initial = clue_count(board)

    def solver(b):
        # Todas as candidatas da mesma profundidade recebem a mesma semente.
        s = seed + initial - clue_count(b)
        if base == "ltn":
            result = solve_ltn(b, max_iter=ltn_iters, seed=s, deadline=deadline)
        else:
            result = LogicalBoltzmannMachine(build_kb(b)).solve(
                b, n_restarts=lbm_restarts, n_steps=lbm_steps, seed=s, deadline=deadline
            )
        result["seed"] = s
        return result

    if "+maxsat" in method:
        res = repair(
            board,
            solver,
            heuristic=h,
            max_iter=max_repairs,
            seed=seed,
            verbose=False,
            deadline=deadline,
        )
        active = res["active_board"]
        n_repairs = res["n_repairs"]
        rounds = res["repair_rounds"]
        status = res["status"]
    else:
        res = solver(board)
        active = board
        n_repairs = rounds = 0
        status = (
            "resolvido" if res.get("board_n_viol", res["n_viol"]) == 0 else "limite"
        )
    elapsed = time.perf_counter() - start
    v = violated_clauses(res["board"], build_kb(active))
    orig = violated_clauses(res["board"], build_kb(board))
    rules = Counter(rule_of(i) for i in v)
    row = {
        "method": method,
        "seed": seed,
        "solved": not v,
        "solved_original": not orig,
        "time": elapsed,
        "iters": res["iters"],
        "n_viol": len(v),
        "original_n_viol": len(orig),
        "n_repairs": n_repairs,
        "solver_calls": res.get("solver_calls", 1),
        "removed_clues": " ".join(
            f"{r},{c},{v}" for r, c, v in res.get("removed_clues", [])
        ),
        "active_board": " ".join(str(k) for r in active for k in r),
        "raw_bits": "".join(map(str, res["x"])) if "x" in res else None,
        "repair_rounds": rounds,
        "status": status if (not v or elapsed < timeout) else "timeout",
        "raw_lbm_viol": res.get("n_viol")
        if base == "lbm" and "+maxsat" not in method
        else None,
        "board": " ".join(str(k) for r in res["board"] for k in r),
        **{f"R{i}": rules[f"R{i}"] for i in range(1, 6)},
    }
    return (row, res) if return_detail else row


def summarize(df):
    return (
        df.groupby(["method", "difficulty"])
        .agg(
            n=("solved", "size"),
            resolved=("solved", "sum"),
            rate=("solved", "mean"),
            original_resolved=("solved_original", "sum"),
            original_rate=("solved_original", "mean"),
            time=("time", "mean"),
            iters=("iters", "mean"),
            n_viol=("n_viol", "mean"),
            n_repairs=("n_repairs", "mean"),
            calls=("solver_calls", "mean"),
        )
        .reset_index()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--ltn-iters", type=int, default=180)
    ap.add_argument("--lbm-steps", type=int, default=20000)
    ap.add_argument("--lbm-restarts", type=int, default=3)
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--repeat-repairs", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    bench = load_benchmark(a.benchmark)
    rows = []
    seeds = a.seeds or [a.seed]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if len(set(seeds)) != len(seeds) or len(set(a.methods)) != len(a.methods):
        ap.error("Sementes e métodos devem ser distintos.")
    solve_ltn([[0] * 4 for _ in range(4)], max_iter=1, seed=0)
    run_one(bench.iloc[0].board, "lbm", lbm_steps=100, lbm_restarts=1)
    for i, r in bench.iterrows():
        for j, seed in enumerate(seeds):
            for m in a.methods:
                if j and "+maxsat" in m and not a.repeat_repairs:
                    continue
                row = run_one(
                    r.board,
                    m,
                    a.timeout,
                    seed,
                    a.ltn_iters,
                    a.lbm_steps,
                    a.lbm_restarts,
                    a.max_repairs,
                )
                rows.append({**row, "difficulty": r.difficulty, "board_idx": i})
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"Concluído {i + 1}/{len(bench)}", flush=True)
    df = pd.DataFrame(rows)
    summary = summarize(df[df.seed == seeds[0]])
    summary.to_csv(a.out.with_name("summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
