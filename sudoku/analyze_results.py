"""Valida execuções, pareia por chave e produz estatísticas sem nova inferência."""

import platform
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .experiments import METHODS, load_benchmark, summarize
from .generate_benchmark import all_solutions
from .kb import build_kb, rule_of, state_violations, validate_board
from .lbm_solver import state_to_board
from .maxsat_repair import violated_clauses

SEEDS = (0, 1, 2)
RULES = ["R1", "R2", "R3", "R4", "R5"]


def unpack(value):
    x = list(map(int, value.split()))
    b = [x[i : i + 4] for i in range(0, len(x), 4)]
    validate_board(b)
    return b


def exact_audit(bench, solutions):
    """Enumeração externa aos solvers. Custo = número de pistas desrespeitadas."""
    rows = []
    for idx, board in enumerate(bench.board):
        given = [v for row in board for v in row]
        costs = [sum(1 for u, v in zip(given, s) if u and u != v) for s in solutions]
        rows.append(
            dict(
                board_idx=idx,
                valid_completions=costs.count(0),
                min_relaxations=min(costs),
                optimal_grids=costs.count(min(costs)),
            )
        )
    return pd.DataFrame(rows)


def validate_data(df, bench, methods=METHODS):
    keys = ["board_idx", "seed", "method"]
    expected = set(product(range(len(bench)), SEEDS, methods))
    if (
        df.duplicated(keys).any()
        or set(df[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Chave repetida, ausente ou inesperada na bateria completa.")
    raw = []
    for row in df.itertuples():
        src = bench.iloc[row.board_idx]
        active = unpack(row.active_board)
        s = unpack(row.board)
        replay = [r[:] for r in src.board]
        removed = row.removed_clues.split()
        for item in removed:
            r, c, k = map(int, item.split(","))
            if not (1 <= r <= 4 and 1 <= c <= 4 and k and replay[r - 1][c - 1] == k):
                raise ValueError(f"Remoção inválida na linha {row.Index}")
            replay[r - 1][c - 1] = 0
        kb = build_kb(active)
        ids = violated_clauses(s, kb)
        orig = violated_clauses(s, build_kb(src.board))
        counts = Counter(map(rule_of, ids))
        if not (
            row.difficulty == src.difficulty
            and replay == active
            and len(removed) == row.n_repairs
            and not any(0 in r for r in s)
            and row.n_viol == len(ids)
            and row.original_n_viol == len(orig)
            and row.solved == (not ids)
            and row.solved_original == (not orig)
            and all(getattr(row, k) == counts[k] for k in RULES)
            and (row.status == "resolvido") == row.solved
            and (row.method not in ("ltn", "lbm") or not removed)
            and row.solver_calls >= row.n_repairs + 1
            and row.time >= 0
            and row.iters >= 0
        ):
            raise ValueError(f"Métricas inconsistentes na linha {row.Index}")
        if row.method == "lbm":
            x = list(map(int, row.raw_bits))
            if len(x) != 64 or set(x) - {0, 1}:
                raise ValueError("Atribuição LBM malformada")
            indices = state_violations(x, kb)
            rc = Counter(map(rule_of, indices))
            if (
                len(indices) != int(float(row.raw_lbm_viol))
                or state_to_board(x, active) != s
                or rc["R5"]
            ):
                raise ValueError("Estado bruto divergente ou pista alterada")
            raw.append(
                dict(
                    board_idx=row.board_idx,
                    seed=row.seed,
                    n_viol=len(indices),
                    **{k: rc[k] for k in RULES},
                )
            )
    return pd.DataFrame(raw)


def pair(df):
    keys = ["board_idx", "seed", "difficulty"]
    a = df[df.method == "ltn"]
    b = df[df.method == "lbm"]
    paired = a.merge(
        b, on=keys, validate="one_to_one", suffixes=("_ltn", "_lbm")
    ).sort_values(keys)
    out = paired[keys].copy()
    out["different_cells"] = [
        sum(i != j for i, j in zip(x.split(), y.split()))
        for x, y in zip(paired.board_ltn, paired.board_lbm)
    ]
    for method in ("ltn", "lbm"):
        for field in ("solved", "time", "n_viol", "board"):
            out[method + "_" + field.removeprefix("n_")] = paired[field + "_" + method]
    return out


def analyze(path, source, solutions):
    bench = load_benchmark(source)
    data = pd.read_csv(
        path / "results.csv", dtype={"raw_bits": str}, keep_default_na=False
    )
    raw = validate_data(data, bench)
    exact = exact_audit(bench, solutions)
    exact.to_csv(path / "exact_audit.csv", index=False)
    raw.to_csv(path / "lbm_raw_rules.csv", index=False)
    summarize(data[data.seed == 0]).to_csv(path / "summary.csv", index=False)
    summarize(data).to_csv(path / "summary_all.csv", index=False)
    paired = pair(data)
    paired.to_csv(path / "paired_all.csv", index=False)
    paired[paired.seed == 0].to_csv(path / "paired.csv", index=False)
    direct = data[data.method.isin(["ltn", "lbm"])].copy()
    direct["valid_board"] = direct.board.where(direct.solved)
    stable = (
        direct.groupby(["method", "difficulty", "board_idx"])
        .agg(
            var_time=("time", "var"),
            var_viol=("n_viol", "var"),
            distinct_boards=("board", "nunique"),
            distinct_valid=("valid_board", "nunique"),
            successes=("solved", "sum"),
        )
        .reset_index()
    )
    stable.to_csv(path / "stability.csv", index=False)
    stats = []
    for seed, sub in [("all", paired)] + [(s, paired[paired.seed == s]) for s in SEEDS]:
        for difficulty, x in [("all", sub)] + list(sub.groupby("difficulty")):
            a, b = x.ltn_solved, x.lbm_solved
            both = x[a & b]
            stats.append(
                dict(
                    seed=seed,
                    difficulty=difficulty,
                    both=len(both),
                    ltn_only=sum(a & ~b),
                    lbm_only=sum(b & ~a),
                    neither=sum(~a & ~b),
                    same_valid=sum(both.different_cells == 0),
                    ltn_faster=sum(both.ltn_time < both.lbm_time),
                    lbm_faster=sum(both.lbm_time < both.ltn_time),
                    ltn_pair_s=both.ltn_time.mean(),
                    lbm_pair_s=both.lbm_time.mean(),
                    ltn_success_s=x.loc[a, "ltn_time"].mean(),
                    lbm_success_s=x.loc[b, "lbm_time"].mean(),
                )
            )
    pd.DataFrame(stats).to_csv(path / "agreement.csv", index=False)
    print(path, len(data), "execuções verificadas,", len(paired), "pares.")


def main():
    solutions = all_solutions()
    if len(solutions) != 288:
        raise ValueError("Enumeração incorreta")
    analyze(Path("results"), "data/benchmark.csv", solutions)
    analyze(Path("results/samples"), "data/sample_boards.csv", solutions)
    print(
        "Versões atuais",
        platform.python_version(),
        torch.__version__,
        np.__version__,
        pd.__version__,
    )


if __name__ == "__main__":
    main()
