"""Demonstração curta e ensaio reprodutível com quatro entradas 9×9."""

import argparse
import csv
import random
import time
from pathlib import Path

import torch

from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import count_violations, repair

SOLUTION = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    [4, 5, 6, 7, 8, 9, 1, 2, 3],
    [7, 8, 9, 1, 2, 3, 4, 5, 6],
    [2, 1, 4, 3, 6, 5, 8, 9, 7],
    [3, 6, 5, 8, 9, 7, 2, 1, 4],
    [8, 9, 7, 2, 1, 4, 3, 6, 5],
    [5, 3, 1, 6, 4, 2, 9, 7, 8],
    [6, 4, 2, 9, 7, 8, 5, 3, 1],
    [9, 7, 8, 5, 3, 1, 6, 4, 2],
]


CLASSIC = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]


def cases():
    order = random.Random(2026).sample(range(81), 81)
    for blanks in (1, 20, 40):
        puzzle = [row[:] for row in SOLUTION]
        for pos in order[:blanks]:
            puzzle[pos // 9][pos % 9] = 0
        yield f"mask_{blanks}", puzzle
    yield "classic_30", CLASSIC


def compact(board):
    return "/".join("".join(map(str, row)) for row in board)


def run(puzzle, name, method, seed):
    kb = build_kb(puzzle)
    start = time.perf_counter()
    if method == "ltn":
        result = solve_ltn(puzzle, max_iter=180, seed=seed)
    else:
        result = LogicalBoltzmannMachine(kb).solve(
            puzzle, n_restarts=3, n_steps=20000, seed=seed
        )
    elapsed = time.perf_counter() - start
    violations = count_violations(result["board"], kb)
    return dict(
        case=name,
        method=method,
        seed=seed,
        clues=sum(bool(v) for r in puzzle for v in r),
        solved=violations == 0,
        n_viol=violations,
        raw_lbm_viol=result["n_viol"] if method == "lbm" else "",
        iters=result["iters"],
        time=elapsed,
        input=compact(puzzle),
        board=compact(result["board"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full", action="store_true", help="Quatro entradas com sementes 0, 1 e 2."
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    solve_ltn(SOLUTION, max_iter=1)
    rows = []
    for name, puzzle in cases():
        if not args.full and name != "mask_20":
            continue
        print(name, compact(puzzle))
        for seed in range(3 if args.full else 1):
            for method in ("ltn", "lbm"):
                row = run(puzzle, name, method, seed)
                print(
                    method,
                    seed,
                    row["n_viol"],
                    "violações",
                    row["iters"],
                    "iterações",
                    row["board"],
                    flush=True,
                )
                rows.append(row)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    # Uma pista alterada produz conflitos de linha, coluna e bloco.
    bad = [row[:] for row in SOLUTION]
    bad[0][0] = 2
    fixed = repair(
        bad,
        lambda b: solve_ltn(b, max_iter=100, seed=42),
        heuristic="degree",
        max_iter=2,
    )
    print(
        "Reparo LTN + degree",
        fixed["removed_clues"],
        "violações ativas e originais",
        fixed["n_viol"],
        fixed["original_n_viol"],
    )


if __name__ == "__main__":
    main()
