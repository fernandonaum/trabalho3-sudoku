"""Reexecuta casos de referência, confronta os CSVs e arquiva os rastros integrais."""

import gzip
import json
from pathlib import Path

import pandas as pd
import torch

from .experiments import load_benchmark, run_one
from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine

CASES = [
    ("benchmark", 23, "ltn+maxsat:degree"),
    ("benchmark", 29, "ltn+maxsat:greedy"),
    ("benchmark", 24, "lbm+maxsat:random"),
    ("sample_boards", 2, "ltn+maxsat:greedy"),
    ("sample_boards", 4, "lbm+maxsat:random"),
]


def main():
    torch.set_num_threads(1)
    output = Path("results/traces")
    output.mkdir(parents=True, exist_ok=True)
    for source, idx, method in CASES:
        sample = source == "sample_boards"
        path = Path("results/samples" if sample else "results")
        data = pd.read_csv(path / "results.csv", keep_default_na=False)
        saved = data[
            (data.board_idx == idx) & (data.seed == 0) & (data.method == method)
        ].iloc[0]
        b = load_benchmark(f"data/{source}.csv").iloc[idx].board
        row, detail = run_one(b, method, return_detail=True)
        for key in (
            "board",
            "n_viol",
            "original_n_viol",
            "removed_clues",
            "iters",
            "solver_calls",
            "status",
        ):
            if row[key] != saved[key]:
                raise ValueError(f"Rastro divergente em {source} {idx}, {key}")
        del row["time"]  # o tempo cronometrou outra execução
        payload = {
            "dataset": source,
            "board_idx": idx,
            "method": method,
            "seed": 0,
            "initial_board": b,
            "metrics": row,
            "result": detail,
        }
        name = f"{'sample' if sample else 'bench'}_{idx:02d}_{method.replace('+maxsat:', '_')}.json.gz"
        with gzip.open(output / name, "wt", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        print(name, row["removed_clues"], row["original_n_viol"])
    empty = [[0] * 4 for _ in range(4)]
    rows = []
    for seed in range(3):
        result = LogicalBoltzmannMachine(build_kb(empty)).solve(empty, seed=seed)
        rows.append(
            {
                "seed": seed,
                **{
                    k: result[k]
                    for k in ("board", "energy", "n_viol", "board_n_viol", "iters")
                },
            }
        )
    (output / "empty.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    print(rows)


if __name__ == "__main__":
    main()
