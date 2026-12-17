"""Muda uma decisão por etapa. Reutiliza a configuração final já medida."""

import csv
from pathlib import Path

import pandas as pd

from .experiments import load_benchmark
from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine

CONFIGS = (
    ("livre", False, 0.05, 2, 4000),
    ("fixas", True, 0.05, 2, 4000),
    ("temperatura", True, 2.0, 2, 4000),
    ("final", True, 2.0, 3, 20000),
)


def main():
    final = pd.read_csv("results/results.csv")
    final = final[final.method.eq("lbm")].set_index(
        ["board_idx", "seed"], verify_integrity=True
    )
    rows = []
    for idx, example in load_benchmark("data/benchmark.csv").iterrows():
        board = example.board
        model = LogicalBoltzmannMachine(build_kb(board))
        for seed in range(3):
            for label, freeze, tau, restarts, steps in CONFIGS:
                if label == "final":
                    record = final.loc[(idx, seed)]
                    raw, v, n = (
                        int(record.raw_lbm_viol),
                        int(record.n_viol),
                        int(record.iters),
                    )
                else:
                    result = model.solve(
                        board,
                        n_restarts=restarts,
                        n_steps=steps,
                        seed=seed,
                        tau_final=tau,
                        freeze_clues=freeze,
                    )
                    raw, v, n = (
                        result["n_viol"],
                        result["board_n_viol"],
                        result["iters"],
                    )
                rows.append(
                    dict(
                        config=label,
                        board_idx=idx,
                        seed=seed,
                        freeze=freeze,
                        tau_final=tau,
                        restarts=restarts,
                        steps=steps,
                        raw_viol=raw,
                        n_viol=v,
                        iters=n,
                        solved=v == 0,
                    )
                )
    path = Path("results/lbm_ablation.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        pd.DataFrame(rows)
        .groupby("config", sort=False)
        .agg(
            resolved=("solved", "sum"), iters=("iters", "mean"), viol=("n_viol", "mean")
        )
    )


if __name__ == "__main__":
    main()
