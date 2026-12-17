"""Reproduz a validação em 30 tabuleiros novos, sem alterar os dados principais."""

from pathlib import Path

import pandas as pd
import torch

from .analyze_results import SEEDS, pair, validate_data
from .experiments import load_benchmark, run_one, summarize
from .generate_benchmark import generate

DIRECT = ("ltn", "lbm")
DATA = Path("data/validacao_777/benchmark.csv")
OUT = Path("results/validacao_777")


def boards(frame):
    return {tuple(v for row in b for v in row) for b in frame.board}


def verify(bench, rows):
    used = boards(load_benchmark("data/benchmark.csv"))
    used.update(boards(load_benchmark("data/sample_boards.csv")))
    new = boards(bench)
    counts = bench.difficulty.value_counts().to_dict()
    if len(new) != 30 or used.intersection(new):
        raise ValueError("A validação exige 30 entradas distintas e inéditas.")
    if counts != {"easy": 10, "medium": 10, "hard": 10}:
        raise ValueError("São necessárias dez entradas por nível.")
    validate_data(rows, bench, methods=DIRECT)
    pairs = pair(rows)
    if len(pairs) != 90 or rows.n_repairs.sum() != 0:
        raise ValueError("Esperavam-se 90 pares de métodos diretos.")
    return pairs


def main():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    generate(DATA, seed=777)
    bench = load_benchmark(DATA)
    torch.set_num_threads(1)
    run_one(bench.iloc[0].board, "ltn", ltn_iters=1)
    run_one(bench.iloc[0].board, "lbm", lbm_steps=100, lbm_restarts=1)
    records = []
    for idx, example in bench.iterrows():
        for seed in SEEDS:
            for method in DIRECT:
                row = run_one(example.board, method, seed=seed)
                records.append(dict(row, difficulty=example.difficulty, board_idx=idx))
    rows = pd.DataFrame(records)
    pairs = verify(bench, rows)
    rows.to_csv(OUT / "results.csv", index=False)
    pairs.to_csv(OUT / "paired_all.csv", index=False)
    summarize(rows).to_csv(OUT / "summary_all.csv", index=False)
    summarize(rows[rows.seed == 0]).to_csv(OUT / "summary.csv", index=False)
    print("30 tabuleiros inéditos, 90 pares, 180 execuções sem reparo.")
    print(rows.groupby(["method", "difficulty"]).solved.sum().unstack())
    print(rows.groupby("method").solved.sum())


if __name__ == "__main__":
    main()
