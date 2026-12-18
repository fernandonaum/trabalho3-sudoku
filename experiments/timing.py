"""Remeasure the 360 paired 4x4 cases with a warmed CPU.

All averages include unsuccessful runs. Input checking against the original
puzzle is separate from the interval from preprocessing through inference.
"""

import csv
import random
from .puzzles import decode
from time import perf_counter_ns

import torch
from sudoku.experiments import run_one
from sudoku.propagation import propagate


def run(folder):
    torch.set_num_threads(1)
    with (folder / "pairs4.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    random.Random(2026).shuffle(rows)
    warmup = decode(rows[0]["original"])
    for method in ("ltn", "lbm"):
        run_one(propagate(warmup)["board"], method)
        run_one(warmup, method)
    with (folder / "time4.csv").open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow("id seed method pu elapsed_ms".split())
        for row in rows:
            b = decode(row["original"])
            m, seed, pu = row["method"], int(row["seed"]), int(row["pu"])
            start = perf_counter_ns()
            if pu:
                b = propagate(b)["board"]
            result = run_one(b, m, seed=seed)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            assert result["board"].replace(" ", "") == row["answer"].replace("/", "")
            assert int(row["steps"]) == result["iters"]
            out.writerow([row["id"], seed, m, pu, elapsed])
