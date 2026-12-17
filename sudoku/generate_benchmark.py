"""Gera benchmark reprodutível; dificuldade operacional = número de pistas.
Enumeração exclusivamente para auditar dados, nunca para os solvers.
"""

import csv
import itertools
import random
from pathlib import Path


def all_solutions():
    rows = list(itertools.permutations(range(1, 5)))
    result = []
    for board in itertools.product(rows, repeat=4):
        if any(len({row[j] for row in board}) != 4 for j in range(4)):
            continue
        if any(
            len({board[r][col] for r in (i, i + 1) for col in (j, j + 1)}) != 4
            for i in (0, 2)
            for j in (0, 2)
        ):
            continue
        result.append(tuple(itertools.chain.from_iterable(board)))
    return result


def generate(path, seed=2026):
    rng = random.Random(seed)
    solutions = all_solutions()
    seen = set()
    records = []
    for difficulty, counts in [
        ("easy", (9, 10, 11)),
        ("medium", (6, 7, 8)),
        ("hard", (4, 5)),
    ]:
        for i in range(10):
            while True:
                solution = rng.choice(solutions)
                clues = set(rng.sample(range(16), counts[i % len(counts)]))
                board = tuple(v if j in clues else 0 for j, v in enumerate(solution))
                if board not in seen:
                    break
            seen.add(board)
            n = sum(
                all(not v or v == s[j] for j, v in enumerate(board)) for s in solutions
            )
            records.append((board, difficulty, n))
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([*b, d] for b, d, n in records)
    with open(
        Path(path).with_name("benchmark_metadata.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow(["board_idx", "difficulty", "clues", "valid_completions"])
        w.writerows(
            (i, d, sum(v > 0 for v in b), n) for i, (b, d, n) in enumerate(records)
        )


if __name__ == "__main__":
    generate(Path("data/benchmark.csv"))
