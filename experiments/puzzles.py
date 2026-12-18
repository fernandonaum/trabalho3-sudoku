"""Inputs as specified in Section 3. Run from the repository root."""

import csv
import random

from sudoku import kb as k4
from sudoku_9x9 import kb as k9
from sudoku_9x9.demo import SOLUTION, cases


def orig():
    for name, board in cases():
        yield name.replace("mask_", "orig").replace("classic_30", "classic"), board


def sweep():
    rng = random.Random(2026)
    for n in range(10, 61, 10):
        for replica in range(5):
            order = rng.sample(range(81), 81)
            b = [r[:] for r in SOLUTION]
            for j in order[:n]:
                b[j // 9][j % 9] = 0
            yield f"{n}_{replica}", b


def main4(name):
    with open("data/" + name + ".csv", newline="") as data:
        for i, row in enumerate(csv.reader(data)):
            yield str(i), [list(map(int, row[j : j + 4])) for j in range(0, 16, 4)]


def encode(board):
    return "/".join("".join(map(str, row)) for row in board)


def decode(value):
    return [list(map(int, row)) for row in value.split("/")]
