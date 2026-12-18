"""Count completions on the original clues up to a limit of two.
Independent audit using cell-based backtracking, not used by any solver.
"""

import csv
from math import isqrt
from .puzzles import encode


def solutions(board, limit=2):
    n = len(board)
    side = isqrt(n)
    digits = set(range(1, n + 1))
    assert side**2 == n
    cells = [r[:] for r in board]
    rows = [set() for _ in cells]
    cols = [set() for _ in cells]
    blocks = [set() for _ in cells]
    answers = []

    def groups(i, j):
        return rows[i], cols[j], blocks[i // side * side + j // side]

    for i, row in enumerate(cells):
        for j, d in enumerate(row):
            if d:
                for used in groups(i, j):
                    if d in used:
                        return []
                    used.add(d)

    def visit():
        if len(answers) >= limit:
            return
        options = None
        for i, row in enumerate(cells):
            for j, d in enumerate(row):
                if d == 0:
                    allowed = digits.difference(*groups(i, j))
                    if not allowed:
                        return
                    if options is None or len(allowed) < len(options[2]):
                        options = i, j, allowed
        if options is None:
            answers.append([r[:] for r in cells])
            return
        i, j, allowed = options
        for d in sorted(allowed):
            cells[i][j] = d
            for used in groups(i, j):
                used.add(d)
            visit()
            for used in groups(i, j):
                used.remove(d)
            cells[i][j] = 0
            if len(answers) >= limit:
                break

    visit()
    return answers


def run(folder):
    grids = solutions([[0] * 4 for _ in range(4)], limit=289)
    assert len(grids) == 288
    with open(folder / "multiplicity.csv", "w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            ["n", "id", "closed", "solutions_capped_at_2", "solution_1", "solution_2"]
        )
        for n in (4, 9):
            with open(folder / f"pairs{n}.csv", newline="") as data:
                inputs = {r["id"]: r for r in csv.DictReader(data)}
            for name, row in inputs.items():
                b = [list(map(int, s)) for s in row["original"].split("/")]
                a = solutions(b)
                assert a and (len(a) == 1 or row["closed"] == "0")
                w.writerow(
                    [
                        n,
                        name,
                        row["closed"],
                        len(a),
                        encode(a[0]),
                        encode(a[1]) if len(a) > 1 else "",
                    ]
                )
    with open("data/sample_boards.csv", newline="") as data:
        for i, row in enumerate(csv.reader(data)):
            b = list(map(int, row[:16]))
            costs = [
                sum(x != y and y != 0 for x, y in zip(sum(g, []), b)) for g in grids
            ]
            print(
                "A%d" % i,
                "min. edits",
                min(costs),
                "optimal grids",
                costs.count(min(costs)),
            )
