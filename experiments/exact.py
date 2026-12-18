"""Branch-value audit. Mode 0 checks conflicts only, 1 propagates units, 2 presets clue bits."""

from .puzzles import k4, k9, main4, orig, sweep
import csv


def solve(board, rule):
    """Uma decisão por valor tentado. A fila só reavalia cláusulas incidentes."""
    n = len(board)
    k = k4 if n == 4 else k9
    m = n**3
    clauses = [
        [sign * k.var_index(r, c, d) for r, c, d, sign in cl]
        for cl in k.build_kb(board)
    ]
    inc = [[] for _ in range(m + 1)]
    for cl in clauses:
        for x in cl:
            inc[abs(x)].append(cl)
    dec, conf, split = 0, 0, 0

    def dfs(a, todo):
        nonlocal dec, conf, split
        while todo:
            cl = todo.pop()
            free = 0
            for lit in cl:
                v = a[abs(lit)]
                if not v:
                    if free:
                        break
                    free = lit
                elif (v == 1) == (lit > 0):
                    break
            else:
                if not free:
                    conf += 1
                    return False
                if rule == 1:
                    a[abs(free)] = 1 if free > 0 else -1
                    todo.extend(inc[abs(free)])
        try:
            i = a.index(0, 1)
        except ValueError:
            return True
        split += 1
        for sign in (1, -1):
            if dec >= 20000:
                raise TimeoutError
            new = a.copy()
            new[i] = sign
            dec += 1
            if dfs(new, inc[i].copy()):
                return True
        return False

    start = [0] * (m + 1)
    if rule == 2:
        for i in range(n):
            for j in range(n):
                digit = board[i][j]
                if digit:
                    for d in range(n):
                        start[(i * n + j) * n + d + 1] = 1 if d + 1 == digit else -1
    try:
        status = "SAT" if dfs(start, clauses.copy() if rule else []) else "UNSAT"
    except TimeoutError:
        status = "cap"
    return dec, conf, split, status


def run(folder):
    with (folder / "dpll.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["group", "id", "up", "decisions", "conflicts", "nodes", "status"])
        for g, seq in [
            ("B", main4("benchmark")),
            ("A", main4("sample_boards")),
            ("base", orig()),
            ("sweep", sweep()),
        ]:
            for a, b in seq:
                for rule in (0, 1, 2):
                    w.writerow([g, a, rule, *solve(b, rule)])
