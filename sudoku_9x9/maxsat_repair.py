"""Reutiliza o laço de reparo com a KB e as coordenadas do Sudoku 9×9."""

from sudoku import maxsat_repair as core

from . import kb

count_violations = core.count_violations
violated_clauses = core.violated_clauses
heuristic_degree = core.heuristic_degree
heuristic_random = core.heuristic_random


def heuristic_greedy(
    board, clauses, violated, k=1, proposal=None, *, solver_fn=None, **kwargs
):
    if solver_fn is None:
        from .ltn_solver import solve

        solver_fn = solve
    return core.heuristic_greedy(
        board, clauses, violated, k, proposal, solver_fn=solver_fn, rules=kb, **kwargs
    )


HEURISTICS = {
    "degree": heuristic_degree,
    "random": heuristic_random,
    "greedy": heuristic_greedy,
}


def repair(
    board,
    solver_fn,
    clauses=None,
    heuristic="degree",
    max_iter=10,
    k_reset=1,
    seed=0,
    verbose=False,
    deadline=None,
):
    return core.repair(
        board,
        solver_fn,
        clauses,
        heuristic,
        max_iter,
        k_reset,
        seed,
        verbose,
        deadline,
        rules=kb,
    )
