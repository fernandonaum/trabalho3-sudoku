"""Reparo heurístico MaxSAT: R1–R4 rígidas; somente R5 pode ser removida."""

import random
import time
from collections import Counter

from . import kb as kb4


def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return None
    return bool((cell == k) == (sign == 1))


def clause_satisfied(board, clause):
    return any(_eval_literal(board, lit) is True for lit in clause)


def violated_clauses(board, clauses):
    # Atribuição parcial: desconhecido não equivale a falso.
    return [
        i
        for i, cl in enumerate(clauses)
        if all(_eval_literal(board, lit) is False for lit in cl)
    ]


def count_violations(board, clauses):
    return len(violated_clauses(board, clauses))


def _cells_of_clause(clause):
    return sorted({(r, c) for r, c, _, _ in clause})


def _degrees(board, clauses, violadas):
    return Counter(
        cell
        for i in violadas
        for cell in _cells_of_clause(clauses[i])
        if board[cell[0] - 1][cell[1] - 1]
    )


def heuristic_degree(board, clauses, violadas, k=1):
    d = _degrees(board, clauses, violadas)
    return sorted(d, key=lambda cell: (-d[cell], cell))[:k]


def heuristic_random(board, clauses, violadas, k=1, rng=None):
    rng = random.Random() if rng is None else rng
    candidates = sorted(_degrees(board, clauses, violadas))
    return rng.sample(candidates, min(k, len(candidates)))


def _copy(board):
    return [list(row) for row in board]


def _validate_result(result, rules):
    rules.validate_board(result["board"])
    if any(0 in row for row in result["board"]):
        raise ValueError("O solver deve retornar uma atribuição completa.")


def heuristic_greedy(
    board,
    clauses,
    violadas,
    k=1,
    proposal=None,
    *,
    solver_fn=None,
    original=None,
    trials=None,
    deadline=None,
    rules=kb4,
):
    """Testa cada remoção por reinferência, sem pontuar a grade parcial.

    O argumento proposal é aceito por compatibilidade. O escore usa somente
    saídas completas. Em caso de empate preserva-se a KB original e depois
    a ordem lexicográfica. A execução selecionada pode ser reutilizada.
    """
    if solver_fn is None:
        from .ltn_solver import solve

        def solver_fn(b):
            return solve(b, max_iter=180, deadline=deadline)

    original = clauses if original is None else original
    active, chosen = _copy(board), []
    for _ in range(k):
        candidates = sorted(_degrees(active, clauses, violadas))
        if not candidates:
            break
        best = None
        for cell in candidates:
            if deadline is not None and time.perf_counter() >= deadline:
                return chosen
            r, c = cell
            attempt = _copy(active)
            attempt[r - 1][c - 1] = 0
            reduced = rules.build_kb(attempt)
            result = solver_fn(_copy(attempt))
            _validate_result(result, rules)
            v = violated_clauses(result["board"], reduced)
            score = (len(v), count_violations(result["board"], original), cell)
            trial = dict(
                cell=cell,
                n_viol=score[0],
                original_n_viol=score[1],
                iters=result.get("iters", 0),
                board=result["board"],
                seed=result.get("seed"),
                selected=False,
                solver_trace=result.get("trace", []),
            )
            if trials is not None:
                trials.append(trial)
            if best is None or score < best[0]:
                best = score, attempt, reduced, v, result, trial
        score, active, clauses, violadas, winner, trial = best
        chosen.append(score[-1])
        trial["selected"] = True
        if trials is not None:
            trial["_winner"] = winner
        if not violadas:
            break
    return chosen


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
    *,
    rules=kb4,
):
    """Laço MaxSAT heurístico. O custo inclui todos os testes do greedy."""
    rules.validate_board(board)
    if heuristic not in HEURISTICS or max_iter < 0 or k_reset < 1:
        raise ValueError("Parâmetros de reparo inválidos")
    active = _copy(board)
    original = rules.build_kb(board)
    if clauses is not None and clauses != original:
        raise ValueError("KB inicial deve corresponder ao tabuleiro")
    rng = random.Random(seed)
    history, removed = [], []
    total = calls = 0
    pending = None

    def invoke(b):
        nonlocal total, calls
        out = solver_fn(_copy(b))
        _validate_result(out, rules)
        total += out.get("iters", 0)
        calls += 1
        return out

    for i in range(max_iter + 1):
        kb = rules.build_kb(active)
        result = pending if pending is not None else invoke(active)
        pending = None
        s = result["board"]
        violations = violated_clauses(s, kb)
        resets, trials = [], []
        if not violations:
            status = "resolvido"
        elif deadline is not None and time.perf_counter() >= deadline:
            status = "timeout"
        elif i == max_iter:
            status = "limite"
        else:
            if heuristic == "greedy":
                resets = heuristic_greedy(
                    active,
                    kb,
                    violations,
                    k_reset,
                    solver_fn=invoke,
                    original=original,
                    trials=trials,
                    deadline=deadline,
                    rules=rules,
                )
                # A melhor proposta já foi calculada e entra na próxima
                # rodada sem repetir o sorteio nem contabilizar custo duplo.
                for trial in trials:
                    if trial["selected"]:
                        pending = trial.pop("_winner")
                        trial.pop("solver_trace")  # já incluído na próxima rodada
            elif heuristic == "random":
                resets = heuristic_random(active, kb, violations, k_reset, rng)
            else:
                resets = heuristic_degree(active, kb, violations, k_reset)
            if not resets:
                status = (
                    "timeout"
                    if deadline is not None and time.perf_counter() >= deadline
                    else "sem_pista_candidata"
                )
        history.append(
            {
                "iter": i,
                "n_viol": len(violations),
                "violated_indices": violations,
                "violated_rules": dict(Counter(rules.rule_of(j) for j in violations)),
                "reset_cells": resets,
                "board": s,
                "active_board": _copy(active),
                "solver_trace": result.get("trace", []),
                "solver_iters": result.get("iters", 0),
                "solver_seed": result.get("seed"),
                "best_iter": result.get("best_iter"),
                "best_restart": result.get("best_restart"),
                "greedy_trials": trials,
                "degrees": [
                    {"cell": cell, "degree": d}
                    for cell, d in sorted(_degrees(active, kb, violations).items())
                ],
            }
        )
        if verbose:
            print(f"{heuristic} it={i} violações={len(violations)} reset={resets}")
        if not resets:
            break
        for r, c in resets:
            removed.append((r, c, active[r - 1][c - 1]))
            active[r - 1][c - 1] = 0
    original_v = count_violations(s, original)
    return {
        "solved": not violations,
        "solved_original": original_v == 0,
        "board": s,
        "n_repairs": len(removed),
        "repair_rounds": len(history) - 1,
        "removed_clues": removed,
        "history": history,
        "n_viol": len(violations),
        "original_n_viol": original_v,
        "iters": total,
        "solver_calls": calls,
        "status": status,
        "active_board": active,
    }
