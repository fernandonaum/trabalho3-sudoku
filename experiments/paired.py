"""Experimento pareado. Pré-processamento opcional, validação sempre na entrada original."""

import csv
from itertools import product

import torch

from sudoku.ltn_solver import solve as ltn4
from sudoku.lbm_solver import LogicalBoltzmannMachine as lbm4
from sudoku.maxsat_repair import count_violations
from sudoku.propagation import propagate
from sudoku_9x9.ltn_solver import solve as ltn9
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine as lbm9
from .puzzles import encode, k4, k9, main4, orig, sweep


def blanks(board):
    return sum(row.count(0) for row in board)


def run(n, folder):
    torch.set_num_threads(1)
    if n == 9:
        kb, ltn, lbm, seq = k9, ltn9, lbm9, [*orig(), *sweep()]
    elif n == 4:
        kb, ltn, lbm, seq = k4, ltn4, lbm4, list(main4("benchmark"))
    else:
        raise ValueError("Dimensão inválida")
    assert len({encode(board) for _, board in seq}) == len(seq)
    with (folder / f"pairs{n}.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "id n blanks original propagated added closed method seed pu ok steps violations answer".split()
        )
        for key, board in seq:
            clauses = kb.build_kb(board)
            result = propagate(board, kb)
            if result["status"] == "contradicao":
                raise ValueError(f"Grade inconsistente no conjunto pareado: {key}")
            inferred = result["board"]
            row = [
                key,
                n,
                blanks(board),
                encode(board),
                encode(inferred),
                blanks(board) - blanks(inferred),
                int(not blanks(inferred)),
            ]
            for seed, pu, method in product(range(3), range(2), ("ltn", "lbm")):
                start = [r[:] for r in (inferred if pu else board)]
                if method == "ltn":
                    answer = ltn(start, max_iter=180, seed=seed)
                else:
                    answer = lbm(kb.build_kb(start)).solve(
                        start, seed=seed, n_restarts=3, n_steps=20000
                    )
                assert not blanks(answer["board"])
                nv = count_violations(answer["board"], clauses)
                writer.writerow(
                    row
                    + [
                        method,
                        seed,
                        pu,
                        int(nv == 0),
                        answer["iters"],
                        nv,
                        encode(answer["board"]),
                    ]
                )
            out.flush()
            print(f"{n}x{n} · {key}", flush=True)
