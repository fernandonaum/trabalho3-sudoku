"""Regressões para os exemplos do enunciado e para a comparação pareada."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sudoku.analyze_results import exact_audit, pair
from sudoku.experiments import load_benchmark, run_one
from sudoku.generate_benchmark import all_solutions
from sudoku.kb import build_kb, state_violations, var_index
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state
from sudoku.ltn_solver import solve
from sudoku.maxsat_repair import count_violations, repair
from sudoku.propagation import propagate
from sudoku_9x9 import kb as kb9
from sudoku_9x9.demo import CLASSIC, SOLUTION
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine as LBM9
from sudoku_9x9.ltn_solver import solve as solve9
from sudoku_9x9.maxsat_repair import repair as repair9

EMPTY = [[0] * 4 for _ in range(4)]
ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = load_benchmark(ROOT / "data/sample_boards.csv")
        cls.bench = load_benchmark(ROOT / "data/benchmark.csv")
        cls.solutions = all_solutions()

    def test_all_288_completions_against_cnf(self):
        self.assertEqual(len(set(self.solutions)), 288)
        kb = build_kb(EMPTY)
        for flat in self.solutions:
            board = [flat[i : i + 4] for i in range(0, 16, 4)]
            self.assertEqual(count_violations(board, kb), 0)

    def test_variable_and_state_bounds(self):
        with self.assertRaises(ValueError):
            var_index(0, 1, 1)
        with self.assertRaises(ValueError):
            state_violations([1] * 63, build_kb(EMPTY))

    def test_reference_samples(self):
        audit = exact_audit(self.samples, self.solutions)
        self.assertEqual(audit.valid_completions.tolist(), [1, 1, 0, 1, 0, 2])
        self.assertEqual(audit.min_relaxations.tolist(), [0, 0, 1, 0, 1, 0])
        self.assertEqual(audit.optimal_grids.tolist(), [1, 1, 6, 1, 12, 2])
        self.assertTrue(
            (exact_audit(self.bench, self.solutions).min_relaxations == 0).all()
        )

    def test_readme(self):
        board = self.samples.iloc[0].board
        self.assertEqual(
            board, [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
        )
        kb = build_kb(board)
        for result in [
            solve(board, max_iter=180, seed=1),
            LogicalBoltzmannMachine(kb).solve(board, seed=1),
        ]:
            self.assertEqual(
                result["board"],
                [[1, 4, 2, 3], [3, 2, 4, 1], [2, 3, 1, 4], [4, 1, 3, 2]],
            )
            self.assertEqual(count_violations(result["board"], kb), 0)

    def test_raw_lbm_freezes_clue_bits(self):
        board = self.samples.iloc[2].board
        initial = board_to_state(board, noise=0).reshape(4, 4, 4)
        fixed = np.asarray(board) > 0
        lbm = LogicalBoltzmannMachine(build_kb(board))
        seen = set()
        old = lbm._flip

        def observed(state, bits, j):
            seen.add(j // 4)
            return old(state, bits, j)

        lbm._flip = observed
        r = lbm.solve(board, n_steps=500, n_restarts=1, seed=4)
        self.assertTrue(seen)
        self.assertTrue(all(not fixed.flat[i] for i in seen))
        np.testing.assert_array_equal(r["x"].reshape(4, 4, 4)[fixed], initial[fixed])
        self.assertGreater(r["n_viol"], 0)

    def test_no_move_on_inconsistent_full_board(self):
        b = [[1] * 4 for _ in range(4)]
        result = LogicalBoltzmannMachine(build_kb(b)).solve(b)
        self.assertEqual(result["iters"], 0)
        self.assertFalse(result["converged"])
        self.assertEqual(result["board"], b)

    def test_greedy_and_degree_disagree(self):
        b = self.bench.iloc[29].board
        before = [r[:] for r in b]
        degree, greedy = [
            run_one(b, "ltn+maxsat:" + h, max_repairs=1, return_detail=True)[1]
            for h in ("degree", "greedy")
        ]
        self.assertEqual(degree["removed_clues"], [(1, 3, 1)])
        self.assertEqual(greedy["removed_clues"], [(1, 1, 2)])
        trials = greedy["history"][0]["greedy_trials"]
        self.assertEqual([t["n_viol"] for t in trials], [0, 4])
        self.assertEqual([t["seed"] for t in trials], [1, 1])
        self.assertEqual(greedy["solver_calls"], 1 + len(trials))
        self.assertEqual(
            greedy["iters"],
            greedy["history"][0]["solver_iters"] + sum(t["iters"] for t in trials),
        )
        self.assertTrue(greedy["solved"])
        self.assertFalse(greedy["solved_original"])
        self.assertEqual(b, before)

    def test_no_candidate_and_incomplete_proposal(self):
        r = repair(EMPTY, lambda b: {"board": [[1] * 4 for _ in range(4)]})
        self.assertEqual(r["status"], "sem_pista_candidata")
        self.assertFalse(r["solved"])
        with self.assertRaises(ValueError):
            repair(EMPTY, lambda b: {"board": b})

    def test_pairing_uses_keys_even_if_shuffled(self):
        rows = []
        for i, m in ((0, "ltn"), (1, "ltn"), (1, "lbm"), (0, "lbm")):
            rows.append(
                dict(
                    board_idx=i,
                    seed=0,
                    method=m,
                    board=str(i),
                    time=0.1,
                    n_viol=0,
                    solved=True,
                    difficulty="easy",
                )
            )
        self.assertEqual(pair(pd.DataFrame(rows)).different_cells.tolist(), [0, 0])

    def test_propagation_certificates(self):
        for i in [2, 4]:
            board = self.samples.iloc[i].board
            clauses = build_kb(board)
            result = propagate(board)
            self.assertEqual(result["status"], "contradicao")
            known = {}
            for step in result["trace"]:
                r, c, k, sign = step["literal"]
                clause = clauses[step["clause"]]
                self.assertEqual(
                    [lit for lit in clause if known.get(lit[:3]) != -lit[3]],
                    [(r, c, k, sign)],
                )
                known[r, c, k] = sign
            self.assertTrue(
                all(known[lit[:3]] == -lit[3] for lit in clauses[result["conflict"]])
            )
        self.assertEqual(propagate(EMPTY)["status"], "indeterminado")

    def test_classic_9x9_by_unit_propagation(self):
        out = propagate(CLASSIC, kb9)
        self.assertEqual(out["status"], "resolvido")
        self.assertEqual(len(out["trace"]), 729)
        self.assertEqual(count_violations(out["board"], kb9.build_kb(CLASSIC)), 0)

    def test_9x9_real_repair(self):
        bad = [r[:] for r in SOLUTION]
        bad[0][0] = 2
        r = repair9(bad, lambda b: solve9(b, max_iter=100, seed=42), max_iter=1)
        self.assertEqual(r["removed_clues"], [(1, 1, 2)])
        self.assertEqual((r["n_viol"], r["original_n_viol"]), (0, 1))
        self.assertEqual(LBM9(kb9.build_kb(bad)).solve(bad)["iters"], 0)
