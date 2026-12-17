import unittest

import numpy as np
import torch

from sudoku_9x9.kb import (
    FAMILY_SIZE,
    N_VARS,
    block_cells,
    build_kb,
    state_violations,
    var_index,
)
from sudoku_9x9.lbm_solver import (
    LogicalBoltzmannMachine,
    board_to_state,
)
from sudoku_9x9.ltn_solver import (
    LTNSudoku,
    compute_R1,
    compute_R2,
    compute_R3,
    compute_R4,
)
from sudoku_9x9.ltn_solver import solve as solve_ltn
from sudoku_9x9.maxsat_repair import HEURISTICS, count_violations, repair

SOLUTION = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    [4, 5, 6, 7, 8, 9, 1, 2, 3],
    [7, 8, 9, 1, 2, 3, 4, 5, 6],
    [2, 1, 4, 3, 6, 5, 8, 9, 7],
    [3, 6, 5, 8, 9, 7, 2, 1, 4],
    [8, 9, 7, 2, 1, 4, 3, 6, 5],
    [5, 3, 1, 6, 4, 2, 9, 7, 8],
    [6, 4, 2, 9, 7, 8, 5, 3, 1],
    [9, 7, 8, 5, 3, 1, 6, 4, 2],
]


class Sudoku9x9Tests(unittest.TestCase):
    def test_kb_counts_and_solution(self):
        kb = build_kb(SOLUTION)
        self.assertEqual(N_VARS, 729)
        self.assertEqual(FAMILY_SIZE, 2997)
        self.assertEqual(len(kb), 11988 + 81)
        self.assertEqual(
            block_cells(1),
            [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)],
        )
        self.assertEqual(var_index(9, 9, 9), 729)
        self.assertEqual(count_violations(SOLUTION, kb), 0)

    def test_ltn_grounded_rules(self):
        model = LTNSudoku()
        target = torch.as_tensor(SOLUTION)
        with torch.no_grad():
            model.x_tensor.fill_(-12.0)
            for r in range(9):
                for c in range(9):
                    model.x_tensor[r, c, target[r, c] - 1] = 12.0
        for rule in (
            compute_R1(model.x),
            compute_R2(model.x),
            compute_R3(model.x),
            compute_R4(model.x_block),
        ):
            self.assertGreater(float(rule.detach()), 0.99)

    def test_ltn_and_lbm_on_complete_and_near_complete_boards(self):
        ltn = solve_ltn(SOLUTION, max_iter=2, seed=7)
        self.assertTrue(ltn["converged"])
        self.assertEqual(ltn["board"], SOLUTION)
        kb = build_kb(SOLUTION)
        lbm = LogicalBoltzmannMachine(kb)
        x = board_to_state(SOLUTION, noise=0, rng=np.random.default_rng(4))
        self.assertEqual(lbm.energy(x), 0)
        result = lbm.solve(SOLUTION, n_restarts=1, n_steps=5, seed=2)
        self.assertEqual(result["board"], SOLUTION)
        self.assertEqual(result["n_viol"], 0)

        puzzle = [row[:] for row in SOLUTION]
        puzzle[8][8] = 0
        ltn_partial = solve_ltn(puzzle, max_iter=100, seed=42)
        self.assertTrue(ltn_partial["converged"])
        self.assertEqual(ltn_partial["board"], SOLUTION)
        partial_kb = build_kb(puzzle)
        partial_lbm = LogicalBoltzmannMachine(partial_kb)
        lbm_partial = partial_lbm.solve(puzzle, n_restarts=2, n_steps=4000, seed=42)
        self.assertEqual(lbm_partial["board"], SOLUTION)
        self.assertEqual(lbm_partial["n_viol"], 0)
        self.assertEqual(lbm_partial["board_n_viol"], 0)

        rng = np.random.default_rng(123)
        for _ in range(3):
            state = rng.integers(0, 2, 729, dtype=np.int8)
            self.assertEqual(
                partial_lbm.n_violations(state),
                len(state_violations(state, partial_kb)),
            )

    def test_repair_heuristics(self):
        alt = [row[:] for row in SOLUTION]
        for row in alt:
            row[0], row[1] = row[1], row[0]
        bad = [[0] * 9 for _ in range(9)]
        bad[0][0], bad[0][1] = 1, 1
        for heuristic in HEURISTICS:

            def controlled(active):
                chosen = SOLUTION if active[0][0] else alt
                return {
                    "board": [
                        [active[r][c] or chosen[r][c] for c in range(9)]
                        for r in range(9)
                    ],
                    "iters": 1,
                }

            result = repair(
                bad, controlled, heuristic=heuristic, max_iter=2, seed=5, verbose=False
            )
            self.assertTrue(result["solved"], heuristic)
            self.assertEqual(result["n_repairs"], 1, heuristic)
            self.assertEqual(result["original_n_viol"], 1, heuristic)
            self.assertEqual(
                count_violations(result["board"], build_kb(result["active_board"])), 0
            )


if __name__ == "__main__":
    unittest.main()
