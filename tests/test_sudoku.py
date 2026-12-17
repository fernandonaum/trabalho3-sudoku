import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sudoku.experiments import load_benchmark
from sudoku.kb import build_kb, state_violations, var_index, write_cnf
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state, state_to_board
from sudoku.ltn_solver import (
    LTNSudoku,
    compute_R1,
    compute_R2,
    compute_R3,
    compute_R4,
    forall,
    ltn_loss,
    solve,
)
from sudoku.maxsat_repair import HEURISTICS, count_violations, repair

EMPTY = [[0] * 4 for _ in range(4)]
SOL = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]


class SudokuTests(unittest.TestCase):
    def test_kb(self):
        kb = build_kb(EMPTY)
        self.assertEqual(len(kb), 448)
        for i in range(4):
            group = kb[i * 112 : (i + 1) * 112]
            self.assertEqual(sum(len(cl) == 4 for cl in group), 16)
            self.assertEqual(sum(len(cl) == 2 for cl in group), 96)
        self.assertEqual(len(build_kb(SOL)), 464)
        self.assertEqual(
            len(
                set(
                    var_index(r, c, k)
                    for r in range(1, 5)
                    for c in range(1, 5)
                    for k in range(1, 5)
                )
            ),
            64,
        )
        self.assertEqual(count_violations(SOL, build_kb(SOL)), 0)
        self.assertRaises(ValueError, build_kb, [[5] * 4] * 4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "kb.cnf"
            write_cnf(kb, path)
            self.assertEqual(path.read_text().splitlines()[0], "p cnf 64 448")

    def test_rules(self):
        m = LTNSudoku()
        with torch.no_grad():
            m.x_tensor.copy_(
                torch.tensor(board_to_state(SOL, 0)).reshape(4, 4, 4) * 24.0 - 12.0
            )
        for fn in [compute_R1, compute_R2, compute_R3]:
            self.assertGreater(float(fn(m.x).detach()), 0.999)
        self.assertGreater(float(compute_R4(m.x_block).detach()), 0.999)
        loss, sat = ltn_loss(m, SOL)
        self.assertGreaterEqual(float(sat.detach()), 0.99)
        loss.backward()
        self.assertTrue(torch.isfinite(m.x_tensor.grad).all())
        self.assertTrue(solve(SOL, max_iter=10)["converged"])

        # R1 atinge satisfação plena exatamente nos quatro casos one-hot.
        indices = torch.arange(4)
        for mask in range(16):
            values = torch.tensor([(mask >> i) & 1 for i in range(4)], dtype=torch.float)
            score = compute_R1(lambda r, c, k: values[k], *([indices] * 5))
            self.assertEqual(float(score) > 0.9999, mask.bit_count() == 1)

        # Verifica a versão vetorizada usada no treinamento em graus fracionários.
        with torch.no_grad():
            m.x_tensor.copy_(torch.linspace(-3, 3, 64).reshape(4, 4, 4))
        explicit = forall(torch.stack([
            compute_R1(m.x), compute_R2(m.x), compute_R3(m.x), compute_R4(m.x_block)
        ]))
        _, batched = ltn_loss(m, EMPTY)
        torch.testing.assert_close(explicit, batched)
        grad_explicit = torch.autograd.grad(explicit, m.x_tensor)[0]
        grad_batched = torch.autograd.grad(batched, m.x_tensor)[0]
        torch.testing.assert_close(grad_explicit, grad_batched)
        self.assertGreater(grad_batched.abs().sum().item(), 0)

    def test_energy(self):
        kb = build_kb(SOL)
        lbm = LogicalBoltzmannMachine(kb)
        rng = np.random.default_rng(13)
        x = board_to_state(SOL, 0, rng)
        self.assertEqual(lbm.energy(x), 0)
        self.assertEqual(state_to_board(x, EMPTY), SOL)
        for _ in range(20):
            x = rng.integers(0, 2, 64)
            st = sum(int(v) << i for i, v in enumerate(x))
            bits = lbm._counts(st)
            self.assertEqual(lbm._viol(bits), len(state_violations(x, kb)))
            j = int(rng.integers(64))
            st, bits = lbm._flip(st, bits, j)
            x[j] ^= 1
            self.assertEqual(lbm._viol(bits), lbm.n_violations(x))
            self.assertEqual(lbm.energy(x), 10 * lbm.n_violations(x))
        result = lbm.solve(SOL, n_steps=10, seed=0)
        self.assertEqual(result["energy"], 0)

    def test_repair(self):
        bad = [r[:] for r in SOL]
        bad[0][0] = 2
        for h in HEURISTICS:

            def controlled(b):
                return {
                    "board": [
                        [b[r][c] or SOL[r][c] for c in range(4)] for r in range(4)
                    ],
                    "iters": 1,
                }

            r = repair(bad, controlled, heuristic=h, max_iter=16, verbose=False)
            self.assertTrue(r["solved"])
            self.assertGreaterEqual(r["n_repairs"], 1)
            self.assertEqual(r["original_n_viol"], 1)
            self.assertEqual(
                count_violations(r["board"], build_kb(r["active_board"])), 0
            )

    def test_real_inconsistent(self):
        bad = [r[:] for r in SOL]
        bad[0][0] = 2
        r = repair(
            bad,
            lambda b: solve(b, max_iter=180, seed=0),
            heuristic="degree",
            max_iter=3,
            verbose=False,
        )
        self.assertTrue(r["solved"])
        self.assertEqual(r["n_repairs"], 1)
        self.assertEqual(r["original_n_viol"], 1)
        self.assertEqual(r["removed_clues"], [(1, 1, 2)])

    def test_benchmark(self):
        df = load_benchmark(Path("data/benchmark.csv"))
        self.assertEqual(
            df.difficulty.value_counts().to_dict(),
            {"easy": 10, "medium": 10, "hard": 10},
        )
        self.assertEqual(len({str(b) for b in df.board}), 30)


if __name__ == "__main__":
    unittest.main()
