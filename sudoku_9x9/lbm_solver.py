"""LBM lógica para Sudoku 9×9, com simulated annealing de Metropolis-Hastings."""

from __future__ import annotations

import math
import time

import numpy as np

from .kb import N_VARS, N, validate_board, var_index


class LogicalBoltzmannMachine:
    def __init__(self, clauses, lam=10.0):
        if lam <= 0:
            raise ValueError("lambda deve ser positivo")
        self.clauses, self.lam = clauses, lam
        self._clause_idx = [
            [(var_index(r, c, k) - 1, sign) for r, c, k, sign in clause]
            for clause in clauses
        ]
        self._all = (1 << len(clauses)) - 1
        self._pos, self._neg = [0] * N_VARS, [0] * N_VARS
        for j, clause in enumerate(self._clause_idx):
            for i, sign in clause:
                (self._pos if sign == 1 else self._neg)[i] |= 1 << j

    @staticmethod
    def _add(bits, mask):
        out, carry = [], mask
        for old in bits:
            out.append(old ^ carry)
            carry = old & carry
        if carry:
            raise OverflowError(
                "Contador de literais excedeu o número de planos binários."
            )
        return tuple(out)

    @staticmethod
    def _sub(bits, mask):
        out, borrow = [], mask
        for old in bits:
            out.append(old ^ borrow)
            borrow = (~old) & borrow
        if borrow:
            raise ArithmeticError("Contagem de literais inconsistente.")
        return tuple(out)

    def _counts(self, state):
        bits = (0, 0, 0, 0)  # quatro planos cobrem até 15 literais satisfeitos/cláusula
        for j in range(N_VARS):
            bits = self._add(bits, self._pos[j] if (state >> j) & 1 else self._neg[j])
        return bits

    def _flip(self, state, bits, j):
        old = (state >> j) & 1
        remove, add = (
            (self._pos[j], self._neg[j]) if old else (self._neg[j], self._pos[j])
        )
        return state ^ (1 << j), self._add(self._sub(bits, remove), add)

    def _viol(self, bits):
        satisfied = 0
        for plane in bits:
            satisfied |= plane
        return (self._all & ~satisfied).bit_count()

    def n_violations(self, x):
        state = sum(int(v) << i for i, v in enumerate(x))
        return self._viol(self._counts(state))

    def energy(self, x):
        return self.lam * self.n_violations(x)

    def sample(
        self,
        x_init,
        n_steps=20000,
        tau_init=5.0,
        tau_final=2.0,
        rng=None,
        deadline=None,
        free_cells=None,
    ):
        if n_steps < 1 or not 0 < tau_final <= tau_init:
            raise ValueError("Parâmetros de SA inválidos")
        rng = np.random.default_rng() if rng is None else rng
        if len(x_init) != 729 or not np.isin(x_init, (0, 1)).all():
            raise ValueError("Estado inicial inválido")
        state = sum(int(v) << i for i, v in enumerate(x_init))
        bits = self._counts(state)
        v = self._viol(bits)
        best, best_v = state, v
        trace = [(0, self.lam * v, v)]
        # O domínio é fixo durante a cadeia. A proposta inversa tem a
        # mesma probabilidade, inclusive quando se invertem dois bits.
        if (free_cells is not None and not len(free_cells)) or v == 0:
            return np.asarray(x_init, dtype=np.int8).copy(), self.lam * v, trace
        if free_cells is None:
            indices = rng.integers(0, 729, size=n_steps)
        else:
            cells = rng.choice(free_cells, size=n_steps)
            indices = 9 * cells + rng.integers(0, 9, size=n_steps)
        offsets = rng.integers(1, N, size=n_steps)
        paired, draws = rng.random(n_steps) < 0.75, rng.random(n_steps)
        ratio = tau_final / tau_init
        for t, (j, offset, pair, draw) in enumerate(
            zip(indices, offsets, paired, draws), 1
        ):
            if best_v == 0:
                break
            if (
                t % 128 == 1
                and deadline is not None
                and time.perf_counter() >= deadline
            ):
                break
            j = int(j)
            new_state, new_bits = self._flip(state, bits, j)
            if pair:
                cell_start = (j // N) * N
                k = cell_start + (j + int(offset)) % N
                new_state, new_bits = self._flip(new_state, new_bits, k)
            new_v = self._viol(new_bits)
            delta = self.lam * (new_v - v)
            tau = tau_init * ratio ** ((t - 1) / max(1, n_steps - 1))
            if delta <= 0 or draw < math.exp(-delta / tau):
                state, bits, v = new_state, new_bits, new_v
            if v < best_v:
                best, best_v = state, v
            trace.append((t, self.lam * v, v))
        x = np.array([(best >> i) & 1 for i in range(N_VARS)], dtype=np.int8)
        return x, self.lam * best_v, trace

    def solve(
        self,
        board,
        n_restarts=3,
        n_steps=20000,
        seed=0,
        deadline=None,
        *,
        tau_init=5.0,
        tau_final=2.0,
        freeze_clues=True,
    ):
        """Amostra condicionado às pistas ativas. O modo livre serve à ablação."""
        from .maxsat_repair import count_violations

        validate_board(board)
        if n_restarts < 1:
            raise ValueError("n_restarts deve ser positivo")
        rng, best, trace, total = np.random.default_rng(seed), None, [], 0
        available = np.asarray(board).ravel() == 0
        free_cells = np.flatnonzero(available) if freeze_clues else None
        for restart in range(n_restarts):
            x, energy, tr = self.sample(
                board_to_state(board, noise=0.05, rng=rng),
                n_steps=n_steps,
                rng=rng,
                deadline=deadline,
                tau_init=tau_init,
                tau_final=tau_final,
                free_cells=free_cells,
            )
            total += tr[-1][0]
            trace.extend(
                {"restart": restart, "step": t, "energy": e, "n_viol": v}
                for t, e, v in tr
            )
            decoded = state_to_board(x, board)
            raw_viol = self.n_violations(x)
            board_viol = count_violations(decoded, self.clauses)
            result = {
                "x": x,
                "board": decoded,
                "energy": energy,
                "n_viol": raw_viol,
                "board_n_viol": board_viol,
                "best_restart": restart,
            }
            if best is None or (energy, board_viol) < (
                best["energy"],
                best["board_n_viol"],
            ):
                best = result
            if not np.any(available) and freeze_clues:
                break
            if raw_viol == 0 or (
                deadline is not None and time.perf_counter() >= deadline
            ):
                break
        return {
            **best,
            "iters": total,
            "converged": best["n_viol"] == 0,
            "trace": trace,
        }


def board_to_state(board, noise=0.1, rng=None):
    validate_board(board)
    if not 0 <= noise <= 1:
        raise ValueError("O ruído deve estar em [0,1].")
    rng = np.random.default_rng() if rng is None else rng
    values = np.asarray(board, dtype=int).reshape(-1)
    fixed = values > 0
    choices = np.where(fixed, values, rng.integers(1, N + 1, N * N)) - 1
    x = np.zeros((N * N, N), dtype=np.int8)
    x[np.arange(N * N), choices] = 1
    flips = (rng.random((N * N, N)) < noise) & (~fixed[:, None])
    return (x ^ flips).reshape(-1)


def state_to_board(x, original):
    validate_board(original)
    guess = np.asarray(x).reshape(N, N, N).argmax(axis=-1) + 1
    return np.where(np.asarray(original) > 0, original, guess).astype(int).tolist()
