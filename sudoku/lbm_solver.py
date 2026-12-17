"""LBM: energia da CNF e simulated annealing de Metropolis-Hastings."""

from __future__ import annotations

import math
import time

import numpy as np

from .kb import validate_board, var_index


class LogicalBoltzmannMachine:
    def __init__(self, clauses, lam=10.0):
        if lam <= 0:
            raise ValueError("lambda deve ser positivo")
        self.clauses = clauses
        self.lam = lam
        self._clause_idx = self._precompute()
        self._all = (1 << len(clauses)) - 1
        self._pos = [0] * 64
        self._neg = [0] * 64
        for j, cl in enumerate(self._clause_idx):
            for i, sign in cl:
                (self._pos if sign == 1 else self._neg)[i] |= 1 << j

    def _precompute(self):
        return [
            [(var_index(r, c, k) - 1, sign) for r, c, k, sign in cl]
            for cl in self.clauses
        ]

    def clause_violation(self, x, i):
        return math.prod(
            1 - float(x[j]) if s == 1 else float(x[j]) for j, s in self._clause_idx[i]
        )

    def energy(self, x):
        return self.lam * sum(
            self.clause_violation(x, i) for i in range(len(self.clauses))
        )

    def n_violations(self, x):
        return sum(self.clause_violation(x, i) == 1 for i in range(len(self.clauses)))

    @staticmethod
    def _add(bits, mask):
        a, b, c = bits
        carry = a & mask
        carry2 = b & carry
        return a ^ mask, b ^ carry, c ^ carry2

    @staticmethod
    def _sub(bits, mask):
        a, b, c = bits
        borrow = (~a) & mask
        borrow2 = (~b) & borrow
        return a ^ mask, b ^ borrow, c ^ borrow2

    def _counts(self, state):
        bits = (0, 0, 0)
        for j in range(64):
            bits = self._add(bits, self._pos[j] if (state >> j) & 1 else self._neg[j])
        return bits

    def _flip(self, state, bits, j):
        old = (state >> j) & 1
        remove, add = (
            (self._pos[j], self._neg[j]) if old else (self._neg[j], self._pos[j])
        )
        return state ^ (1 << j), self._add(self._sub(bits, remove), add)

    def _viol(self, bits):
        return (self._all & ~(bits[0] | bits[1] | bits[2])).bit_count()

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
        if len(x_init) != 64 or not np.isin(x_init, (0, 1)).all():
            raise ValueError("Estado inicial inválido")
        state = sum(int(v) << i for i, v in enumerate(x_init))
        bits = self._counts(state)
        v = self._viol(bits)
        best, bv = state, v
        trace = [(0, self.lam * v, v)]
        # Propostas simétricas: flip unitário ou flip de dois bits na mesma célula.
        # A segunda transição permite trocar números sem uma barreira artificial de R1.
        # O domínio é fixo durante a cadeia. A proposta inversa tem a
        # mesma probabilidade, inclusive quando se invertem dois bits.
        if (free_cells is not None and not len(free_cells)) or v == 0:
            return np.asarray(x_init, dtype=np.int8).copy(), self.lam * v, trace
        if free_cells is None:
            indices = rng.integers(0, 64, size=n_steps)
        else:
            cells = rng.choice(free_cells, size=n_steps)
            indices = 4 * cells + rng.integers(0, 4, size=n_steps)
        offsets = rng.integers(1, 4, size=n_steps)
        paired = rng.random(n_steps) < 0.75
        u = rng.random(n_steps)
        ratio = tau_final / tau_init
        for t, (j, offset, pair, draw) in enumerate(
            zip(indices, offsets, paired, u), 1
        ):
            if bv == 0 or (
                t % 128 == 1
                and deadline is not None
                and time.perf_counter() >= deadline
            ):
                break
            j = int(j)
            new, nb = self._flip(state, bits, j)
            if pair:
                k = (j // 4) * 4 + (j + int(offset)) % 4
                new, nb = self._flip(new, nb, k)
            nv = self._viol(nb)
            delta = self.lam * (nv - v)
            tau = tau_init * ratio ** ((t - 1) / max(1, n_steps - 1))
            if delta <= 0 or draw < math.exp(-delta / tau):
                state, bits, v = new, nb, nv
            if v < bv:
                best, bv = state, v
            trace.append((t, self.lam * v, v))
        return (
            np.array([(best >> i) & 1 for i in range(64)], dtype=np.int8),
            self.lam * bv,
            trace,
        )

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
        rng = np.random.default_rng(seed)
        best = None
        trace = []
        total = 0
        available = np.asarray(board).ravel() == 0
        free_cells = np.flatnonzero(available) if freeze_clues else None
        for restart in range(n_restarts):
            x, e, tr = self.sample(
                board_to_state(board, noise=0.05, rng=rng),
                n_steps,
                rng=rng,
                deadline=deadline,
                tau_init=tau_init,
                tau_final=tau_final,
                free_cells=free_cells,
            )
            total += tr[-1][0]
            trace.extend(
                {"restart": restart, "step": t, "energy": en, "n_viol": v}
                for t, en, v in tr
            )
            decoded = state_to_board(x, board)
            nv = count_violations(decoded, self.clauses)
            result = {
                "x": x,
                "board": decoded,
                "energy": e,
                "n_viol": self.n_violations(x),
                "board_n_viol": nv,
                "best_restart": restart,
            }
            if best is None or (e, nv) < (best["energy"], best["board_n_viol"]):
                best = result
            if not np.any(available) and freeze_clues:
                break
            if e == 0 or (deadline is not None and time.perf_counter() >= deadline):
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
    values = np.array(board).reshape(-1)
    fixed = values > 0
    choices = np.where(fixed, values, rng.integers(1, 5, 16)) - 1
    x = np.zeros((16, 4), dtype=np.int8)
    x[np.arange(16), choices] = 1
    flips = (rng.random((16, 4)) < noise) & (~fixed[:, None])
    return (x ^ flips).reshape(-1)


def state_to_board(x, original):
    validate_board(original)
    guess = np.asarray(x).reshape(4, 4, 4).argmax(axis=-1) + 1
    return np.where(np.asarray(original) > 0, original, guess).astype(int).tolist()
