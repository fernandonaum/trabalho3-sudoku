"""Base de conhecimento proposicional para Sudoku 9×9 (blocos 3×3)."""

from itertools import combinations
from math import comb
from numbers import Integral

N = 9
BLOCK = 3
N_VARS = N**3
GROUP_CLAUSES = 1 + comb(N, 2)
FAMILY_SIZE = N * N * GROUP_CLAUSES
Literal = tuple[int, int, int, int]
Clause = list[Literal]


def validate_board(board):
    if len(board) != N or any(len(row) != N for row in board):
        raise ValueError("O tabuleiro deve ter 9 linhas e 9 colunas.")
    if any(
        not isinstance(v, Integral) or not 0 <= v <= N for row in board for v in row
    ):
        raise ValueError("Use inteiros de 0 a 9.")


def block_cells(block):
    if not 1 <= block <= N:
        raise ValueError("O bloco deve estar entre 1 e 9.")
    br, bc = (block - 1) // BLOCK, (block - 1) % BLOCK
    return [
        (br * BLOCK + dr + 1, bc * BLOCK + dc + 1)
        for dr in range(BLOCK)
        for dc in range(BLOCK)
    ]


def _unique(group):
    return [[(*a, -1), (*b, -1)] for a, b in combinations(group, 2)]


def build_kb(board):
    """Gera R1–R4 (11.988 cláusulas) e R5 (uma unitária por pista)."""
    validate_board(board)
    clauses = []

    # R1: exatamente um valor em cada célula.
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            group = [(r, c, k) for k in range(1, N + 1)]
            clauses.append([(*v, 1) for v in group])
            clauses.extend(_unique(group))

    # R2: cada valor aparece exatamente uma vez em cada linha.
    for r in range(1, N + 1):
        for k in range(1, N + 1):
            group = [(r, c, k) for c in range(1, N + 1)]
            clauses.append([(*v, 1) for v in group])
            clauses.extend(_unique(group))

    # R3: cada valor aparece exatamente uma vez em cada coluna.
    for c in range(1, N + 1):
        for k in range(1, N + 1):
            group = [(r, c, k) for r in range(1, N + 1)]
            clauses.append([(*v, 1) for v in group])
            clauses.extend(_unique(group))

    # R4: cada valor aparece exatamente uma vez em cada bloco 3×3.
    for b in range(1, N + 1):
        cells = block_cells(b)
        for k in range(1, N + 1):
            group = [(r, c, k) for r, c in cells]
            clauses.append([(*v, 1) for v in group])
            clauses.extend(_unique(group))

    # R5: pistas pré-preenchidas.
    clauses.extend(
        [(r, c, int(board[r - 1][c - 1]), 1)]
        for r in range(1, N + 1)
        for c in range(1, N + 1)
        if board[r - 1][c - 1]
    )
    return clauses


def rule_of(index):
    if index < 0:
        raise ValueError("Índice de cláusula inválido.")
    return f"R{min(index // FAMILY_SIZE + 1, 5)}"


def var_index(r, c, k):
    if not (1 <= r <= N and 1 <= c <= N and 1 <= k <= N):
        raise ValueError("r, c e k devem estar entre 1 e 9.")
    return (r - 1) * N * N + (c - 1) * N + k


def state_violations(x, clauses):
    """Retorna as cláusulas falsas em uma atribuição booleana de 729 bits."""
    if len(x) != N_VARS or any(bit not in (0, 1) for bit in x):
        raise ValueError("O estado deve conter 729 bits.")
    return [
        i
        for i, clause in enumerate(clauses)
        if not any(
            bool(x[var_index(r, c, k) - 1]) == (sign == 1) for r, c, k, sign in clause
        )
    ]


def write_cnf(clauses, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"p cnf {N_VARS} {len(clauses)}\n")
        for clause in clauses:
            f.write(
                " ".join(str(sign * var_index(r, c, k)) for r, c, k, sign in clause)
                + " 0\n"
            )
