"""KB proposicional do Sudoku 4x4; literais (r,c,k,sinal), índices 1..4."""

from itertools import combinations
from numbers import Integral

N = 4
BLOCK = 2
N_BLOCKS = 4
N_VARS = N**3
FAMILY_SIZE = 112
Literal = tuple[int, int, int, int]
Clause = list[Literal]


def validate_board(board):
    if len(board) != N or any(len(row) != N for row in board):
        raise ValueError("O tabuleiro deve ter 4 linhas e 4 colunas.")
    if any(
        not isinstance(k, Integral) or not 0 <= k <= N for row in board for k in row
    ):
        raise ValueError("Use inteiros de 0 a 4.")


def block_cells(b):
    if not 1 <= b <= N:
        raise ValueError("Bloco fora do intervalo 1–4.")
    r0, c0 = ((b - 1) // 2) * 2, ((b - 1) % 2) * 2
    return [(r0 + dr, c0 + dc) for dr in (1, 2) for dc in (1, 2)]


def block_of(r, c):
    return ((r - 1) // 2) * 2 + (c - 1) // 2 + 1


def _unique(group):
    return [[(*a, -1), (*b, -1)] for a, b in combinations(group, 2)]


def clause_cell_has_value(r, c):
    return [(r, c, k, 1) for k in range(1, 5)]


def clause_cell_unique(r, c):
    return _unique([(r, c, k) for k in range(1, 5)])


def clause_row_has_value(r, k):
    return [(r, c, k, 1) for c in range(1, 5)]


def clause_row_unique(r, k):
    return _unique([(r, c, k) for c in range(1, 5)])


def clause_col_has_value(c, k):
    return [(r, c, k, 1) for r in range(1, 5)]


def clause_col_unique(c, k):
    return _unique([(r, c, k) for r in range(1, 5)])


def clause_block_has_value(b, k):
    return [(r, c, k, 1) for r, c in block_cells(b)]


def clause_block_unique(b, k):
    return _unique([(r, c, k) for r, c in block_cells(b)])


def clause_prefilled(board):
    validate_board(board)
    return [
        [(r, c, int(board[r - 1][c - 1]), 1)]
        for r in range(1, 5)
        for c in range(1, 5)
        if board[r - 1][c - 1]
    ]


def build_kb(board):
    """R1..R4: 112 cláusulas por família; R5: uma unitária por pista."""
    validate_board(board)
    clauses = []
    for has, unique in [
        (clause_cell_has_value, clause_cell_unique),
        (clause_row_has_value, clause_row_unique),
        (clause_col_has_value, clause_col_unique),
        (clause_block_has_value, clause_block_unique),
    ]:
        for a in range(1, 5):
            for b in range(1, 5):
                clauses.append(has(a, b))
                clauses.extend(unique(a, b))
    return clauses + clause_prefilled(board)


def rule_of(index):
    if index < 0:
        raise ValueError("Índice de cláusula inválido.")
    return f"R{min(index // FAMILY_SIZE + 1, 5)}"


def var_index(r, c, k):
    if not (1 <= r <= N and 1 <= c <= N and 1 <= k <= N):
        raise ValueError("Índice fora do intervalo 1–4.")
    return (r - 1) * 16 + (c - 1) * 4 + k


def write_cnf(clauses, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"p cnf 64 {len(clauses)}\n")
        for cl in clauses:
            f.write(
                " ".join(str(sign * var_index(r, c, k)) for r, c, k, sign in cl)
                + " 0\n"
            )


def state_violations(x, clauses):
    """Índices das cláusulas falsas em uma atribuição booleana de 64 bits."""
    if len(x) != N_VARS or any(bit not in (0, 1) for bit in x):
        raise ValueError("O estado deve ter 64 bits.")
    return [
        i
        for i, cl in enumerate(clauses)
        if not any(
            bool(x[var_index(r, c, k) - 1]) == (sign == 1) for r, c, k, sign in cl
        )
    ]


if __name__ == "__main__":
    kb = build_kb([[0] * 4 for _ in range(4)])
    print(f"64 variáveis; {len(kb)} cláusulas base.")
