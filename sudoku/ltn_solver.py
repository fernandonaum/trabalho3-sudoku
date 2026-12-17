"""LTN: grounding tensorial e lógica fuzzy diferenciável em PyTorch.
Operadores explícitos e uma mesma agregação para os quatro tipos de grupo.
"""

from __future__ import annotations

import time

import torch

from .kb import N, build_kb, validate_board

# Grupos de quatro groundings, com índices zero-based.
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]
PI = [i for i, j in PAIRS]
PJ = [j for i, j in PAIRS]


class LTNSudoku(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r, c, k):
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def x_block(self, b, dr, dc, k):
        xb = (
            self.x_tensor.reshape(2, 2, 2, 2, N)
            .permute(0, 2, 1, 3, 4)
            .reshape(4, 2, 2, N)
        )
        return torch.sigmoid(xb[b.long(), dr.long(), dc.long(), k.long()])


def forall(values):
    """Agregação p-mean-error, p=2, com gradiente estável em 1."""
    return torch.clamp(
        1 - torch.sqrt(((1 - values) ** 2).mean() + 1e-12) + 1e-6, min=0.0, max=1.0
    )


def exactly_one(groups):
    # Existe = OR probabilístico; NOT(AND) = 1-ab; quantificação p-mean-error.
    at_least = 1 - torch.prod(1 - groups, dim=-1)
    at_most = 1 - groups[..., PI] * groups[..., PJ]
    at_most = torch.clamp(
        1 - torch.sqrt(((1 - at_most) ** 2).mean(dim=-1) + 1e-12) + 1e-6,
        min=0.0,
        max=1.0,
    )
    return forall(at_least * at_most)


def _grid(x_fn):
    a = torch.arange(N)
    return x_fn(*torch.meshgrid(a, a, a, indexing="ij"))


def compute_R1(x_fn, r=None, c=None, k=None, k1=None, k2=None):
    """R1 no domínio completo, com 4 valores e 6 pares por célula.

    Mantemos os argumentos posicionais do modelo da disciplina. O domínio
    dos índices é construído por _grid, sem objetos simbólicos externos.
    """
    return exactly_one(_grid(x_fn))


def compute_R2(x_fn, r=None, c=None, k=None, c1=None, c2=None):
    return exactly_one(_grid(x_fn).permute(0, 2, 1))


def compute_R3(x_fn, r=None, c=None, k=None, r1=None, r2=None):
    return exactly_one(_grid(x_fn).permute(1, 2, 0))


def compute_R4(
    x_fn_block, b=None, k=None, dr=None, dc=None, dr1=None, dc1=None, dr2=None, dc2=None
):
    a = torch.arange(4)
    d = torch.arange(2)
    p = x_fn_block(*torch.meshgrid(a, d, d, a, indexing="ij"))
    return exactly_one(p.reshape(4, 4, 4).permute(0, 2, 1))


def prefilled_loss(x_tensor, board):
    target = torch.as_tensor(board, device=x_tensor.device, dtype=torch.long)
    mask = target > 0
    p = (
        torch.sigmoid(x_tensor)
        .gather(-1, (target - 1).clamp(min=0).unsqueeze(-1))
        .squeeze(-1)
    )
    return (((1 - p) * mask) ** 2).sum()


def ltn_loss(model, board, lambda_prefilled=10.0):
    p = torch.sigmoid(model.x_tensor)
    rules = torch.stack(
        [
            exactly_one(p),
            exactly_one(p.permute(0, 2, 1)),
            exactly_one(p.permute(1, 2, 0)),
            exactly_one(
                p.reshape(2, 2, 2, 2, 4)
                .permute(0, 2, 1, 3, 4)
                .reshape(4, 4, 4)
                .permute(0, 2, 1)
            ),
        ]
    )
    sat = forall(rules)
    return 1 - sat + lambda_prefilled * prefilled_loss(model.x_tensor, board), sat


def extract_solution(model, board):
    pred = (model.x_tensor.detach().argmax(dim=-1) + 1).tolist()
    return [[int(board[r][c]) or pred[r][c] for c in range(4)] for r in range(4)]


def solve(board, max_iter=2000, lr=0.08, lambda_prefilled=10.0, seed=0, deadline=None):
    from .maxsat_repair import count_violations

    validate_board(board)
    if max_iter < 1:
        raise ValueError("max_iter deve ser positivo")
    model = LTNSudoku()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.x_tensor.copy_(torch.randn((4, 4, 4), generator=gen) * 0.35)
        for r in range(4):
            for c in range(4):
                if board[r][c]:
                    model.x_tensor[r, c].fill_(-2.0)
                    model.x_tensor[r, c, board[r][c] - 1] = 2.0
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kb = build_kb(board)
    trace = []
    best = None
    for i in range(max_iter + 1):
        loss, sat = ltn_loss(model, board, lambda_prefilled)
        candidate = extract_solution(model, board)
        nv = count_violations(candidate, kb)
        sat_value = float(sat.detach())
        loss_value = float(loss.detach())
        trace.append({"iter": i, "sat": sat_value, "loss": loss_value, "n_viol": nv})
        if best is None or (nv, loss_value) < (best["n_viol"], best["loss"]):
            best = {
                "board": candidate,
                "sat": sat_value,
                "loss": loss_value,
                "n_viol": nv,
                "best_iter": i,
                "raw_argmax": (model.x_tensor.detach().argmax(-1) + 1).tolist(),
            }
        if (
            nv == 0
            or i == max_iter
            or (deadline is not None and time.perf_counter() >= deadline)
        ):
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {**best, "iters": i, "converged": best["n_viol"] == 0, "trace": trace}
