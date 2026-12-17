"""LTN fuzzy diferenciável para Sudoku 9×9, implementado com PyTorch."""

from __future__ import annotations

import time

import torch

from .kb import BLOCK, N, build_kb, validate_board

PAIRS = [(i, j) for i in range(N) for j in range(i + 1, N)]
PI = [i for i, _ in PAIRS]
PJ = [j for _, j in PAIRS]


class LTNSudoku(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r, c, k):
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def x_block(self, b, dr, dc, k):
        xb = self.x_tensor.reshape(BLOCK, BLOCK, BLOCK, BLOCK, N)
        xb = xb.permute(0, 2, 1, 3, 4).reshape(N, BLOCK, BLOCK, N)
        return torch.sigmoid(xb[b.long(), dr.long(), dc.long(), k.long()])


def forall(values):
    return torch.clamp(
        1 - torch.sqrt(((1 - values) ** 2).mean() + 1e-12) + 1e-6, min=0.0, max=1.0
    )


def exactly_one(groups):
    at_least = 1 - torch.prod(1 - groups, dim=-1)
    at_most_pairs = 1 - groups[..., PI] * groups[..., PJ]
    at_most = torch.clamp(
        1 - torch.sqrt(((1 - at_most_pairs) ** 2).mean(dim=-1) + 1e-12) + 1e-6,
        min=0.0,
        max=1.0,
    )
    return forall(at_least * at_most)


def _block_groups(p):
    return (
        p.reshape(BLOCK, BLOCK, BLOCK, BLOCK, N)
        .permute(0, 2, 1, 3, 4)
        .reshape(N, N, N)
        .permute(0, 2, 1)
    )


def compute_R1(x_fn):
    a = torch.arange(N)
    return exactly_one(x_fn(*torch.meshgrid(a, a, a, indexing="ij")))


def compute_R2(x_fn):
    a = torch.arange(N)
    p = x_fn(*torch.meshgrid(a, a, a, indexing="ij"))
    return exactly_one(p.permute(0, 2, 1))


def compute_R3(x_fn):
    a = torch.arange(N)
    p = x_fn(*torch.meshgrid(a, a, a, indexing="ij"))
    return exactly_one(p.permute(1, 2, 0))


def compute_R4(x_fn_block):
    b, d, k = torch.arange(N), torch.arange(BLOCK), torch.arange(N)
    p = x_fn_block(*torch.meshgrid(b, d, d, k, indexing="ij"))
    return exactly_one(p.reshape(N, N, N).permute(0, 2, 1))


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
            exactly_one(_block_groups(p)),
        ]
    )
    sat = forall(rules)
    return 1 - sat + lambda_prefilled * prefilled_loss(model.x_tensor, board), sat


def extract_solution(model, board):
    pred = (model.x_tensor.detach().argmax(dim=-1) + 1).tolist()
    return [[int(board[r][c]) or pred[r][c] for c in range(N)] for r in range(N)]


def solve(board, max_iter=500, lr=0.08, lambda_prefilled=10.0, seed=0, deadline=None):
    from .maxsat_repair import count_violations

    validate_board(board)
    if max_iter < 1:
        raise ValueError("max_iter deve ser positivo")
    model = LTNSudoku()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.x_tensor.copy_(torch.randn((N, N, N), generator=gen) * 0.35)
        for r in range(N):
            for c in range(N):
                if board[r][c]:
                    model.x_tensor[r, c].fill_(-2.0)
                    model.x_tensor[r, c, board[r][c] - 1] = 2.0
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kb = build_kb(board)
    trace, best = [], None
    for i in range(max_iter + 1):
        loss, sat = ltn_loss(model, board, lambda_prefilled)
        candidate = extract_solution(model, board)
        nv = count_violations(candidate, kb)
        sat_value, loss_value = float(sat.detach()), float(loss.detach())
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
