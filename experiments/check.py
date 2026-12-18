"""Auditoria dos resultados dos artigos. As durações são medidas, não constantes."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from sudoku.maxsat_repair import count_violations
from sudoku.propagation import propagate
from . import exact, multiplicity
from .puzzles import decode, encode, k4, k9, main4, orig, sweep


def read_trials(folder, n):
    frame = pd.read_csv(folder / f"pairs{n}.csv", dtype={"id": str})
    seq = list(main4("benchmark")) if n == 4 else [*orig(), *sweep()]
    keys = ["id", "method", "seed", "pu"]
    expected = set(product([key for key, _ in seq], ("ltn", "lbm"), range(3), range(2)))
    assert len(frame) == len(expected) and frame.n.eq(n).all()
    assert set(frame[keys].itertuples(index=False, name=None)) == expected
    kb = k4 if n == 4 else k9
    for key, board in seq:
        part = frame[frame.id == key]
        assert part.original.eq(encode(board)).all(), key
        result = propagate(board, kb)
        assert result["status"] != "contradicao", key
        inferred = result["board"]
        blanks = sum(board, []).count(0)
        left = sum(inferred, []).count(0)
        assert part.propagated.eq(encode(inferred)).all(), key
        assert part.blanks.eq(blanks).all() and part.added.eq(blanks - left).all()
        assert part.closed.eq(int(left == 0)).all()
        clauses = kb.build_kb(board)
        for row in part.itertuples():
            answer = decode(row.answer)
            kb.validate_board(answer)
            assert 0 not in sum(answer, [])
            nv = count_violations(answer, clauses)
            assert row.violations == nv and row.ok == (nv == 0), (
                key,
                row.seed,
                row.method,
                row.pu,
            )
            assert 0 <= row.steps <= (180 if row.method == "ltn" else 60000)
    return frame


def audit_search(folder):
    # Recalcula as três variantes e as testemunhas de multiplicidade em pasta temporária.
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        exact.run(tmp)
        for n in (4, 9):
            name = f"pairs{n}.csv"
            (tmp / name).write_bytes((folder / name).read_bytes())
        multiplicity.run(tmp)
        for name in ("dpll.csv", "multiplicity.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(folder / name), pd.read_csv(tmp / name)
            )

    d = pd.read_csv(folder / "dpll.csv", dtype={"id": str})
    assert len(d) == 210
    assert set(d[d.status == "cap"].id) == {"classic"}
    d["set"] = d["group"].replace({"sweep": "masked", "base": "masked"})
    d.loc[d.id == "classic", "set"] = "classic"
    t = d.groupby(["set", "up"]).decisions.sum().unstack()[[0, 2, 1]]
    assert t.loc["B"].tolist() == [7472, 2053, 17]
    assert t.loc["A"].tolist() == [2670, 481, 1]
    assert t.loc["masked"].tolist() == [117537, 25535, 143]
    assert t.loc["classic"].tolist() == [20000, 20000, 0]
    print("\nTabela 1 · Decisões (0 básica, 2 pistas fixas, 1 PU)\n", t)
    return d


def paired_results(frame, n):
    numbers = frame.groupby(["method", "pu"]).agg(
        acertos=("ok", "sum"), passos=("steps", "mean")
    )
    assert numbers.acertos.tolist() == {4: [89, 90, 75, 85], 9: [39, 74, 47, 64]}[n]
    print(f"\n{n}x{n} · Acertos e média de passos\n", numbers)
    p = frame.pivot(
        index=["method", "id", "closed", "seed"], columns="pu", values="ok"
    ).reset_index()
    p["delta"] = p[1] - p[0]
    print(
        "Acertos com dedução parcial (0) ou completa (1)\n",
        p.groupby(["method", "closed"])[[0, 1]].sum(),
    )
    print(
        "Perdas, empates e ganhos por par\n",
        p.groupby(["method", "closed", "delta"]).size().unstack(fill_value=0),
    )
    change = p.groupby(["method", "id"]).delta.sum()
    print(
        "Grades com melhora, empate ou piora\n",
        pd.concat(
            [change.gt(0), change.eq(0), change.lt(0)], axis=1, keys=["+", "=", "-"]
        )
        .groupby(level=0)
        .sum(),
    )


def time_analysis(folder, four):
    times = pd.read_csv(folder / "time4.csv", dtype={"id": str})
    assert (
        len(times) == 360
        and times.elapsed_ms.between(0, float("inf"), inclusive="neither").all()
    )
    data = four.merge(times, on=["id", "seed", "method", "pu"], validate="1:1")
    assert len(data) == 360
    data["level"] = data.id.astype(int) // 10
    by_level = data.groupby(["method", "pu", "level"]).ok.sum().unstack()
    assert by_level.values.tolist() == [
        [30, 30, 29],
        [30, 30, 30],
        [30, 27, 18],
        [30, 28, 27],
    ]
    print("\nTabela 2 · Acertos por nível\n", by_level)
    avg = data.groupby(["method", "pu"]).elapsed_ms.mean().unstack()
    print("Média em ms\n", avg)
    print("Redução de tempo (%)\n", 100 * (1 - avg[1] / avg[0]))
    direct = data[data.pu == 0]
    var = (
        direct.assign(seconds=direct.elapsed_ms / 1000)
        .groupby(["method", "id"])[["seconds", "violations"]]
        .var()
        .groupby(level=0)
        .mean()
    )
    print("Variância média por grade (s² e violações)\n", var)
    print(
        "Grades com saídas distintas\n",
        direct.groupby(["method", "id"]).answer.nunique().gt(1).groupby(level=0).sum(),
    )
    p = direct.pivot(
        index=["level", "id", "seed"],
        columns="method",
        values=["ok", "answer", "elapsed_ms"],
    )
    ok = p.ok.astype(int)
    matrix = pd.crosstab(ok.ltn, ok.lbm).reindex(
        index=[1, 0], columns=[1, 0], fill_value=0
    )
    assert matrix.values.tolist() == [[75, 0], [14, 1]]
    joint = p[ok.sum(axis=1) == 2]
    assert joint.answer.ltn.eq(joint.answer.lbm).sum() == 57
    # A metade inferior da Tabela 2 inclui também as tentativas sem solução.
    distances = pd.read_csv("results/paired_all.csv").set_index(["board_idx", "seed"])
    assert distances.index.is_unique and len(distances) == len(p)
    for (_, key, seed), pair in p.answer.iterrows():
        hamming = sum(x != y for x, y in zip(pair.ltn, pair.lbm))
        assert distances.loc[(int(key), seed), "different_cells"] == hamming
    print(
        "Diferenças por grade e semente", distances.different_cells.unstack(), sep="\n"
    )
    print("Matriz de concordância\n", matrix)
    elapsed = joint.elapsed_ms.astype(float)
    print("Pares válidos · LBM mais rápido", elapsed.lbm.lt(elapsed.ltn).sum())
    print(
        "Tempos médios nos pares válidos (ms)\n",
        elapsed.mean(),
        elapsed.groupby(level=0).mean(),
        sep="\n",
    )


def repair_analysis(four):
    raw = pd.read_csv("results/results.csv")
    samples = pd.read_csv("results/samples/results.csv")
    for frame, boards in ((raw, 30), (samples, 6)):
        assert len(frame) == boards * 3 * 8 and frame.method.nunique() == 8
        assert not frame.duplicated(["board_idx", "method", "seed"]).any()
    repair = raw.groupby("method")[["solved", "solved_original"]].sum()
    assert repair.values.tolist() == [
        [89, 89],
        [90, 89],
        [90, 89],
        [90, 89],
        [75, 75],
        [87, 82],
        [90, 82],
        [86, 78],
    ]
    print("\nTabela 3 · Restrições ativas e originais\n", repair)
    direct = raw[raw.method.isin(["ltn", "lbm"])]
    linked = (
        four[four.pu == 0]
        .assign(board_idx=lambda x: x.id.astype(int))
        .merge(direct, on=["board_idx", "method", "seed"], validate="1:1")
    )
    assert len(linked) == 180 and linked.ok.eq(linked.solved_original).all()
    assert (
        linked.answer.str.replace("/", "").eq(linked.board.str.replace(" ", "")).all()
    )
    print(
        "Violações por família\n",
        direct.groupby("method")[["R1", "R2", "R3", "R4", "R5"]].sum(),
    )
    print(
        "Resultados com A2 e A4\n",
        samples[samples.board_idx.isin([2, 4])]
        .groupby("method")[["solved", "solved_original"]]
        .sum(),
    )
    ablation = pd.read_csv("results/lbm_ablation.csv").groupby("config").solved.sum()
    val = (
        pd.read_csv("results/validacao_777/results.csv").groupby("method").solved.sum()
    )
    assert ablation.loc[["livre", "fixas", "temperatura", "final"]].tolist() == [
        35,
        57,
        69,
        89,
    ]
    assert val.loc[["lbm", "ltn"]].tolist() == [88, 75]
    print("Ablação do LBM e validação 777", ablation, val, sep="\n")


def run(folder):
    four = read_trials(folder, 4)
    nine = read_trials(folder, 9)
    d = audit_search(folder)
    time_analysis(folder, four)
    repair_analysis(four)
    w = nine[nine.id.str.contains("_")]
    sw = d[d.group == "sweep"]
    print(
        "\nTabela 4 · Grades completas e média de dígitos deduzidos\n",
        w.drop_duplicates("id")
        .groupby("blanks")
        .agg({"closed": "sum", "added": "mean"}),
    )
    print(
        "Decisões por nível\n",
        sw.groupby([sw.id.str[:2], "up"]).decisions.sum().unstack()[[0, 2, 1]],
    )
    fig = w.groupby(["blanks", "method", "pu"]).ok.sum().unstack()
    assert fig.xs("ltn", level="method").values.tolist() == [
        [15, 15],
        [15, 15],
        [10, 14],
        [1, 8],
        [0, 0],
        [0, 0],
    ]
    assert fig.xs("lbm", level="method").values.tolist() == [
        [15, 15],
        [14, 15],
        [4, 15],
        [0, 13],
        [0, 4],
        [0, 0],
    ]
    print("Figura 1 · Acertos por número de casas vazias\n", fig)
    for n, x in [(4, four), (9, nine)]:
        paired_results(x, n)
    print(
        "\nOK · 768 execuções pareadas, 210 buscas e 64 verificações de multiplicidade."
    )
