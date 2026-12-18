"""Execute a partir da raiz do repositório com python -m experiments."""

import argparse
from pathlib import Path

ARCHIVE = Path("results/article")
LOCAL = Path("out/article")


def main():
    parser = argparse.ArgumentParser(
        description="Experimentos de propagação unitária em Sudoku"
    )
    parser.add_argument(
        "command",
        choices=["check", "run"],
        help="check verifica os dados publicados. run repete os experimentos em out/article.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("A verificação exige as asserções do Python. Execute sem -O.")
    if not Path("data/benchmark.csv").is_file():
        parser.error("Execute na raiz do projeto, ao lado de requirements.txt.")
    from . import check

    if args.command == "check":
        check.run(ARCHIVE)
        return

    from . import exact, paired, multiplicity, timing

    LOCAL.mkdir(parents=True, exist_ok=True)
    exact.run(LOCAL)
    paired.run(4, LOCAL)
    paired.run(9, LOCAL)
    multiplicity.run(LOCAL)
    timing.run(LOCAL)
    check.run(LOCAL)


if __name__ == "__main__":
    main()
