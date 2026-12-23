#!/usr/bin/env python3
"""Plot solver values from the CSV files produced by run.py."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/solver-values.png"))
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("Install matplotlib to plot experiment results") from error

    values = defaultdict(list)
    with args.results.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["value"]:
                values[row["solver"]].append(float(row["value"]))
    if not values:
        raise SystemExit("No numeric solver values found in the results CSV")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.boxplot(values.values(), labels=values.keys())
    plt.ylabel("MinErrDGP1 value")
    plt.tight_layout()
    plt.savefig(args.output)


if __name__ == "__main__":
    main()
