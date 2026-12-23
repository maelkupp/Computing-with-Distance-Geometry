#!/usr/bin/env python3
"""Generate seeded DGP1 test instances in the repository's AMPL-style format."""

import argparse
import random
from pathlib import Path


def write_instance(path, edges):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("param : E : c I :=\n")
        for u, v, weight in edges:
            stream.write(f"  {u} {v} {weight:.6f} 0\n")
        stream.write(";\n")


def generate(family, n, density, minimum, maximum, seed):
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0 <= density <= 1:
        raise ValueError("density must be between 0 and 1")
    if minimum <= 0 or maximum < minimum:
        raise ValueError("weights must satisfy 0 < minimum <= maximum")
    rng = random.Random(seed)
    pairs = [(u, v) for u in range(1, n + 1) for v in range(u + 1, n + 1)]
    if family == "cycle":
        if n < 3:
            raise ValueError("cycle family requires n >= 3")
        pairs = [(u, u + 1) for u in range(1, n)] + [(1, n)]
        low = max(minimum, n * minimum // 2)
        high = max(maximum, low)
        return [(u, v, rng.randint(low, high)) for u, v in pairs]

    chosen = []
    if family == "feasible":
        coordinates = rng.sample(range(max(maximum * n * 4, n)), n)
        chosen = []
        for i in range(2, n + 1):
            v = rng.randrange(1, i)
            chosen.append((v, i, abs(coordinates[v - 1] - coordinates[i - 1])))
        connected_pairs = {(min(u, v), max(u, v)) for u, v, _ in chosen}
        extra = [pair for pair in pairs if pair not in connected_pairs]
        target = max(n - 1, round(density * len(pairs)))
        for u, v in rng.sample(extra, min(max(0, target - len(chosen)), len(extra))):
            chosen.append((u, v, abs(coordinates[u - 1] - coordinates[v - 1])))
        return chosen

    target = max(n - 1, round(density * len(pairs)))
    selected = rng.sample(pairs, min(target, len(pairs)))
    return [(u, v, rng.randint(minimum, maximum)) for u, v in selected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("feasible", "random", "cycle"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--density", type=float, default=0.25)
    parser.add_argument("--weight-min", type=int, default=1)
    parser.add_argument("--weight-max", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_instance(args.output, generate(
        args.family, args.n, args.density, args.weight_min, args.weight_max, args.seed
    ))


if __name__ == "__main__":
    main()
