#!/usr/bin/env python3
"""Generate seeded DGP1 test instances in the repository's AMPL-style format."""

import argparse
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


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

    if family == "reduction":
        raise ValueError("Use generate_reduction() for reduction-backed instances")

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


def generate_reduction(output, problem, n, density, seed, feasible, relation):
    from reductions import blp2dgp_opt

    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    n = max(n, 2)
    constraints = []
    variables = [f"x{i}" for i in range(1, n + 1)]
    if problem in ("k-clique", "k-stable"):
        k = max(1, min(n, n // 2))
        graph_edges = set()
        for u in range(n):
            for v in range(u + 1, n):
                if problem == "k-clique":
                    if u < k and v < k or rng.random() < density:
                        graph_edges.add((u, v))
                elif u >= k or v >= k:
                    if rng.random() < density:
                        graph_edges.add((u, v))
        constraints.append(([(1, variable) for variable in variables], "=", k))
        constrained_pairs = (
            {(u, v) for u in range(n) for v in range(u + 1, n)} - graph_edges
            if problem == "k-clique" else graph_edges
        )
        for u, v in sorted(constrained_pairs):
            constraints.append(([(1, variables[u]), (1, variables[v])], "<=", 1))
    elif problem == "exact-cover":
        universe = max(2, n // 2)
        sets = [{element} for element in range(universe)]
        for element in range(universe):
            for other in range(element + 1, universe):
                if rng.random() < density:
                    sets.append({element, other})
        variables = [f"x{i + 1}" for i in range(len(sets))]
        for element in range(universe):
            constraints.append(([(1, variables[i]) for i, subset in enumerate(sets)
                                 if element in subset], "=", 1))
    elif problem == "knapsack":
        weights = [rng.randint(1, 10) for _ in variables]
        hidden = [rng.randrange(2) for _ in variables]
        capacity = sum(w * bit for w, bit in zip(weights, hidden))
        constraints.append((list(zip(weights, variables)), relation or "<=", capacity))
    else:
        for _ in range(max(1, round(density * n))):
            coeffs = [rng.randint(1, 5) for _ in variables]
            hidden = [rng.randrange(2) for _ in variables]
            bound = sum(a * bit for a, bit in zip(coeffs, hidden))
            op = relation or rng.choice(["<=", "="])
            if op == "<=":
                bound += rng.randint(0, sum(coeffs) - bound)
            constraints.append((list(zip(coeffs, variables)), op, bound))

    if not feasible:
        constraints.append(([(1, variable) for variable in variables], ">=", len(variables) + 1))

    opb_path = output.with_suffix(".opb")
    with opb_path.open("w", encoding="utf-8") as stream:
        for terms, operator, rhs in constraints:
            expression = " ".join(f"+{coefficient}*{variable}" for coefficient, variable in terms)
            stream.write(f"{expression} {operator} {rhs};\n")

    blp = blp2dgp_opt.readOpb(str(opb_path))
    edges, names, literal_ids, _, max_variable = blp2dgp_opt.reduce_blp_2_dgp_opt(blp)
    edges, names, literal_ids = blp2dgp_opt.contract_zero_edges(edges, names, literal_ids)
    graph = (sorted(names.keys()), sorted(edges), names, max_variable)
    blp2dgp_opt.writeDat(graph, str(output), str(opb_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("feasible", "random", "cycle", "reduction"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--density", type=float, default=0.25)
    parser.add_argument("--weight-min", type=int, default=1)
    parser.add_argument("--weight-max", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--problem", choices=("random-blp", "k-clique", "k-stable",
                                              "exact-cover", "knapsack"), default="random-blp")
    parser.add_argument("--feasible", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--relation", choices=("<=", "="))
    args = parser.parse_args()
    if args.family == "reduction":
        generate_reduction(args.output, args.problem, args.n, args.density, args.seed,
                           args.feasible, args.relation)
        return
    write_instance(args.output, generate(
        args.family, args.n, args.density, args.weight_min, args.weight_max, args.seed
    ))


if __name__ == "__main__":
    main()
