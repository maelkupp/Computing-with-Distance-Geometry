# Computing with Distance Geometry

Research implementations for reductions from Binary Linear Programming (BLP) to
the one-dimensional Distance Geometry Problem and for bounds/solvers for
MinErrDGP1. The C++ code is organized under `src/` and executable entry points
under `apps/`. Existing reduction code remains in `reductions/`; superseded
orchestration scripts are preserved in `archive/legacy_python/`.

## Build

The non-Gurobi applications build with CMake and a C++20 compiler:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

This builds cycle-packing lower bounds, the discrete/directed and coordinate
descent upper bounds, and the 2D projection tool. The exact branch-and-bound
solver is included when `GUROBI_HOME` points to a Gurobi installation containing
the C++ headers and libraries:

```sh
GUROBI_HOME=/path/to/gurobi cmake -S . -B build
cmake --build build --target dgp_bnb
```

Gurobi must also have a valid license at runtime. The rest of the C++ tools and
tests do not require Gurobi.

## Executables

Instance-based C++ applications use:

```text
--instance FILE --weights int|real --scale K --seed S --time-limit T --output FILE
```

`--weights` defaults to `int`, `--scale` defaults to 1, and an omitted seed keeps
the previous nondeterministic seeding behavior. Each invocation prints one
JSON result line with `value`, `time`, `nodes`, and `status`; BnB also reports
`lower_bound` (especially useful on timeout). `--output` appends the same JSON
line to the selected file.
For `dgp_bnb`, `--time-limit` is the branch-and-bound search budget (including
Gurobi leaf solves); parsing, graph preprocessing, initial bounds, and the
initial heuristic are completed before that budget starts.

| CMake target | Description |
| --- | --- |
| `greedy_packing_cycle_lb` | Greedy edge-disjoint cycle-packing lower bound |
| `minerr_cycles_lb` | Greedy cycle lower bound |
| `cheap_minerr_ub` | Random-restart coordinate descent upper bound |
| `minerr_ub_discrete` | Ordering-based discrete upper bound |
| `minerr_ub_directed` | Directed-edge ordering upper bound |
| `cheap_minerr_ub_from_embedding` | Coordinate descent initialized from a seeded 2D embedding |
| `relax_gen2dembedding` | 2D projection relaxation |
| `dgp_bnb` | Exact BnB with Gurobi leaf LPs (when available) |

## Python experiments

Seeded generators write AMPL-style `.dat` files:

```sh
python python/gen/generate.py --family feasible --n 10 --density .3 --seed 7 --output instances/example.dat
python python/gen/generate.py --family random --n 10 --density .3 --seed 7 --output instances/random.dat
python python/gen/generate.py --family cycle --n 8 --seed 7 --output instances/cycle.dat
python python/gen/generate.py --family reduction --problem k-clique --n 8 --seed 7 --output instances/clique.dat
```

The feasible family plants integer coordinates; `random` assigns random integer
weights; `cycle` generates a large-weight cycle; `reduction` generates a small
BLP instance and applies the existing optimized BLP-to-DGP reduction. Supported
reduction templates are `random-blp`, `k-clique`, `k-stable`, `exact-cover`,
and `knapsack`. Use `--no-feasible` for a contradictory generated BLP and
`--relation =` to select equality constraints where applicable.

`python/exp/run.py` accepts a JSON experiment configuration and appends one CSV
row per instance, solver, and seed. The example references the CMake executable
directory by configuration:

```sh
python python/exp/run.py --config python/exp/example.json
```

Override the solver directory using `--executable-dir` or the results file using
`--output`. `python/exp/plot.py results/smoke.csv` plots solver values (requires
Matplotlib). The two Gurobi baselines are
`python/baselines/minerr_milp.py` (absolute-value general constraints) and
`python/baselines/signed_milp.py` (signed MILP). Both use one thread, zero MIP
gap, and the requested time limit. Python Gurobi scripts require `gurobipy` and a
valid license; the instance generator and experiment runner use the standard
library only.

## Instance format and reductions

The edge section is AMPL-style:

```text
param : E : c I :=
  1 2  3.000 0
  2 3  1.000 1  # [name_2,name_3]
;
```

The fourth column is a directed-edge flag. BLP reductions and the k-clique
example are retained in `reductions/` and `k_clique.opb`. Old compiled `.exe`
files are preserved but are not used by the new pipeline.

## Regression tests

The regression suite includes triangle instances `(1,1,3) -> 1`,
`(1,1,1,1)` on a 4-cycle `-> 0`, and a feasible triangle `-> 0`. CTest runs
without Gurobi; the BnB executable is compiled only when Gurobi is discoverable.
