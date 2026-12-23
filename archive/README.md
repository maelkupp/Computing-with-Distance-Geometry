# Archived files

- `solver_random_duplicate.h` was the duplicate copy of the root random-number header; the build now shares `src/core/random.h`.
- `solver_Makefile_legacy` contained a Gurobi version-specific hard-coded install path and was superseded by the repository-wide CMake build.
- `legacy_python/` contains interactive orchestration scripts and the old k-clique wrapper; their platform-specific executable calls and positional interfaces were superseded by `python/exp/run.py` and the common CMake CLI. The original files are retained for reference.
