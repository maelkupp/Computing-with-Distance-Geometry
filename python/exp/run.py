#!/usr/bin/env python3
"""Run seeded instance/solver combinations from a JSON experiment configuration."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "python" / "gen" / "generate.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--executable-dir", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (args.output or ROOT / "results" / config.get("name", "experiment.csv")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    instance_dir = ROOT / "instances" / "generated"
    instance_dir.mkdir(parents=True, exist_ok=True)
    executable_dir = args.executable_dir.resolve() if args.executable_dir else ROOT / "build"
    family = config["instance_family"]
    weight_min, weight_max = config.get("weight_range", [1, 10])
    fields = ["instance", "solver", "seed", "value", "time", "nodes", "status"]

    with output.open("a", newline="", encoding="utf-8") as results:
        writer = csv.DictWriter(results, fieldnames=fields)
        if results.tell() == 0:
            writer.writeheader()
        for n in config["sizes"]:
            for density in config.get("densities", [0.25]):
                for seed in config["seeds"]:
                    instance = instance_dir / f"{family}-n{n}-p{density:g}-s{seed}.dat"
                    subprocess.run([
                        sys.executable, str(GENERATOR), "--family", family, "--n", str(n),
                        "--density", str(density), "--weight-min", str(weight_min),
                        "--weight-max", str(weight_max), "--seed", str(seed),
                        "--output", str(instance),
                        "--problem", config.get("reduction_problem", "random-blp"),
                        "--relation", config.get("relation", "<="),
                    ] + (["--no-feasible"] if not config.get("feasible", True) else []),
                        check=True, cwd=ROOT)
                    for name, command in config["solvers"].items():
                        command = [str(part).format(instance=instance, executable_dir=executable_dir)
                                   for part in command]
                        completed = subprocess.run(
                            command + ["--instance", str(instance), "--weights",
                                       config.get("weights", "int"), "--scale",
                                       str(config.get("scale", 1)), "--seed", str(seed),
                                       "--time-limit", str(config.get("time_limit", 0))],
                            check=False, capture_output=True, text=True,
                            cwd=ROOT,
                        )
                        try:
                            record = json.loads(completed.stdout.strip().splitlines()[-1])
                            row = {key: record.get(key, "") for key in fields[3:]}
                        except (IndexError, json.JSONDecodeError):
                            row = {"value": "", "time": "", "nodes": "",
                                   "status": f"error:{completed.returncode}"}
                        writer.writerow({"instance": str(instance.relative_to(ROOT)),
                                         "solver": name, "seed": seed, **row})
                        results.flush()


if __name__ == "__main__":
    main()
