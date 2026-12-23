import math
import json
import subprocess
import sys
from pathlib import Path


executables = sys.argv[1:]
instances = [
    (Path(__file__).resolve().parents[1] / "instances" / "triangle.dat", 1.0),
    (Path(__file__).resolve().parents[1] / "instances" / "cycle4.dat", 0.0),
    (Path(__file__).resolve().parents[1] / "instances" / "triangle_feasible.dat", 0.0),
]

for executable in executables:
    for instance, expected in instances:
        result = subprocess.run(
            [executable, "--instance", str(instance), "--weights", "int",
             "--scale", "1", "--seed", "7", "--time-limit", "30"],
            check=True, capture_output=True, text=True,
        )
        value = json.loads(result.stdout)["value"]
        exact = Path(executable).name not in {
            "cheap_minerr_ub", "cheap_minerr_ub_from_embedding"
        }
        valid = math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-9) if exact else (
            value >= expected - 1e-9
        )
        if not valid:
            raise AssertionError(
                f"{executable} on {instance.name}: expected {expected}, got {value}"
            )
