import json
import math
import subprocess
import sys
from pathlib import Path

executable = sys.argv[1]
cases = [
    ("triangle.dat", 1.0),
    ("cycle4.dat", 0.0),
    ("triangle_feasible.dat", 0.0),
]
for filename, expected in cases:
    instance = Path(__file__).resolve().parents[1] / "instances" / filename
    result = subprocess.run(
        [executable, "--instance", str(instance),
         "--weights", "int", "--scale", "1", "--time-limit", "30"],
        check=True, capture_output=True, text=True,
    )
    record = json.loads(result.stdout)
    if record["status"] != "complete" or not math.isclose(
            record["value"], expected, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError(f"{filename}: expected {expected}, got {record}")
