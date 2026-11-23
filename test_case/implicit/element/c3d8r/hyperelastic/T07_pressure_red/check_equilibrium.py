"""Check the observable uniform hydrostatic solution, independently of assembly."""

import argparse
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    pressure, d1 = 1.0, 0.022
    stretch = (1.0 - d1 * pressure / 2.0) ** (1.0 / 3.0)
    displacement = stretch - 1.0
    coordinates = {
        1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
        5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1),
    }
    with Path(str(args.prefix) + "_disp.csv").open(newline="") as stream:
        nodes = list(csv.DictReader(stream))
    with Path(str(args.prefix) + "_elements.csv").open(newline="") as stream:
        stresses = [row for row in csv.DictReader(stream) if row["variable"] == "S"]
    node_ids = [int(row["node_label"]) for row in nodes]
    if sorted(node_ids) != list(coordinates):
        raise ValueError(f"Expected exactly nodes 1..8, found {node_ids}")
    components = {"S11", "S22", "S33", "S12", "S13", "S23"}
    if len(stresses) != 6 or {row["component"] for row in stresses} != components:
        raise ValueError("Expected all six stresses at the one integration point")
    if any(int(row["element_label"]) != 1 for row in stresses):
        raise ValueError("Expected physical element 1 only")

    failures = []
    stress_error, displacement_error = 0.0, 0.0
    for row in nodes:
        node = int(row["node_label"])
        for axis, coordinate in enumerate(coordinates[node], start=1):
            actual = float(row[f"u{axis}"])
            expected = coordinate * displacement
            if not math.isfinite(actual):
                raise ValueError(f"Nonfinite displacement at node {node}")
            error = abs(actual - expected)
            displacement_error = max(displacement_error, error)
            if error > 1e-7:
                failures.append(f"node {node} U{axis}: actual={actual:.10g}, "
                                f"expected={expected:.10g}, abs_error={error:.6g} > 1e-7")
    for row in stresses:
        component = row["component"]
        actual = float(row["value"])
        expected = -pressure if component in {"S11", "S22", "S33"} else 0.0
        if not math.isfinite(actual):
            raise ValueError(f"Nonfinite {component}")
        error = abs(actual - expected)
        stress_error = max(stress_error, error)
        if error > 1e-5:
            failures.append(f"{component}: actual={actual:.10g}, expected={expected:g}, "
                            f"abs_error={error:.6g} > 1e-5")

    report = {
        "prefix": str(args.prefix), "passed": not failures,
        "pressure": pressure, "C10": 0.457, "D1": d1,
        "expected_J": stretch ** 3, "expected_displacement": displacement,
        "stress_atol": 1e-5, "displacement_atol": 1e-7,
        "max_stress_error": stress_error, "max_displacement_error": displacement_error,
        "failures": failures,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} hydrostatic follower-pressure equilibrium")
    print(f"max stress error={stress_error:.6g}; max displacement error={displacement_error:.6g}")
    for failure in failures:
        print(failure)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
