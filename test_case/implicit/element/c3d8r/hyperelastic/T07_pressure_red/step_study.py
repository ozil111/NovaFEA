"""Measure pressure lag using the real solver and a scalar equilibrium prediction."""

import csv
import json
from pathlib import Path
import subprocess


def frozen_area_stretch(increments):
    previous = 1.0
    for increment in range(1, increments + 1):
        pressure = increment / increments
        lower, upper = 0.9, 1.0
        for _ in range(60):
            stretch = (lower + upper) / 2.0
            residual = (2.0 / 0.022 * (stretch ** 3 - 1.0) * stretch ** 2
                        + pressure * previous ** 2)
            if residual > 0:
                upper = stretch
            else:
                lower = stretch
        previous = (lower + upper) / 2.0
    return previous


def main():
    case = Path(__file__).resolve().parent
    workspace = case
    while workspace.name != "test_case":
        workspace = workspace.parent
    solver = workspace.parent / "bin/Release/NovaFEA_app.exe"
    work = workspace / ".work/t07_pressure_red"
    work.mkdir(parents=True, exist_ok=True)
    report_dir = workspace / "reports/t07_pressure_study"
    report_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(solver), "-s", str(case / "import_export.nova")],
                   cwd=workspace, check=True, capture_output=True)
    model = json.loads((case / "pressure.jsonc").read_text(encoding="utf-8"))
    observations = []
    for increments in (1, 10, 50):
        model["analysis"][0]["fixed_time_step"] = 1.0 / increments
        input_path = work / f"n{increments}.jsonc"
        prefix = work / f"n{increments}"
        input_path.write_text(json.dumps(model), encoding="utf-8")
        run = subprocess.run([str(solver), "-i", str(input_path), "--output-csv", str(prefix)],
                             cwd=workspace, capture_output=True)
        log = run.stdout.decode("utf-8", errors="replace")
        prefix.with_suffix(".log").write_text(log, encoding="utf-8")
        if run.returncode or "Nonlinear static solver completed." not in log:
            observations.append({
                "increments": increments, "dt": 1.0 / increments,
                "return_code": run.returncode, "solver_completed": False,
                "errors": [line for line in log.splitlines() if "[error]" in line],
            })
            (report_dir / f"nova{increments}_solve.log").write_text(log, encoding="utf-8")
            continue
        with Path(str(prefix) + "_disp.csv").open(newline="") as stream:
            node = next(row for row in csv.DictReader(stream) if int(row["node_label"]) == 2)
        with Path(str(prefix) + "_elements.csv").open(newline="") as stream:
            stress = next(row for row in csv.DictReader(stream)
                          if row["variable"] == "S" and row["component"] == "S11")
        predicted_stretch = frozen_area_stretch(increments)
        exact_u = (1.0 - 0.022 / 2.0) ** (1.0 / 3.0) - 1.0
        actual_u = float(node["u1"])
        observations.append({
            "increments": increments, "dt": 1.0 / increments,
            "return_code": run.returncode, "solver_completed": True,
            "actual_u1": actual_u, "actual_S11": float(stress["value"]),
            "exact_u1": exact_u, "frozen_area_predicted_u1": predicted_stretch - 1.0,
            "frozen_area_prediction_error": abs(actual_u - (predicted_stretch - 1.0)),
            "physical_displacement_error": abs(actual_u - exact_u),
            "physical_stress_error": abs(float(stress["value"]) + 1.0),
        })
    report = report_dir / "step_study.json"
    report.write_text(json.dumps(observations, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(observations, indent=2))


if __name__ == "__main__":
    main()
