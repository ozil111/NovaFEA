"""Shared validation checks for single-correction S1 pressure cases."""

DEFAULT = "t07_dload_s1_lg"
UNSYMM = DEFAULT + "_unsymm"


def configure(entry, element, name):
    mode = "UNSYMM=YES" if name == UNSYMM else "默认矩阵策略"
    entry["description"] = f"{element} S1 随动压力，单增量首次牛顿修正对照 Abaqus {mode}。"
    entry["tags"].append("pressure_tangent")
    run = entry["execution"]
    run["steps"][-1]["expected"]["output_contains"] = [
        "Application finished successfully", "Increment 1 converged in 1 iteration(s)."]
    comparisons = entry["expected"]["compare_files"]
    disp, fields = comparisons
    disp.update(rtol=1e-5, atol=1e-12)
    fields.update(type="element_fields", rtol=1e-5, atol=1e-6,
                  channels={"S": {"atol": 1e-6}, "LE": {"atol": 1e-12},
                            "EVOL": {"atol": 1e-8}})
    # Subsequent corrections could hide the difference in the first tangent.
    increments = disp["baseline"].replace("_disp.csv", "_increments.csv")
    run["outputs"].append(increments.removeprefix("./"))
    comparisons.insert(0, {"baseline": "./tools/benchmark/one_iteration.csv",
                           "actual": increments, "type": "csv", "rtol": 0, "atol": 0})
