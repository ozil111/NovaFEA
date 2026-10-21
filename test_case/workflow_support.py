"""NovaFEA suite workspaces, validation evidence and baseline promotion.

symtest owns execution and verdicts. This module owns project artifacts only.
"""
import hashlib
import json
import math
import os
import re
import platform
import shutil
import subprocess
import sysconfig
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from symtest.config.import_expander import expand_imports


def load_cases(config):
    config = Path(config).resolve()
    return expand_imports(json.loads(config.read_text(encoding="utf-8")), config)["test_cases"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")



def add_python_scripts_to_path():
    """Expose console scripts from this interpreter's installation scheme."""
    # On Windows a system Python keeps scripts in <prefix>/Scripts, whereas
    # a venv puts both python.exe and console scripts in that directory.
    os.environ["PATH"] = os.pathsep.join(filter(None, (
        sysconfig.get_path("scripts"), os.environ.get("PATH", ""),
    )))


def declared_outputs(case, source):
    """Validate the built-in suite's cleanup contract before copying inputs."""
    execution = case.get("execution", {})
    steps = execution.get("steps", [])
    names = execution.get("outputs", []) + [
        name for step in steps for name in step.get("outputs", [])
    ]
    if not names:
        raise ValueError(f"{case.get('name')}: execution.outputs must declare generated artifacts")
    outputs = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{case['name']}: declared outputs must be nonempty paths")
        path = (source / name).resolve()
        if not path.is_relative_to(source) or "baselines" in path.parts or "benchmark" in path.parts:
            raise ValueError(f"{case['name']}: invalid declared output: {name}")
        outputs.add(path.relative_to(source).as_posix())
    for expected in [case.get("expected", {}), *(step.get("expected", {}) for step in steps)]:
        for spec in expected.get("compare_files", []):
            if "actual" in spec and (source / spec["actual"]).resolve() not in {source / name for name in outputs}:
                raise ValueError(f"{case['name']}: compared output is not declared in execution.outputs: {spec['actual']}")
    return outputs


def default_workspace(source, suite, mode):
    source = Path(source).resolve()
    return source if suite == "regression" else source / ".work" / suite / mode


def stage_workspace(source, workspace):
    """Copy inputs and frozen baselines, never checked-in generated outputs/ODBs."""
    source, workspace = Path(source).resolve(), Path(workspace).resolve()
    if source == workspace or source.is_relative_to(workspace):
        raise ValueError("Test workspace must be separate from source inputs")
    generated = set()
    for config in ("test_cases.json", "validation_cases.json"):
        for case in load_cases(source / config):
            generated.update(declared_outputs(case, source))
    files = []
    for path in source.rglob("*"):
        rel = path.relative_to(source)
        if any(part.startswith(".") or part in ("reports", "__pycache__") for part in rel.parts):
            continue
        if not path.is_file() or rel.as_posix() in generated:
            continue
        if path.suffix in (".inp", ".jsonc", ".nova", ".py", ".bdf", ".f06") or rel.parts[0] == "baselines" or "benchmark" in rel.parts:
            files.append((path, rel))
    # A removed source baseline must not survive in a reused work directory.
    for case in load_cases(source / "test_cases.json"):
        for spec in case.get("expected", {}).get("compare_files", []):
            if "baseline" not in spec:
                continue
            rel = Path(spec["baseline"])
            if not (source / rel).is_file():
                (workspace / rel).unlink(missing_ok=True)
    for path, rel in files:
        dest = workspace / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    return {rel.as_posix(): sha256(path) for path, rel in files if rel.parts[0] != "baselines"}


def git_output(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8").strip()


def abaqus_release():
    try:
        result = subprocess.run("abaqus information=release", shell=True, capture_output=True,
                                text=True, errors="replace", timeout=30)
        return next((line.strip() for line in result.stdout.splitlines()
                     if re.match(r"^Abaqus \d{4}", line)), f"unknown (exit {result.returncode})")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unknown ({type(exc).__name__})"


def provenance(source, solver, inputs, extractor_dir=None):
    root = Path(source).parent
    extractors = {p.name: sha256(p) for p in Path(extractor_dir).glob("*.py")} if extractor_dir else {}
    extractor_commit = "unknown (not a git repository)"
    extractor_dirty = "unknown (not a git repository)"
    if extractor_dir:
        try:
            extractor_commit = git_output(extractor_dir, "rev-parse", "HEAD")
            extractor_dirty = git_output(extractor_dir, "status", "--short")
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_output(root, "rev-parse", "HEAD"),
        "git_status": git_output(root, "status", "--short"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "symtest": version("symtest-cli"),
        "solver": {"name": Path(solver).name, "sha256": sha256(solver)},
        "inputs_sha256": inputs,
        "config_sha256": {p.relative_to(source).as_posix(): sha256(p) for p in Path(source).rglob("*cases.json") if not any(x.startswith(".") for x in p.relative_to(source).parts)},
        "extractors_sha256": extractors,
        "extractor_commit": extractor_commit,
        "extractor_dirty": extractor_dirty,
        "abaqus_release": abaqus_release(),
    }


def validation_evidence(metadata, results, workspace, cases):
    workspace = Path(workspace)
    metadata = dict(metadata)
    metadata["reference_mode"] = "live-abaqus"
    metadata["cases"] = []
    definitions = {c["name"]: c for c in cases}
    for detail in results["details"]:
        case = definitions[detail["name"]]
        comparisons = case.get("expected", {}).get("compare_files", [])
        hashes = {}
        for spec in comparisons:
            for key in ("actual", "baseline"):
                if key not in spec:
                    continue
                path = workspace / spec[key]
                if path.is_file():
                    hashes[spec[key]] = sha256(path)
        generated_hashes = {}
        for rel in declared_outputs(case, workspace):
            path = workspace / rel
            if path.is_file():
                generated_hashes[rel] = sha256(path)
        metadata["cases"].append({
            "name": detail["name"], "status": detail["status"],
            "reference": "legacy NovaFEA VTK" if detail["name"] == "tet4_mat1_im" else "Abaqus",
            "assertions": detail.get("assertion_results", []),
            "comparisons": comparisons, "artifacts_sha256": hashes,
            "generated_artifacts_sha256": generated_hashes,
            "steps": [{k: s.get(k) for k in ("step", "status")} for s in detail.get("step_results", [])],
            "failure_kind": detail.get("failure_kind"),
        })
    return metadata


def render_markdown(evidence):
    lines = ["# NovaFEA 验证记录", "", f"运行时间（UTC）：{evidence['created_utc']}", "",
             f"源代码 HEAD：`{evidence['git_commit']}`。工作树状态和文件 SHA-256 见同名 JSON。",
             "求解器可执行文件以 SHA-256 标识；HEAD 不证明该二进制由此提交构建。", "",
             "本次重新运行 Abaqus。tet4 用例仅对比历史 NovaFEA VTK，不属于 Abaqus 数值验证。", "",
             "| 用例 | 参考 | 结果 |", "|---|---|---|"]
    for case in evidence["cases"]:
        lines.append(f"| {case['name']} | {case['reference']} | {case['status']} |")
    lines += ["", "## 数值比较范围与误差", "",
              "统计沿用 symtest CSV 比较器，覆盖指定窗口内所有数值单元格（含编号）；不同物理量混合时不能把最大绝对误差解释为单一物理量的误差。近零参考值的相对误差可能很大，判定同时使用绝对容差。", "",
              "| 用例 / 输出 | rtol | atol | 行范围（含首尾） | 最大绝对误差 | RMS 绝对误差 |", "|---|---:|---:|---|---:|---:|"]
    for case in evidence["cases"]:
        # symtest emits case-level compare assertions in compare_files order.
        assertions = [a for a in case["assertions"] if a.get("assertion") == "compare_files"]
        stats = {spec["actual"]: a.get("error_stats") or {} for spec, a in zip(case["comparisons"], assertions)}
        for spec in case["comparisons"]:
            if spec["type"] != "csv":
                continue
            data = stats.get(spec["actual"], {})
            def number(key):
                value = data.get(key)
                return "—" if value is None else (f"{value:.6g}" if isinstance(value, (int, float)) else str(value))
            lines.append(f"| {case['name']} / {Path(spec['actual']).name} | {spec['rtol']} | {spec.get('atol', 1e-8)} | {str(spec.get('start_line', 1)) + '–' + str(spec['end_line']) if 'end_line' in spec else '全文件'} | {number('max_abs_error')} | {number('rms_abs_error')} |")
    lines += ["", "T05/T07 的 Abaqus 数值验收仅含位移；T02 单元场仅比较第 2–13 行。回归额外冻结完整单元场只能证明结果稳定，不能补充独立物理验证。", ""]
    return "\n".join(lines)


def promote(source, workspace, evidence):
    """Promote the selected cases only after every selected live validation passes."""
    if evidence.get("reference_mode") != "live-abaqus" or not evidence.get("cases") or any(c["status"] != "passed" for c in evidence["cases"]):
        raise ValueError("Baseline promotion requires every selected live validation case to pass")
    source, workspace = Path(source).resolve(), Path(workspace).resolve()
    regression = {c["name"]: c for c in load_cases(source / "test_cases.json")}
    validation = {c["name"]: c for c in load_cases(source / "validation_cases.json")}
    pending = []
    generated = {}
    for case in evidence["cases"]:
        for rel, expected_hash in case.get("artifacts_sha256", {}).items():
            if sha256(workspace / rel) != expected_hash:
                raise ValueError(f"Validation artifact changed before promotion: {rel}")
        for rel in declared_outputs(validation[case["name"]], source):
            actual = (workspace / rel).resolve()
            target = (source / rel).resolve()
            if not actual.is_relative_to(workspace) or not target.is_relative_to(source):
                raise ValueError(f"Promotion path escapes workspace or source: {rel}")
            data = actual.read_bytes()
            if not data:
                raise ValueError(f"Empty output: {actual}")
            expected_hash = case.get("generated_artifacts_sha256", {}).get(rel)
            if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
                raise ValueError(f"Validation artifact changed before promotion: {rel}")
            generated[rel] = (target, data)
        for spec in regression[case["name"]]["expected"]["compare_files"]:
            actual = (workspace / spec["actual"]).resolve()
            baseline = (source / spec["baseline"]).resolve()
            if not actual.is_relative_to(workspace) or not baseline.is_relative_to(source / "baselines" / "novafea"):
                raise ValueError("Promotion paths must stay inside the workspace and NovaFEA baselines")
            data = actual.read_bytes()  # Preflight every source before writing any baseline.
            if not data:
                raise ValueError(f"Empty output: {actual}")
            pending.append((baseline, data, spec["baseline"]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record = source.parent / "docs" / "validation" / stamp
    baseline_hashes = {rel: hashlib.sha256(data).hexdigest() for _, data, rel in pending}
    generated_hashes = {rel: hashlib.sha256(data).hexdigest() for rel, (_, data) in generated.items()}
    evidence = {**evidence, "promoted_baselines_sha256": baseline_hashes,
                "promoted_generated_sha256": generated_hashes}
    write_json(record.with_suffix(".json"), evidence)
    record.with_suffix(".md").write_text(render_markdown(evidence), encoding="utf-8")
    manifest_path = source / "baselines" / "novafea" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema_version": 1, "files": {}}
    for baseline, data, rel in pending:
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_bytes(data)
        manifest["files"][rel] = {"sha256": baseline_hashes[rel], "validation_record": record.with_suffix(".json").relative_to(source.parent).as_posix()}
    for target, data in generated.values():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    write_json(manifest_path, manifest)
    return record.with_suffix(".md")
