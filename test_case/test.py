#!/usr/bin/env python
"""NovaFEA tests: regression by default, live Abaqus validation on request.

python test_case/test.py --suite regression
python test_case/test.py --suite validation --workers 1
python test_case/test.py --suite validation --promote-baseline

Regression runs in test_case/ by default; validation runs in .work/validation/<mode>.
Reports are written to reports/<suite>/<mode>.
"""

import argparse
import logging
import os
import sys

from workflow_support import (declared_outputs, default_workspace, stage_workspace,
                              provenance, validation_evidence,
                              render_markdown, write_json, load_cases, promote,
                              add_python_scripts_to_path)
from pathlib import Path

from symtest.runners import (
    ParallelJSONRunner,
    ParallelYAMLRunner,
)
from symtest.utils.report_generator import ReportGenerator
from symtest import write_junit_xml, setup_console_logging


def _auto_create_runner(config_file, workspace, max_workers, execution_mode,
                        test_case_filter, test_case_tag_filter,
                        update_baseline, update_history, last_failed, resume, history_dir,
                        regression_threshold, variables, **extra_kwargs):
    """根据配置文件扩展名自动选择 JSON 或 YAML runner。"""
    ext = Path(config_file).suffix.lower()
    common_kwargs = dict(
        config_file=config_file,
        workspace=workspace,
        max_workers=max_workers,
        execution_mode=execution_mode,
        test_case_filter=test_case_filter,
        test_case_tag_filter=test_case_tag_filter,
        update_baseline=update_baseline,
        update_history=update_history,
        last_failed=last_failed,
        resume=resume,
        history_dir=history_dir,
        regression_threshold=regression_threshold,
        variables=variables,
    )
    common_kwargs.update(extra_kwargs)

    if ext == ".json":
        return ParallelJSONRunner(**common_kwargs)
    elif ext in (".yaml", ".yml"):
        return ParallelYAMLRunner(**common_kwargs)
    else:
        raise ValueError(
            f"Unsupported config file format '{ext}'. "
            f"Expected .json, .yaml, or .yml."
        )


def main():
    parser = argparse.ArgumentParser(
        description="NovaFEA 回归 / Abaqus 验证",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python test_case/test.py --suite regression --mode release
  python test_case/test.py --suite validation -t c3d8r_im_t01 --workers 1
  python test_case/test.py --suite validation --promote-baseline
  python test_case/test.py --suite regression --last-failed
        """,
    )

    # ---- 位置参数 ----
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="测试配置文件路径（.json 或 .yaml），默认按 --suite 选择内置配置",
    )

    # ---- 用例过滤 ----
    parser.add_argument(
        "--test-target", "-t",
        nargs="+",
        default=None,
        help="指定要运行的测试案例名称，支持多个，例如: --test-target alpha gamma",
    )
    parser.add_argument(
        "--tag",
        nargs="+",
        default=None,
        dest="test_tag",
        help="按标签过滤测试案例，支持多个（OR 关系），例如: --tag smoke --tag regression",
    )

    # ---- 运行模式 ----
    parser.add_argument(
        "--last-failed",
        action="store_true",
        default=False,
        help="只运行上次失败的用例（覆盖式更新，适合 AI 迭代修复）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="断点续跑序列用例，跳过已通过的步骤",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        default=False,
        help="已禁用；请使用 --suite validation --promote-baseline",
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        default=False,
        help="不询问并确认更新基线（非交互环境中与 --update-baseline 一起使用）",
    )
    parser.add_argument(
        "--update-history",
        action="store_true",
        default=False,
        help="清零本次运行涉及的 case 的历史耗时记录，重新建立回归基线",
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        default=False,
        help="启用数值比较的流式误差统计（CSV/HDF5）："
             "total_numeric_cells、mismatched_cells、"
             "max_abs/rel_error、mean/rms_abs_error",
    )

    # ---- 输出 ----
    parser.add_argument(
        "--junit-xml",
        default=None,
        metavar="PATH",
        help="JUnit XML 报告输出路径（供 Jenkins/GitLab CI 解析）",
    )
    parser.add_argument(
        "--report",
        default=None,
        metavar="PATH",
        help="文本报告路径，默认 reports/<suite>/<mode>/test_report.txt",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="详细输出（DEBUG 级别日志）",
    )

    # ---- 并行配置 ----
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        help="并行工作线程数，默认 4",
    )
    parser.add_argument(
        "--execution-mode",
        choices=["thread", "process"],
        default="thread",
        help="并行执行模式：thread（默认，支持资源感知调度）或 process（进程隔离）",
    )

    # ---- 工作区与高级选项 ----
    parser.add_argument(
        "--workspace",
        default=None,
        help="测试工作目录；regression 默认 test_case/，validation 默认 .work/validation/<mode>",
    )
    parser.add_argument(
        "--history-dir",
        default=".symtest",
        help="历史记录目录，默认 .symtest（用于智能调度排序与回归检测）",
    )
    parser.add_argument(
        "--regression-threshold",
        type=float,
        default=1.5,
        help="回归检测阈值（耗时倍数），默认 1.5 倍",
    )

    # ---- 模板变量（占位符替换） ----
    parser.add_argument(
        "--var",
        nargs="+",
        default=None,
        dest="variables_raw",
        help="模板变量替换，格式 KEY=VALUE，例如：--var solver=/path/to/solver.exe",
    )

    # ---- 求解器构建模式 ----
    parser.add_argument(
        "--mode",
        choices=["debug", "release"],
        default=None,
        help="求解器构建模式，决定 {solver} 占位符指向 bin/Debug 还是 bin/Release；"
             "默认 debug",
    )

    # ---- 自定义比较器插件 ----
    parser.add_argument(
        "--plugin-dir",
        nargs="+",
        default=None,
        help="额外比较器插件目录（可包含 *_comparator.py）。"
             "工作区 comparators/ 目录始终自动探测。",
    )

    parser.add_argument("--suite", choices=["regression", "validation"], default="regression",
                        help="regression 使用 NovaFEA 冻结基准；validation 实际运行 Abaqus")
    parser.add_argument("--promote-baseline", action="store_true",
                        help="本次选中的 validation 用例全部通过后，晋升声明的输出、NovaFEA 基准并保存验证文档")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    if args.update_baseline:
        parser.error("本项目使用 --suite validation --promote-baseline 更新基准，禁止覆盖独立参考结果")
    if args.suite == "validation" and args.resume:
        parser.error("选中的 validation 用例必须完整执行全部步骤；--resume 仅供 regression 使用")
    if args.promote_baseline and (args.suite != "validation" or args.config or args.last_failed):
        parser.error("--promote-baseline 仅支持内置 validation，可用 -t 选择用例，不可与 --last-failed 混用")
    if args.suite == "validation" and os.environ.get("NOVAFEA_SKIP_ABAQUS", "").strip().lower() in ("1", "true", "yes"):
        parser.error("validation 不能跳过 Abaqus；请移除 NOVAFEA_SKIP_ABAQUS 或运行 regression")
    add_python_scripts_to_path()


    # ---- 日志配置 ----
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_console_logging(level=log_level)

    # ---- 解析模板变量 ----
    variables = {}
    if args.variables_raw:
        for item in args.variables_raw:
            if "=" not in item:
                parser.error(f"Invalid --var format: '{item}' (expected KEY=VALUE)")
            key, value = item.split("=", 1)
            variables[key.strip()] = value.strip()

    # ---- solver 占位符默认值 ----
    # 优先使用显式传入的 --var solver=...；否则按 --mode 推导（默认 debug）。
    if "solver" not in variables:
        solver_dir = "Release" if args.mode == "release" else "Debug"
        # 基于脚本自身位置推导 solver 路径，避免依赖调用方的 cwd
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Executable suffix is platform dependent (.exe only on Windows)
        solver_exe = "NovaFEA_app.exe" if os.name == "nt" else "NovaFEA_app"
        solver_path = os.path.join(script_dir, "..", "bin", solver_dir, solver_exe)
        if not os.path.isfile(solver_path):
            print(
                f"Error: Solver not found at {solver_path}. "
                f"Build it first (run_build_and_test.py --build) or pass --var solver=<path>.",
                file=sys.stderr,
            )
            return 1
        variables["solver"] = solver_path

    variables["solver"] = str(Path(variables["solver"]).resolve())
    variables.setdefault("python", sys.executable)
    variables.setdefault("extractor_dir", str(source.parent / "extern" / "vuel" / "extractODB"))

    mode_name = args.mode or "debug"
    if args.workspace:
        workspace = Path(args.workspace).resolve()
    elif args.config:
        workspace = source / ".work" / args.suite / mode_name
    else:
        workspace = default_workspace(source, args.suite, mode_name)
    config_file = str(Path(args.config).resolve()) if args.config else str(source / ("test_cases.json" if args.suite == "regression" else "validation_cases.json"))
    try:
        if args.config:
            inputs = {}
        elif workspace == source and args.suite == "regression":
            for case in load_cases(config_file):
                declared_outputs(case, source)
            inputs = {}
        else:
            inputs = stage_workspace(source, workspace)
    except ValueError as exc:
        parser.error(str(exc))
    report_dir = source / "reports" / args.suite / mode_name
    report_dir.mkdir(parents=True, exist_ok=True)
    metadata = provenance(source, variables["solver"], inputs, variables["extractor_dir"]) if args.suite == "validation" and not args.config else None

    # ---- 创建 runner ----
    runner = _auto_create_runner(
        config_file=config_file,
        workspace=workspace,
        max_workers=args.workers,
        execution_mode=args.execution_mode,
        test_case_filter=args.test_target,
        test_case_tag_filter=args.test_tag,
        update_baseline=args.update_baseline,
        update_history=args.update_history,
        last_failed=args.last_failed,
        resume=args.resume,
        history_dir=args.history_dir,
        regression_threshold=args.regression_threshold,
        variables=variables,
        plugin_dirs=args.plugin_dir,
        error_analysis=args.error_analysis or args.suite == "validation",
    )

    # ---- 运行测试 ----
    success = runner.run_tests()

    # ---- 文本报告落盘 ----
    report_path = report_dir / (args.report or "test_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = ReportGenerator(runner.results, report_path)
    report.save_report()

    # ---- JUnit XML 报告（CI 集成） ----
    if args.junit_xml:
        junit_path = (
            str(report_dir / args.junit_xml)
            if not os.path.isabs(args.junit_xml)
            else args.junit_xml
        )
        write_junit_xml(
            runner.results,
            junit_path,
            suite_name=os.path.splitext(os.path.basename(config_file))[0],
        )

    write_json(report_dir / "results.json", runner.results)
    if metadata is not None:
        evidence = validation_evidence(metadata, runner.results, workspace, load_cases(config_file))
        write_json(report_dir / "validation.json", evidence)
        (report_dir / "validation.md").write_text(render_markdown(evidence), encoding="utf-8")
        if args.promote_baseline and success:
            try:
                record = promote(source, workspace, evidence)
                print(f"NovaFEA outputs and baselines promoted. Validation record: {record}")
            except (ValueError, OSError, KeyError) as exc:
                print(f"Baseline promotion failed: {exc}", file=sys.stderr)
                return 1
    print(f"Reports: {report_dir}")

    # ---- 退出码 ----
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
