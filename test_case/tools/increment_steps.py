#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增量步 (每次尝试) 序列的采集工具。

Abaqus 用 .sta 记录每次增量尝试; NovaFea 在求解日志里打印每次尝试的目标
时间、步长与收敛迭代数。两侧输出同一 CSV schema, 供 symtest 的 csv 比较器
逐行对照:

    step,increment,attempt,dt,total_time,iterations,status

字段语义 (两侧一致):
  step         分析步号 (NovaFea 日志不含步号, 单步算例取 1)
  increment    增量号
  attempt      同一增量内的第几次尝试 (从 1 开始)
  dt           本次尝试的步长 (Abaqus: INC OF TIME; NovaFea: 日志 dt)
  total_time   尝试结束后已完成的累计时间 (被拒绝的尝试不推进时间)
  iterations   本次尝试的迭代数 (NovaFea 几何/线性求解失败时日志无计数, 留空)
  status       accepted / rejected

用法:
    python increment_steps.py abaqus <job>.sta <out>.csv
    python increment_steps.py novafea <solver>.log <out>.csv
"""

import argparse
import csv
import re
import sys
from pathlib import Path

HEADER = ["step", "increment", "attempt", "dt", "total_time", "iterations", "status"]

# .sta 数据行: STEP INC ATT SEVERE EQUIL TOTAL TOTAL_TIME STEP_TIME INC_OF_TIME
# 失败尝试的 ATT 带字母后缀 (如 1U)。
_STA_ROW_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)([A-Za-z]*)\s+"
    r"(\d+)\s+(\d+)\s+(\d+)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)"
)

_NOVA_ATTEMPT_RE = re.compile(r"Increment (\d+): t = (\S+) \(dt = (\S+)\)")
_NOVA_CONVERGED_RE = re.compile(r"Increment (\d+) converged in (\d+) iteration\(s\)\.")
_NOVA_NOT_CONVERGED_RE = re.compile(
    r"increment (\d+) did not converge in (\d+) iterations, cutting back\."
)
# 触发 cutback 但日志不给出迭代数的失败原因
_NOVA_CUTBACK_RE = re.compile(
    r"element geometry failure|linear solve failed|nonlinear tie rows invalid"
)


def parse_abaqus_sta(path):
    """从 Abaqus .sta 读取每次尝试记录。"""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _STA_ROW_RE.match(line)
        if not match:
            continue
        step, inc, att, flag = match.group(1, 2, 3, 4)
        total_iters = match.group(7)
        total_time = match.group(8)
        inc_of_time = match.group(10)
        rows.append({
            "step": int(step),
            "increment": int(inc),
            "attempt": int(att),
            "dt": float(inc_of_time),
            "total_time": float(total_time),
            "iterations": int(total_iters),
            # 尝试号后的字母标记 (U 等) 表示该尝试未被接受
            "status": "rejected" if flag else "accepted",
        })
    return rows


def parse_novafea_log(path):
    """从 NovaFea 求解日志读取每次尝试记录。"""
    rows = []
    attempts = {}
    current = None
    completed_time = 0.0

    def close(status, iterations):
        nonlocal current, completed_time
        if current is None:
            return
        current["status"] = status
        if iterations is not None:
            current["iterations"] = iterations
        if status == "accepted":
            completed_time = current.pop("_t_new")
            current["total_time"] = completed_time
        else:
            current.pop("_t_new")
            # 被拒绝的尝试不推进时间: 保留尝试开始前已完成的累计时间
            current["total_time"] = completed_time
        rows.append({key: current[key] for key in HEADER})
        current = None

    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _NOVA_ATTEMPT_RE.search(line)
        if match:
            # 上一尝试没有结论就出现新尝试, 说明它未被接受
            close("rejected", None)
            increment = int(match.group(1))
            attempt = attempts.get(increment, 0) + 1
            attempts[increment] = attempt
            current = {
                "step": 1,
                "increment": increment,
                "attempt": attempt,
                "dt": float(match.group(3)),
                "_t_new": float(match.group(2)),
                "iterations": "",
                "status": None,
            }
            continue
        if current is None:
            continue
        match = _NOVA_CONVERGED_RE.search(line)
        if match and int(match.group(1)) == current["increment"]:
            close("accepted", int(match.group(2)))
            continue
        match = _NOVA_NOT_CONVERGED_RE.search(line)
        if match and int(match.group(1)) == current["increment"]:
            close("rejected", int(match.group(2)))
            continue
        if _NOVA_CUTBACK_RE.search(line):
            close("rejected", None)
    close("rejected", None)
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for row in rows:
            writer.writerow([row[key] for key in HEADER])
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="增量步序列采集")
    parser.add_argument("source", choices=["abaqus", "novafea"])
    parser.add_argument("input", help=".sta (abaqus) 或求解日志 (novafea)")
    parser.add_argument("output", help="输出的增量步 CSV")
    args = parser.parse_args(argv)

    source = Path(args.input)
    if not source.is_file():
        sys.exit(f"错误: 输入文件不存在: {source}")
    rows = parse_abaqus_sta(source) if args.source == "abaqus" else parse_novafea_log(source)
    if not rows:
        sys.exit(f"错误: 未从 {source} 解析出任何增量尝试记录")
    write_csv(args.output, rows)
    accepted = sum(1 for row in rows if row["status"] == "accepted")
    print(f"[√] 增量步采集完成: {len(rows)} 次尝试 ({accepted} 次接受) -> {args.output}")


if __name__ == "__main__":
    main()
