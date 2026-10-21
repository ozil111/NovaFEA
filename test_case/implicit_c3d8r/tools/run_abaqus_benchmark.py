#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行 Abaqus 原生 C3D8R 求解并提取 benchmark CSV。

用法:
    python run_abaqus_benchmark.py <inp_file>

工作流程:
  1. cd 到 inp 所在目录, 运行 `abaqus job=<stem> int ask=off`
  2. 提取位移 CSV -> <stem>_abaqus_disp.csv
  3. 提取单元场 CSV -> <stem>_abaqus_elements.csv
  4. 清理 Abaqus 中间文件, 仅保留 .inp 和 .odb

输出的 benchmark CSV 格式与 NovaFEA --output-csv 目标一致:
  - _disp.csv:  instance,node_label,u1,u2,u3,mag
  - _elements.csv: variable,component,location,instance,element_label,node_label,integration_point,value
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Abaqus 运行产生的中间文件后缀 (将被清理)
ABAQUS_SCRATCH_EXTS = {
    '.abq', '.com', '.dat', '.mdl', '.msg', '.pac', '.prt',
    '.res', '.sel', '.sta', '.stt', '.log', '.rpy', '.rpyc',
    '.exception', '.SMABulk', '.SimConDB', '.sim',
}
KEEP_EXTS = {'.inp', '.odb'}


def _is_job_file(stem, job_lower):
    if stem == job_lower:
        return True
    prefix = job_lower + '_x'
    return stem.startswith(prefix) and stem[len(prefix):].isdigit()


def cleanup(job_dir, job):
    """删除 job 相关的 Abaqus 中间文件, 仅保留 .inp/.odb。"""
    job_lower = job.lower()
    removed = []
    for f in Path(job_dir).iterdir():
        if not f.is_file():
            continue
        if f.suffix.lower() in KEEP_EXTS:
            continue
        if not _is_job_file(f.stem.lower(), job_lower):
            continue
        if f.suffix in ABAQUS_SCRATCH_EXTS:
            f.unlink()
            removed.append(f.name)
    return removed


def main(argv=None):
    ap = argparse.ArgumentParser(description='Abaqus benchmark 生成器')
    ap.add_argument('inp', help='inp 文件路径')
    ap.add_argument('--job', default=None, help='Abaqus job 名 (默认取 inp 文件名 stem)')
    ap.add_argument('--extractor-dir', type=Path, default=None)
    ap.add_argument('--element-fields', default=None,
                    help='单元场变量列表(逗号分隔), 透传给 extract_validation_csv.py。'
                         '默认不传, 使用提取脚本的内置默认 (S,LE,E,SDV,EVOL,ENER)。'
                         'NLGEOM 基准可传 "S,LE,EVOL"')
    ap.add_argument('--extract-only', action='store_true',
                    help='跳过 Abaqus 求解, 直接从已有 ODB 提取基准 CSV '
                         '(适用于已手工求解过的大模型, 避免每轮验证重跑 Abaqus)')
    ap.add_argument('--odb', default=None,
                    help='ODB 文件路径 (默认 <inp目录>/<job>.odb; --extract-only 时'
                         '可指向外部目录的已有 ODB)')
    args = ap.parse_args(argv)

    if os.environ.get('NOVAFEA_SKIP_ABAQUS', '').strip().lower() in ('1', 'true', 'yes'):
        sys.exit("错误: validation 必须运行 Abaqus；无 Abaqus 请运行 --suite regression")

    inp = Path(args.inp).resolve()
    if not inp.exists():
        sys.exit(f"错误: 输入文件不存在: {inp}")

    job_dir = inp.parent
    job = args.job or inp.stem

    # ---- 定位 extractODB 脚本 ----
    # 默认使用 extern/extractODB 子模块（独立仓库 ozil111/extractODB）；
    # 也可通过 --extractor-dir 显式指定（如开发中的提取器目录）。
    default_dir = Path(__file__).resolve().parents[3] / 'extern' / 'extractODB'
    script_dir = args.extractor_dir or default_dir
    extract_disp = script_dir / 'extract_displacement_csv.py'
    extract_elem = script_dir / 'extract_validation_csv.py'

    for script in (extract_disp, extract_elem):
        if not script.is_file():
            if script_dir == default_dir:
                sys.exit('错误: extern/extractODB 子模块未初始化，'
                         '请运行 `git submodule update --init extern/extractODB`，'
                         '或通过 --extractor-dir 指定提取脚本目录')
            sys.exit(f'错误: 提取脚本不存在: {script}')
    odb_file = (Path(args.odb).resolve() if args.odb
                else job_dir / f'{job}.odb')
    # 仅删除旧基准 CSV; ODB 是否删除取决于运行模式
    for suffix in ('_abaqus_disp.csv', '_abaqus_elements.csv'):
        (job_dir / f'{job}{suffix}').unlink(missing_ok=True)

    if args.extract_only:
        # ---- extract-only: 复用已有 ODB, 不重跑 Abaqus ----
        if not odb_file.exists():
            sys.exit(f'错误: --extract-only 需要 ODB 已存在: {odb_file}')
        print(f'[*] extract-only: 使用已有 ODB {odb_file}')
    else:
        # ---- Step 1: 运行 Abaqus (标准 C3D8R, 不用 VUEL) ----
        odb_file.unlink(missing_ok=True)
        cmd = f'abaqus job={job} int ask=off'
        print(f"[*] 工作目录: {job_dir}")
        print(f"[*] 运行命令: {cmd}")
        print('-' * 60)
        ret = subprocess.run(cmd, cwd=str(job_dir), shell=True)
        print('-' * 60)
        if ret.returncode != 0:
            sys.exit(f"错误: Abaqus 运行失败 (返回码 {ret.returncode})")

        if not odb_file.exists():
            sys.exit(f"错误: ODB 未生成: {odb_file}")

    # ---- Step 2: 提取位移 CSV ----
    disp_csv = job_dir / f'{job}_abaqus_disp.csv'
    if extract_disp.exists():
        ext_cmd = f'abaqus python "{extract_disp}" "{odb_file}" "{disp_csv}"'
        print(f"[*] 提取位移: {ext_cmd}")
        print('-' * 60)
        ext_ret = subprocess.run(ext_cmd, cwd=str(job_dir), shell=True)
        print('-' * 60)
        if ext_ret.returncode != 0:
            sys.exit(f"错误: 位移提取失败 (返回码 {ext_ret.returncode})")
    else:
        print(f"[!] 跳过位移提取: 脚本不存在 ({extract_disp})")

    # ---- Step 3: 提取单元场 CSV (S, E) ----
    elem_prefix = job_dir / f'{job}_abaqus'
    if extract_elem.exists():
        ext_cmd = f'abaqus python "{extract_elem}" "{odb_file}" --prefix "{elem_prefix}"'
        if args.element_fields:
            ext_cmd += f' --element-fields "{args.element_fields}"'
        print(f"[*] 提取单元场: {ext_cmd}")
        print('-' * 60)
        ext_ret = subprocess.run(ext_cmd, cwd=str(job_dir), shell=True)
        print('-' * 60)
        if ext_ret.returncode != 0:
            sys.exit(f"错误: 单元场提取失败 (返回码 {ext_ret.returncode})")
    else:
        print(f"[!] 跳过单元场提取: 脚本不存在 ({extract_elem})")

    for output in (disp_csv, job_dir / f'{job}_abaqus_elements.csv'):
        if not output.is_file() or output.stat().st_size == 0:
            sys.exit(f'错误: 提取结果不存在或为空: {output}')

    # ---- Step 4: 清理 ----
    removed = cleanup(job_dir, job)
    summary = ', '.join(removed) if removed else '无'
    print(f"[√] 运行完成, 已清理 {len(removed)} 个中间文件: {summary}")


if __name__ == '__main__':
    main()
