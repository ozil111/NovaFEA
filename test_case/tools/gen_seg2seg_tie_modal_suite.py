#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 seg2seg tie 套件静力 inp 生成模态分析 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_seg2seg_tie_modal_suite.py          生成/覆盖全部用例
    python test_case/tools/gen_seg2seg_tie_modal_suite.py --check  只校验，不写入

输入: contact_implicit/seg2seg/suite/ 下的 40 个线性静力用例（不含 *_lg），
逐个读取 <case>/<case>.inp，确定性转换为模态版本。输出（路径相对 test_case/）:
    contact_implicit/seg2seg/modal_suite/<case>/<case>_modal.inp
    contact_implicit/seg2seg/modal_suite/<case>/import_export.nova
    contact_implicit/seg2seg/modal_suite/validation_cases.json

转换规则（模态分析建模约定）:
    1. 每个 *MATERIAL 的 *ELASTIC 数据行之后插入 *DENSITY（模态分析需要质量）。
       DENSITY 取 7.85e-9（tonne/mm^3，钢的典型值；模型长度单位为 mm）。
       刚度反差用例的两个 *MATERIAL 都会插入同一密度。
    2. *STATIC（含数据行）替换为 *FREQUENCY，请求前 NMODES=6 阶。
    3. 步内 *CLOAD 块整体删除（面压等价节点力载荷，模态无意义）。
    4. *BOUNDARY 数据行: 值为 0 的齐次约束保留；集名含 LOAD 的载荷行删除；
       其余非零值约束（如 s29 的指定位移）齐次化为 0.0——保留约束以消除
       刚体模态，载荷性质的指定位移则不应变成约束。
    5. *ELEMENT OUTPUT 块（EVOL 等静力场输出）删除；其余输出请求保留，
       *OUTPUT, FIELD, VARIABLE=PRESELECT 在频率步输出各阶振型 U。

用例名/描述沿用 suite/validation_cases.json（单一来源），模态信息追加在
描述之后。validation 配置比较 Abaqus .dat 特征值表提取的
<case>_modal_abaqus_frequency.csv 与 NovaFEA 输出 <case>_modal_frequency.csv
（频率为主比较量；振型存在归一化与符号翻转，不纳入数值比较）。

确定性: 同一输入永远产生字节级相同的文件；--check 比较磁盘内容后报告差异。
"""

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 模态建模常量
# ---------------------------------------------------------------------------
NMODES = 6            # *FREQUENCY 请求的模态阶数
DENSITY = 7.85e-9     # tonne/mm^3，钢的典型值（模型长度单位 mm）
DENSITY_LINE = '%.2E,0.0' % DENSITY   # '7.85E-09,0.0'

SUITE_REL = Path('contact_implicit/seg2seg/suite')
MODAL_REL = Path('contact_implicit/seg2seg/modal_suite')
EXPECTED_CASES = 40

STR_NL = '\n'


def suite_case_dirs(test_case_dir):
    """按目录名排序返回套件 40 个线性静力用例目录（不含 *_lg）。"""
    suite_dir = test_case_dir / SUITE_REL
    cases = sorted(p.name for p in suite_dir.iterdir()
                   if p.is_dir() and not p.name.endswith('_lg')
                   and (p / (p.name + '.inp')).is_file())
    if len(cases) != EXPECTED_CASES:
        raise SystemExit('错误: 期望 %d 个套件用例，找到 %d 个: %s'
                         % (EXPECTED_CASES, len(cases), cases))
    return cases


def boundary_data_line(line, case):
    """转换 *BOUNDARY 数据行；返回 None 表示删除。"""
    tokens = [t.strip() for t in line.split(',')]
    if len(tokens) != 4:
        raise SystemExit('错误: %s 无法解析的 *BOUNDARY 数据行: %r' % (case, line))
    set_name, dof1, dof2, value = tokens
    try:
        val = float(value)
    except ValueError:
        raise SystemExit('错误: %s 非数值的 *BOUNDARY 值: %r' % (case, line))
    if val == 0.0:
        return line                    # 齐次约束保留
    if 'LOAD' in set_name.upper():
        return None                    # 位移载荷行删除
    return '%s,%s,%s,0.0' % (set_name, dof1, dof2)   # 约束齐次化


def to_modal_lines(src_lines, case):
    """把静力 inp 行列表转换为模态 inp 行列表。"""
    out = []
    i, n = 0, len(src_lines)

    def kw_of(line):
        return line.split(',')[0].strip().upper()

    while i < n:
        line = src_lines[i]
        kw = kw_of(line)
        if kw == '*HEADING':
            out.append(line)
            out.append(src_lines[i + 1])       # 原标题行
            out.append('** modal: 由 suite/%s/%s.inp 转换; *FREQUENCY 前 %d 阶,'
                       ' *DENSITY %s (tonne/mm^3)'
                       % (case, case, NMODES, DENSITY_LINE))
            i += 2
        elif kw == '*MATERIAL':
            out.append(line)
            i += 1
            while i < n:
                sub = src_lines[i]
                if sub.startswith('*'):
                    if kw_of(sub) == '*ELASTIC':
                        out.append(sub)
                        i += 1
                        while i < n and not src_lines[i].startswith('*'):
                            out.append(src_lines[i])   # *ELASTIC 数据行
                            i += 1
                        out.append('*DENSITY')
                        out.append(DENSITY_LINE)
                        continue
                    break          # 其他关键字 => *MATERIAL 块结束
                out.append(sub)
                i += 1
        elif kw == '*STATIC':
            out.append('*FREQUENCY')
            i += 1
            while i < n and not src_lines[i].startswith('*'):
                i += 1                     # 丢弃 *STATIC 数据行
            out.append(str(NMODES))
        elif kw == '*CLOAD':
            i += 1
            while i < n and not src_lines[i].startswith('*'):
                i += 1                     # 删除载荷块
        elif kw == '*ELEMENT OUTPUT':
            i += 1
            while i < n and not src_lines[i].startswith('*'):
                i += 1                     # 删除静力场输出
        elif kw == '*BOUNDARY':
            out.append(line)
            i += 1
            while i < n and not src_lines[i].startswith('*'):
                converted = boundary_data_line(src_lines[i], case)
                if converted is not None:
                    out.append(converted)
                i += 1
        else:
            out.append(line)
            i += 1
    return out


def convert_case(case):
    """返回该用例的 (modal_inp_text, import_export_nova_text)。"""
    inp_rel = (MODAL_REL / case / (case + '_modal.inp')).as_posix()
    nova_rel = (MODAL_REL / case / 'import_export.nova').as_posix()
    src_text = (Path('test_case') / SUITE_REL / case / (case + '.inp')).read_text(
        encoding='utf-8')
    modal_text = STR_NL.join(to_modal_lines(src_text.split(STR_NL), case))
    nova_text = STR_NL.join([
        '# NovaFEA 预处理管线: Abaqus inp -> NovaFEA jsonc',
        'import ' + inp_rel,
        'info',
        'save ' + (MODAL_REL / case / (case + '_modal.jsonc')).as_posix(),
        '',
    ])
    return modal_text, nova_text


def load_suite_entries(test_case_dir, cases):
    """从 suite/validation_cases.json 取用例描述（单一来源）。"""
    data = json.loads((test_case_dir / SUITE_REL / 'validation_cases.json')
                      .read_text(encoding='utf-8'))
    prefix = 'seg2seg_tie_'
    by_case = {}
    for entry in data['test_cases']:
        case = entry['name'][len(prefix):]
        by_case[case] = entry
    missing = [c for c in cases if c not in by_case]
    if missing:
        raise SystemExit('错误: suite/validation_cases.json 缺少用例: %s' % missing)
    return by_case


def modal_validation_entry(case, suite_entry):
    """构造单个模态 validation 用例配置。"""
    case_dir = (MODAL_REL / case).as_posix()
    inp_rel = case_dir + '/' + case + '_modal.inp'
    nova_rel = case_dir + '/import_export.nova'
    jsonc_rel = case_dir + '/' + case + '_modal.jsonc'
    freq_rel = case_dir + '/' + case + '_modal_frequency.csv'
    aba_freq_rel = case_dir + '/' + case + '_modal_abaqus_frequency.csv'
    description = ('模态: ' + suite_entry['description']
                   + ' *FREQUENCY 前 %d 阶, *DENSITY %s (tonne/mm^3)；'
                     'Abaqus .dat 特征值表提取频率 CSV 与 NovaFEA 输出对比。'
                   % (NMODES, DENSITY_LINE))
    return {
        'name': 'seg2seg_tie_modal_' + case,
        'description': description,
        'tags': ['seg2seg', 'tie', 'modal', 'validation', 'suite'],
        'variables': {
            'python': 'python',
            'solver': '../bin/Release/NovaFEA_app',
        },
        'execution': {
            'outputs': [jsonc_rel, freq_rel],
            'steps': [
                {
                    'command': '{python}',
                    'args': [
                        'tools/run_abaqus_benchmark.py',
                        inp_rel,
                        '--modal',
                        '--extractor-dir',
                        '{extractor_dir}',
                    ],
                    'timeout': 900,
                    'expected': {
                        'return_code': 0,
                        'output_contains': ['运行完成'],
                    },
                },
                {
                    'command': '{solver}',
                    'args': ['-s', nova_rel],
                    'timeout': 300,
                    'expected': {
                        'return_code': 0,
                        'output_contains': ['Application finished successfully'],
                    },
                },
                {
                    'command': '{solver}',
                    'args': ['-i', jsonc_rel, '--output-csv',
                             case_dir + '/' + case + '_modal'],
                    'timeout': 900,
                    'expected': {
                        'return_code': 0,
                        'output_contains': ['Application finished successfully'],
                    },
                },
            ],
        },
        'expected': {
            'compare_files': [
                {
                    'baseline': './' + aba_freq_rel,
                    'actual': './' + freq_rel,
                    'type': 'csv',
                    'rtol': 0.02,
                    'atol': 1e-08,
                },
            ],
        },
    }


def build_validation_json(test_case_dir, cases):
    suite_entries = load_suite_entries(test_case_dir, cases)
    return {
        'test_cases': [modal_validation_entry(c, suite_entries[c])
                       for c in cases],
    }


def render_files(test_case_dir):
    """返回 {相对路径: 文本}，确定性输出。"""
    cases = suite_case_dirs(test_case_dir)
    files = {}
    for case in cases:
        modal_text, nova_text = convert_case(case)
        files[MODAL_REL / case / (case + '_modal.inp')] = modal_text
        files[MODAL_REL / case / 'import_export.nova'] = nova_text
    validation = build_validation_json(test_case_dir, cases)
    files[MODAL_REL / 'validation_cases.json'] = (
        json.dumps(validation, indent=2, ensure_ascii=False) + STR_NL)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description='seg2seg tie 模态套件生成器')
    ap.add_argument('--check', action='store_true',
                    help='只校验，不写入；报告缺失或内容不一致的文件')
    args = ap.parse_args(argv)

    test_case_dir = Path('test_case')
    if not test_case_dir.is_dir():
        raise SystemExit('错误: 请在 NovaFea 仓库根目录运行')

    files = render_files(test_case_dir)

    if args.check:
        problems = []
        for rel_path, text in sorted(files.items()):
            target = test_case_dir / rel_path
            if not target.is_file():
                problems.append('缺失: %s' % rel_path)
            elif target.read_text(encoding='utf-8') != text:
                problems.append('不一致: %s' % rel_path)
        if problems:
            print('\n'.join(problems))
            raise SystemExit('错误: %d 个文件与生成结果不一致' % len(problems))
        print('校验通过: %d 个文件与生成结果一致' % len(files))
        return

    for rel_path, text in sorted(files.items()):
        target = test_case_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    print('生成完成: %d 个文件' % len(files))


if __name__ == '__main__':
    main(sys.argv[1:])
