#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the C3D8 large-deformation regression suite from the validation suite.

Reads implicit/element/c3d8_lg/validation_cases.json and derives
implicit/element/c3d8_lg/test_cases.json for the frozen-baseline regression
(docs/testing.md "开发阶段验证与基准晋升"):

  - Drop the live Abaqus benchmark step (`tools/run_abaqus_benchmark.py`);
    regression runs NovaFEA only and compares against baselines/novafea/.
  - Remap compare_files: the Abaqus reference CSVs become frozen NovaFEA
    baselines under `baselines/novafea/<case>/`; per-channel validation
    tolerances collapse to the project regression tolerance (rtol=1e-5,
    atol=1e-8, type csv).
  - Behavior-only cases (no compare_files, e.g. LG12 rejected flips) keep
    empty compare_files like the small-deformation T09 regression cases.
  - Baselines are written by `validate_solver.py --promote-baseline`, which
    requires each validation case name to exist here with baselines inside
    baselines/novafea (see workflow_support.promote).

Idempotent: rerunning regenerates the same file.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent          # test_case/tools
TEST_CASE_DIR = HERE.parent                     # test_case/
SUITE_DIR = TEST_CASE_DIR / 'implicit' / 'element' / 'c3d8_lg'

REG_NOTE = ('回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出作数值回归；'
            '模型与验收标准同 implicit/element/c3d8_lg/validation_cases.json。')
REGRESSION_TOLERANCE = {'rtol': 1e-05, 'atol': 1e-08}


def is_abaqus_step(step):
    args = step.get('args', [])
    return step.get('command') == '{python}' and any(
        'run_abaqus_benchmark' in str(a) for a in args)


def is_abaqus_output(rel):
    return '_abaqus_' in Path(rel).name


def regression_compare(spec, case_name):
    actual = spec['actual']
    # "./implicit/element/c3d8_lg/<dir>/<base>_abaqus_disp.csv" -> frozen NovaFEA output.
    stem = Path(actual).name                       # <base>_disp.csv / <base>_elements.csv
    baseline = f"baselines/novafea/{case_name}/{stem}"
    if spec.get('type') == 'element_fields':
        return {**{'actual': actual, 'baseline': baseline, 'type': 'csv'},
                **REGRESSION_TOLERANCE}
    out = {k: spec[k] for k in ('actual', 'baseline', 'type') if k in spec}
    out['baseline'] = baseline
    out.update({k: v for k, v in REGRESSION_TOLERANCE.items()})
    return out


def regression_compares(src, name):
    # 回归不运行 Abaqus；由 Abaqus 生成的输入/增量产物不进入回归比较。
    return [regression_compare(s, name)
            for s in src.get('expected', {}).get('compare_files', [])
            if not is_abaqus_output(s['actual'])]


def main():
    validation = json.loads(
        (SUITE_DIR / 'validation_cases.json').read_text(encoding='utf-8'))
    cases = []
    for src in validation['test_cases']:
        name = src['name']
        tags = [t for t in src['tags'] if t != 'validation']
        if 'regression' not in tags:
            tags.append('regression')
        desc = ' '.join(filter(None, (src.get('description', ''), REG_NOTE)))
        steps = [s for s in src['execution']['steps'] if not is_abaqus_step(s)]
        dropped = len(src['execution']['steps']) - len(steps)
        compares = regression_compares(src, name)
        if any(s.get('type') == 'element_fields' for s in src.get('expected', {}).get('compare_files', [])):
            print(f'{name}: element_fields -> csv rtol=1e-5 atol=1e-8')
        print(f'{name}: dropped {dropped} abaqus step(s), '
              f'{len(compares)} compare file(s)')
        outputs = [o for o in src['execution']['outputs']
                   if not is_abaqus_output(o)]
        cases.append({
            'name': name,
            'description': desc,
            'tags': tags,
            'variables': {'python': 'python',
                          'solver': '../bin/Release/NovaFEA_app'},
            'execution': {'outputs': outputs,
                          'steps': steps},
            'expected': {'compare_files': compares},
        })
    payload = {'test_cases': cases}
    target = SUITE_DIR / 'test_cases.json'
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf-8')
    print(f'wrote {target} ({len(cases)} cases)')


if __name__ == '__main__':
    main()
