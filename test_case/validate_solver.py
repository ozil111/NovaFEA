"""Run live validation through the SymTest CLI and record project evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from workflow_support import (
    add_python_scripts_to_path, load_cases, promote, provenance,
    render_markdown, stage_workspace, validation_evidence, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=['debug', 'release'], default='release')
    parser.add_argument('--solver', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--extractor-dir', type=Path)
    parser.add_argument('--promote-baseline', action='store_true')
    args, cli_args = parser.parse_known_args()
    # These options would invalidate evidence of a complete, live validation.
    reserved = {'--resume', '--last-failed', '--update-baseline', '--output-format',
                '--var', '--no-error-analysis', '--no-error-analysis-all',
                '--defaults', '--no-config'}
    if any(option.startswith('--') and any(
            name.startswith(option.split('=', 1)[0]) for name in reserved
    ) for option in cli_args):
        parser.error('validation requires fresh steps and fixed evidence variables; '
                     'use --solver / --extractor-dir; resume and baseline overwrite are disabled')
    if os.environ.get('NOVAFEA_SKIP_ABAQUS', '').strip().lower() in ('1', 'true', 'yes'):
        parser.error('validation requires Abaqus; remove NOVAFEA_SKIP_ABAQUS')
    source = Path(__file__).resolve().parent
    default_extractor = source.parent / 'extern' / 'extractODB'
    extractor = (args.extractor_dir or default_extractor).resolve()
    for name in ('extract_displacement_csv.py', 'extract_validation_csv.py'):
        if not (extractor / name).is_file():
            if extractor == default_extractor.resolve():
                parser.error(f'extractor submodule missing or incomplete: {default_extractor}; '
                             'run `git submodule update --init extern/extractODB` '
                             'or pass --extractor-dir')
            parser.error(f'Extractor script not found: {extractor / name}')
    solver = (args.solver or source.parent / 'bin' / args.mode.capitalize() /
              ('NovaFEA_app.exe' if os.name == 'nt' else 'NovaFEA_app')).resolve()
    if not solver.is_file():
        parser.error(f'Solver not found: {solver}')
    workspace = (args.workspace or source / '.work' / 'validation' / args.mode).resolve()
    add_python_scripts_to_path()
    inputs = stage_workspace(source, workspace)
    metadata = provenance(source, solver, inputs, extractor)
    report_dir = source / 'reports' / 'validation' / args.mode
    report_dir.mkdir(parents=True, exist_ok=True)
    # Validation defaults (parallel, error analysis) live in
    # .symtest/validation.json; --defaults replaces .symtest/symtest.json
    # for this run, mirroring the native `symtest run --defaults` entry.
    # The config file is passed explicitly: staged workspaces do not copy
    # *_cases.json, so the relative config_file in the defaults file
    # (meant for running inside test_case/) cannot resolve here.
    command = [sys.executable, '-m', 'symtest.cli', 'run',
               str(source / 'validation_cases.json'),
               '--defaults', str(source / '.symtest' / 'validation.json'),
               *cli_args,
               '--workspace', str(workspace),
               '--output-format', 'json',
               '--text-report', str(report_dir / 'test_report.txt'),
               '--html-report', str(report_dir / 'test_report.html'),
               '--junit-xml', str(report_dir / 'junit_report.xml'),
               '--var', f'solver={solver}', '--var', f'python={sys.executable}']
    if extractor:
        command += ['--var', f'extractor_dir={extractor}']
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
    # SymTest streams progress on stderr; stdout carries its JSON result only.
    result_path = report_dir / 'results.json'
    with result_path.open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, stdout=stream, env=env, cwd=source)
    try:
        results = json.loads(result_path.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        print(f'No usable SymTest result: {exc}', file=sys.stderr)
        return result.returncode or 1
    write_json(result_path, results)
    evidence = validation_evidence(metadata, results, workspace,
                                   load_cases(source / 'validation_cases.json'))
    write_json(report_dir / 'validation.json', evidence)
    (report_dir / 'validation.md').write_text(render_markdown(evidence), encoding='utf-8')
    if args.promote_baseline and result.returncode == 0:
        try:
            record = promote(source, workspace, evidence)
        except (ValueError, OSError, KeyError) as exc:
            print(f'Baseline promotion failed: {exc}', file=sys.stderr)
            return 1
        print(f'Promoted outputs and baselines. Validation record: {record}')
    print(f'Reports: {report_dir}')
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
