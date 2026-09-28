"""Contract tests for the validation -> regression promotion boundary."""
import copy
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from workflow_support import (add_python_scripts_to_path, default_workspace, load_cases, promote,
                              render_markdown, sha256, stage_workspace, write_json)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'test_case'
        self.workspace = self.source / '.work' / 'validation'
        self.workspace.mkdir(parents=True)
        self.case = {
            'name': 'sample',
            'execution': {'steps': [{'command': '{python}', 'args': ['prepare_case.py', 'actual.csv']}]},
            'expected': {'compare_files': [{'actual': 'actual.csv', 'baseline': 'baselines/novafea/sample/golden.csv', 'type': 'csv', 'rtol': 1e-5, 'atol': 1e-8}]},
        }
        for name in ('test_cases.json', 'validation_cases.json'):
            write_json(self.source / name, {'test_cases': [self.case]})
        (self.workspace / 'actual.csv').write_text('value\n1.0\n', encoding='utf-8')
        self.evidence = {
            'reference_mode': 'live-abaqus', 'created_utc': '2026-09-22', 'git_commit': 'example',
            'cases': [{'name': 'sample', 'status': 'passed', 'reference': 'Abaqus', 'assertions': [], 'comparisons': [],
                       'artifacts_sha256': {'actual.csv': sha256(self.workspace / 'actual.csv')}}],
        }

    def test_failed_skipped_and_empty_runs_never_promote(self):
        for status in ('failed', 'skipped', 'xfailed', 'xpassed'):
            evidence = copy.deepcopy(self.evidence)
            evidence['cases'][0]['status'] = status
            with self.assertRaises(ValueError):
                promote(self.source, self.workspace, evidence)
        with self.assertRaises(ValueError):
            promote(self.source, self.workspace, {**self.evidence, 'cases': []})
        self.assertFalse((self.source / 'baselines').exists())

    def test_output_changed_after_validation_never_promotes(self):
        (self.workspace / 'actual.csv').write_text('value\n999\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed'):
            promote(self.source, self.workspace, self.evidence)
        self.assertFalse((self.source / 'baselines').exists())

    def test_missing_second_output_does_not_partially_update_baselines(self):
        case = copy.deepcopy(self.case)
        case['expected']['compare_files'].append({'actual': 'missing.csv', 'baseline': 'baselines/novafea/sample/missing.csv'})
        write_json(self.source / 'test_cases.json', {'test_cases': [case]})
        with self.assertRaises(FileNotFoundError):
            promote(self.source, self.workspace, self.evidence)
        self.assertFalse((self.source / 'baselines').exists())

    def test_success_promotes_novafea_bytes_and_records_provenance(self):
        record = promote(self.source, self.workspace, self.evidence)
        baseline = self.source / self.case['expected']['compare_files'][0]['baseline']
        self.assertEqual(baseline.read_bytes(), (self.workspace / 'actual.csv').read_bytes())
        self.assertEqual((self.source / 'actual.csv').read_bytes(), (self.workspace / 'actual.csv').read_bytes())
        self.assertTrue(record.is_file())
        manifest = json.loads((self.source / 'baselines/novafea/manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(next(iter(manifest['files'].values()))['sha256'], sha256(baseline))

    def test_promotion_copies_all_declared_outputs_and_records_their_hashes(self):
        case = copy.deepcopy(self.case)
        case['execution']['steps'][0]['args'].extend(['generated.jsonc', 'result.vtk'])
        write_json(self.source / 'validation_cases.json', {'test_cases': [case]})
        (self.source / 'generated.jsonc').write_text('stale', encoding='utf-8')
        (self.workspace / 'generated.jsonc').write_text('{"typeid": 1}', encoding='utf-8')
        (self.workspace / 'result.vtk').write_text('vtk result', encoding='utf-8')
        evidence = copy.deepcopy(self.evidence)
        evidence['cases'][0]['generated_artifacts_sha256'] = {
            name: sha256(self.workspace / name) for name in ('actual.csv', 'generated.jsonc', 'result.vtk')
        }
        record = promote(self.source, self.workspace, evidence)
        for name in ('actual.csv', 'generated.jsonc', 'result.vtk'):
            self.assertEqual((self.source / name).read_bytes(), (self.workspace / name).read_bytes())
        saved = json.loads(record.with_suffix('.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['promoted_generated_sha256'], evidence['cases'][0]['generated_artifacts_sha256'])

    def test_missing_declared_output_does_not_partially_promote(self):
        case = copy.deepcopy(self.case)
        case['execution']['steps'][0]['args'].append('missing.jsonc')
        write_json(self.source / 'validation_cases.json', {'test_cases': [case]})
        (self.source / 'actual.csv').write_text('old', encoding='utf-8')
        with self.assertRaises(FileNotFoundError):
            promote(self.source, self.workspace, self.evidence)
        self.assertEqual((self.source / 'actual.csv').read_text(encoding='utf-8'), 'old')
        self.assertFalse((self.source / 'baselines').exists())

    def test_staging_does_not_copy_old_outputs_or_keep_deleted_baselines(self):
        case = copy.deepcopy(self.case)
        case['execution']['steps'][0]['args'].append('generated.jsonc')
        for config in ('test_cases.json', 'validation_cases.json'):
            write_json(self.source / config, {'test_cases': [case]})
        # JSONC is an input candidate: CSV alone would be excluded by its suffix.
        (self.source / 'generated.jsonc').write_text('stale', encoding='utf-8')
        stale = self.workspace / self.case['expected']['compare_files'][0]['baseline']
        stale.parent.mkdir(parents=True)
        stale.write_text('stale', encoding='utf-8')
        stage_workspace(self.source, self.workspace)
        self.assertFalse((self.workspace / 'generated.jsonc').exists())
        self.assertFalse(stale.exists())

    def test_default_workspaces_keep_regression_in_source(self):
        self.assertEqual(default_workspace(self.source, 'regression', 'release'), self.source.resolve())
        self.assertEqual(default_workspace(self.source, 'validation', 'release'),
                         self.source.resolve() / '.work' / 'validation' / 'release')

    def test_console_scripts_are_found_for_system_python_and_venv_layouts(self):
        for layout in ('system', 'venv'):
            with self.subTest(layout=layout):
                prefix = Path(self.temp.name) / layout
                scripts = prefix / 'Scripts'
                scripts.mkdir(parents=True)
                executable = (prefix if layout == 'system' else scripts) / 'python.exe'
                probe = scripts / 'scripts-only-tool.exe'
                probe.touch()
                probe.chmod(0o755)
                original_path = str(Path(self.temp.name) / 'other-tools')
                with patch('sys.executable', str(executable)), \
                     patch('workflow_support.sysconfig.get_path', return_value=str(scripts)), \
                     patch.dict(os.environ, {'PATH': original_path}):
                    add_python_scripts_to_path()
                    self.assertEqual(shutil.which(probe.name), str(probe))
                    self.assertEqual(os.environ['PATH'].split(os.pathsep), [str(scripts), original_path])

    def test_both_suites_require_cleanup_as_the_first_step(self):
        for config in ('test_cases.json', 'validation_cases.json'):
            for case in load_cases(Path(__file__).parent / config):
                with self.subTest(config=config, case=case['name']):
                    first = case['execution']['steps'][0]
                    self.assertEqual(first['command'], '{python}')
                    self.assertEqual(first['args'][0], 'prepare_case.py')
                    self.assertGreater(len(first['args']), 1)
                    outputs = {Path(p) for p in first['args'][1:]}
                    for spec in case.get('expected', {}).get('compare_files', []):
                        self.assertIn(Path(spec['actual']), outputs)

    def test_broken_cleanup_contract_stops_staging_before_any_copy(self):
        (self.source / 'input.inp').write_text('input', encoding='utf-8')
        for config in ('test_cases.json', 'validation_cases.json'):
            for steps in ([], [{'command': '{solver}', 'args': ['prepare_case.py', 'actual.csv']}],
                          [{'command': '{python}', 'args': ['different.py', 'actual.csv']}],
                          [{'command': '{python}', 'args': ['prepare_case.py']}],
                          [{'command': '{python}', 'args': ['prepare_case.py', 'unrelated.csv']}]):
                with self.subTest(config=config, steps=steps):
                    broken = copy.deepcopy(self.case)
                    broken['execution']['steps'] = steps
                    write_json(self.source / config, {'test_cases': [broken]})
                    with self.assertRaises(ValueError):
                        stage_workspace(self.source, self.workspace)
                    self.assertFalse((self.workspace / 'input.inp').exists())
            write_json(self.source / config, {'test_cases': [self.case]})

    def test_subset_promotion_preserves_unselected_baseline_and_record(self):
        other = copy.deepcopy(self.case)
        other['name'] = 'unselected'
        spec = other['expected']['compare_files'][0]
        spec.update(actual='other.csv', baseline='baselines/novafea/unselected/golden.csv')
        write_json(self.source / 'test_cases.json', {'test_cases': [self.case, other]})
        baseline = self.source / spec['baseline']
        baseline.parent.mkdir(parents=True)
        baseline.write_bytes(b'previous baseline')
        original_record = {'sha256': sha256(baseline), 'validation_record': 'docs/validation/previous.json'}
        manifest_path = self.source / 'baselines/novafea/manifest.json'
        write_json(manifest_path, {'schema_version': 1, 'files': {spec['baseline']: original_record}})
        record = promote(self.source, self.workspace, self.evidence)
        self.assertEqual(baseline.read_bytes(), b'previous baseline')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['files'][spec['baseline']], original_record)
        saved = json.loads(record.with_suffix('.json').read_text(encoding='utf-8'))
        self.assertEqual([case['name'] for case in saved['cases']], ['sample'])

    def test_failure_in_selected_subset_prevents_even_passing_case_promotion(self):
        evidence = copy.deepcopy(self.evidence)
        evidence['cases'].append({'name': 'failed_selected_case', 'status': 'failed'})
        with self.assertRaises(ValueError):
            promote(self.source, self.workspace, evidence)
        self.assertFalse((self.source / 'baselines').exists())

    def test_markdown_uses_ordered_symtest_comparison_statistics(self):
        evidence = copy.deepcopy(self.evidence)
        evidence['cases'][0]['comparisons'] = self.case['expected']['compare_files']
        evidence['cases'][0]['assertions'] = [{'assertion': 'compare_files', 'passed': True,
                                              'error_stats': {'max_abs_error': 0.125, 'rms_abs_error': 0.0625}}]
        self.assertIn('0.125 | 0.0625', render_markdown(evidence))

    def test_evidence_json_remains_standard_json_for_infinite_relative_error(self):
        path = self.source / 'evidence.json'
        write_json(path, {'max_rel_error': float('inf')})
        def reject_constant(value):
            raise ValueError(value)
        result = json.loads(path.read_text(encoding='utf-8'), parse_constant=reject_constant)
        self.assertEqual(result['max_rel_error'], 'inf')

    def test_regression_configuration_never_invokes_abaqus(self):
        source = Path(__file__).parent
        for case in load_cases(source / 'test_cases.json'):
            for step in case['execution']['steps']:
                self.assertIn(step['command'], ('{python}', '{solver}'))
                if step['command'] == '{python}':
                    self.assertNotIn('run_abaqus', ' '.join(step['args']).lower())
            for spec in case.get('expected', {}).get('compare_files', []):
                # Baseline-less autonomous comparators (e.g. contact_physics)
                # carry no frozen reference; the prefix guard only applies
                # when a baseline is declared.
                if 'baseline' in spec:
                    self.assertTrue(spec['baseline'].startswith('baselines/novafea/'))


if __name__ == '__main__':
    unittest.main()
