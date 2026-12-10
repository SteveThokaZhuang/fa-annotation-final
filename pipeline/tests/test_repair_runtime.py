"""Regression checks for the VAD-to-ROVER repair launch path."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_pipeline import cli, runtime_cache


class RepairRuntimeTests(unittest.TestCase):
    def test_cache_defaults_are_writable_and_explicit_choices_survive(self):
        with tempfile.TemporaryDirectory() as temp:
            env = {'NUMBA_CACHE_DIR': '/explicit/numba'}
            result = runtime_cache.configure(temp, env)
            self.assertEqual(result['NUMBA_CACHE_DIR'], '/explicit/numba')
            self.assertNotIn('HOME', env)
            for key, value in result.items():
                if key != 'NUMBA_CACHE_DIR':
                    probe = Path(value) / 'write-probe'
                    probe.write_text('ok')
                    self.assertEqual(probe.read_text(), 'ok')

    def run_chain(self, fail=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = cli.parser().parse_args(['asr1', 'rover', '--dataset', 'test'])
            calls = []
            def stage(name, *unused, **kw):
                calls.append((name, kw['tolerate_failures']))
                if fail:
                    raise RuntimeError('model initialization failed')
                return dict(status='completed_with_errors' if name == 'asr1' else 'passed', failed=int(name == 'asr1'))
            with patch.object(cli, 'run_stage', side_effect=stage), patch.object(cli.signal, 'signal'), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if fail:
                    with self.assertRaises(SystemExit) as raised:
                        cli.execute_run(args, {'output_root': temp}, {}, root, ['asr1', 'rover'], False, False, False, 1, [])
                    self.assertEqual(raised.exception.code, 1)
                else:
                    cli.execute_run(args, {'output_root': temp}, {}, root, ['asr1', 'rover'], False, False, False, 1, [])
            report = json.loads(next((root / 'runs').glob('*/summary.json')).read_text())
            return calls, report

    def test_item_failure_can_reach_rover(self):
        calls, report = self.run_chain()
        self.assertEqual(calls, [('asr1', False), ('rover', False)])
        self.assertEqual(report['status'], 'completed_with_errors')
        self.assertEqual(report['failed_tasks'], 1)

    def test_model_failure_still_stops_the_chain(self):
        calls, report = self.run_chain(fail=True)
        self.assertEqual(calls, [('asr1', False)])
        self.assertEqual(report['status'], 'failed')

    def test_optional_ffmpeg_probe_handles_inaccessible_path(self):
        # Import only the probe: importing FunASR itself would initialize its
        # optional native/audio dependencies and hide this startup regression.
        source = Path(__file__).resolve().parents[2] / 'models/funasr/source/funasr/utils/load_utils.py'
        function = next(n for n in ast.parse(source.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'is_ffmpeg_installed')
        ns = {'subprocess': subprocess}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), ns)
        with patch.object(subprocess, 'check_output', side_effect=PermissionError('PATH not accessible')):
            self.assertFalse(ns['is_ffmpeg_installed']())
        with patch.object(subprocess, 'check_output', return_value=b'ffmpeg version 7.1'):
            self.assertTrue(ns['is_ffmpeg_installed']())


if __name__ == '__main__':
    unittest.main()
