"""The serving guard blocks audited versions without loading GPU libraries."""
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT_ROOT = Path(__file__).parents[1] / 'scripts'
AUDITED = {'vllm': '0.11.0', 'torch': '2.8.0', 'transformers': '4.57.6',
           'ray': '2.48.0', 'setuptools': '79.0.1', 'diskcache': '5.6.3', 'xgrammar': '0.1.25'}


@pytest.fixture
def guard():
    spec = importlib.util.spec_from_file_location('serving_safety', SCRIPT_ROOT / 'check_serving_safety.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('package,version', list(AUDITED.items()))
def test_any_audited_version_blocks_serving(guard, package, version):
    versions = {'vllm': '999.0', package: version}
    output = io.StringIO()
    assert guard.check_serving_safety(versions, {}, stderr=output) == 2
    assert package in output.getvalue()
    assert 'docs/ModelBench_安全检查.md' in output.getvalue()


def test_torch_local_build_suffix_cannot_bypass_the_guard(guard):
    assert guard.check_serving_safety({'vllm': '999.0', 'torch': '2.8.0+cu128'}, {}, stderr=io.StringIO()) == 2


@pytest.mark.parametrize('override', [None, '', '0', 'true', 'yes', ' 1'])
def test_only_exact_opt_in_value_allows_audited_versions(guard, override):
    environment = {} if override is None else {'MODELBENCH_ALLOW_LEGACY_GPU': override}
    assert guard.check_serving_safety(AUDITED, environment, stderr=io.StringIO()) == 2


def test_explicit_legacy_opt_in_keeps_a_clear_risk_warning(guard):
    output = io.StringIO()
    assert guard.check_serving_safety(AUDITED, {'MODELBENCH_ALLOW_LEGACY_GPU': '1'}, stderr=output) == 0
    assert '仍存在已知风险' in output.getvalue()
    assert '历史复现' in output.getvalue()
    assert 'docs/ModelBench_安全检查.md' in output.getvalue()


@pytest.mark.parametrize('environment', [{}, {'MODELBENCH_ALLOW_LEGACY_GPU': '1'}])
def test_missing_vllm_never_reaches_model_startup(guard, environment):
    output = io.StringIO()
    assert guard.check_serving_safety({'torch': '999.0'}, environment, stderr=output) == 2
    assert 'vllm' in output.getvalue()


def test_unmatched_versions_are_not_presented_as_safe(guard):
    output = io.StringIO()
    assert guard.check_serving_safety({'vllm': '999.0'}, {}, stderr=output) == 0
    assert '不是安全证明' in output.getvalue()


def test_installed_metadata_reads_only_the_seven_scoped_packages(guard, monkeypatch):
    seen = []
    def version(name):
        seen.append(name)
        return '999.0'
    monkeypatch.setattr(guard.metadata, 'version', version)
    assert guard.check_serving_safety(env={}, stderr=io.StringIO()) == 0
    assert len(seen) == 7 and set(seen) == set(AUDITED)


def test_metadata_failure_cannot_be_overridden(guard, monkeypatch):
    def version(_name):
        raise OSError('synthetic-private-detail')
    monkeypatch.setattr(guard.metadata, 'version', version)
    output = io.StringIO()
    assert guard.check_serving_safety(env={'MODELBENCH_ALLOW_LEGACY_GPU': '1'}, stderr=output) == 2
    assert 'synthetic-private-detail' not in output.getvalue()


@pytest.mark.skipif(os.name == 'nt' or shutil.which('sh') is None, reason='POSIX shell integration runs on Linux')
@pytest.mark.parametrize('script_name', ['serve_vllm.sh', 'serve_vllm_agent.sh'])
@pytest.mark.parametrize('guard_status', [0, 2])
def test_shell_guard_precedes_engine_and_allowed_launch_disables_cors(tmp_path, script_name, guard_status):
    """Execute each real shell wrapper using a harmless Python-command recorder."""
    executable = tmp_path / 'python'
    executable.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['SERVING_TEST_LOG'], 'a') as handle:
    handle.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1].endswith('check_serving_safety.py'):
    raise SystemExit(int(os.environ['SERVING_TEST_GUARD_STATUS']))
''', encoding='utf-8')
    executable.chmod(0o700)
    log = tmp_path / 'calls.jsonl'
    environment = {**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH'],
                   'SERVING_TEST_LOG': str(log), 'SERVING_TEST_GUARD_STATUS': str(guard_status)}
    completed = subprocess.run(['sh', str(SCRIPT_ROOT / script_name), 'model folder', 'synthetic'],
                               env=environment, capture_output=True, timeout=10)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][0].endswith('check_serving_safety.py')
    assert completed.returncode == guard_status
    if guard_status:
        assert len(calls) == 1
    else:
        assert len(calls) == 2
        engine = calls[1]
        assert engine[:2] == ['-m', 'vllm.entrypoints.openai.api_server']
        assert engine[engine.index('--allowed-origins') + 1] == '[]'
        assert engine[engine.index('--host') + 1] == '127.0.0.1'
        assert engine[engine.index('--model') + 1] == 'model folder'
