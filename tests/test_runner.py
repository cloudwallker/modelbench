import sys
import threading
import time

import pytest

from modelbench.models import BackendError, Generation, RunConfig, Sample


def runner_module():
    from modelbench import runner
    return runner


def test_fixture_runner_returns_each_id_once():
    results = list(runner_module().execute(RunConfig(concurrency=2), [Sample(str(i), f'Echo: {i}', 'unused') for i in range(5)]))
    assert {key: value.text for key, value in results} == {str(i): str(i) for i in range(5)}


def test_local_limits_work_in_flight_and_closes_backend(monkeypatch):
    runner = runner_module()
    state = {'active': 0, 'peak': 0, 'consumed': 0, 'closed': False}
    lock = threading.Lock()
    def samples():
        for i in range(12):
            state['consumed'] += 1
            yield Sample(str(i), 'Echo: ok', 'ok')
    class Backend:
        def generate(self, sample):
            with lock:
                state['active'] += 1
                state['peak'] = max(state['peak'], state['active'])
            time.sleep(.02)
            with lock:
                state['active'] -= 1
            if sample.id == '0':
                raise ValueError('PRIVATE')
            return Generation('ok', .02)
        def close(self):
            state['closed'] = True
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    stream = runner.execute(RunConfig(concurrency=3), samples())
    first = next(stream)
    assert state['consumed'] <= 3
    results = [first, *stream]
    assert 1 < state['peak'] <= 3
    assert state['closed'] is True
    assert len(results) == 12
    assert dict(results)['0'].code == 'backend_error'


def test_backend_initialization_failure_has_result_for_every_sample(monkeypatch):
    runner = runner_module()
    def fail(_):
        raise BackendError('dependency_missing')
    monkeypatch.setattr(runner, 'build_backend', fail)
    results = list(runner.execute(RunConfig(), [Sample('a', 'x', 'x'), Sample('b', 'y', 'y')]))
    assert [(key, result.code) for key, result in results] == [('a', 'dependency_missing'), ('b', 'dependency_missing')]


def test_unknown_backend_error_cannot_escape_as_sensitive_code(monkeypatch):
    runner = runner_module()
    class Backend:
        def generate(self, _sample):
            raise BackendError('PRIVATE response body')
        def close(self):
            pass
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    results = list(runner.execute(RunConfig(), [Sample('1', 'x', 'x')]))
    assert str(results[0][1]) == 'backend_error'


def test_closing_generator_releases_local_backend(monkeypatch):
    runner = runner_module()
    closed = []
    class Backend:
        def generate(self, _sample):
            return Generation('ok', .001)
        def close(self):
            closed.append(True)
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    stream = runner.execute(RunConfig(concurrency=2), [Sample(str(i), 'x', 'x') for i in range(5)])
    next(stream)
    stream.close()
    assert closed == [True]


def test_transformers_executor_override_cannot_start_ray():
    results = list(runner_module().execute(RunConfig(backend='transformers', model='local'), [Sample('1', 'x', 'x')], executor='ray'))
    assert results[0][1].code == 'unsupported_executor'


def test_ray_missing_dependency_never_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ray', None)
    results = list(runner_module().execute(RunConfig(executor='ray'), [Sample('1', 'Echo: ok', 'ok')], executor='ray'))
    assert results[0][1].code == 'dependency_missing'


def test_ray_schedules_local_cpu_tasks_without_secret_in_arguments(monkeypatch):
    from types import SimpleNamespace
    runner = runner_module()
    monkeypatch.setenv('MODELBENCH_API_KEY', 'private-placeholder')
    calls = {'peak': 0, 'live': 0, 'shutdown': False}
    class Ref:
        def __init__(self, value):
            self.value = value
    def init(**kwargs):
        assert kwargs['address'] == 'local'
        assert kwargs['num_cpus'] == 2
    def remote(**options):
        assert options['num_cpus'] == 1
        assert options['max_retries'] == 1
        assert options['retry_exceptions'] is False
        def wrap(function):
            def submit(*args):
                assert 'private-placeholder' not in repr(args)
                calls['live'] += 1
                calls['peak'] = max(calls['peak'], calls['live'])
                return Ref(function(*args))
            return SimpleNamespace(remote=submit)
        return wrap
    def wait(refs, num_returns):
        assert num_returns == 1
        calls['live'] -= 1
        return refs[:1], refs[1:]
    def shutdown():
        calls['shutdown'] = True
    ray = SimpleNamespace(is_initialized=lambda: False, init=init, remote=remote,
        wait=wait, get=lambda ref: ref.value, cancel=lambda *_a, **_kw: None, shutdown=shutdown)
    monkeypatch.setitem(sys.modules, 'ray', ray)
    results = list(runner.execute(RunConfig(executor='ray', concurrency=2),
        [Sample(str(i), f'Echo: {i}', 'unused') for i in range(6)], executor='ray'))
    assert {key: result.text for key, result in results} == {str(i): str(i) for i in range(6)}
    assert calls['peak'] <= 2 and calls['shutdown'] is True


def test_ray_initialization_failure_is_explicit(monkeypatch):
    from types import SimpleNamespace
    def init(**_kwargs):
        raise RuntimeError('PRIVATE')
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(is_initialized=lambda: False, init=init))
    results = list(runner_module().execute(RunConfig(executor='ray'), [Sample('1', 'x', 'x')], executor='ray'))
    assert results[0][1].code == 'ray_initialization_error'


def test_ray_worker_returns_business_error_without_raising_for_retry(monkeypatch):
    runner = runner_module()
    calls = []
    class Backend:
        def generate(self, _sample):
            calls.append('generate')
            raise BackendError('rate_limited')
        def close(self):
            calls.append('close')
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    result = runner._ray_worker(RunConfig(executor='ray').to_dict(), Sample('1', 'x', 'x').to_dict())
    assert result == {'error': 'rate_limited'}
    assert calls == ['generate', 'close']


def test_fault_probe_rejects_remote_cluster_without_starting_ray(monkeypatch):
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    namespace = runpy.run_path(str(Path(__file__).parents[1] / 'scripts' / 'ray_fault_probe.py'))
    def forbidden(**_kwargs):
        pytest.fail('must not initialize Ray when external cluster is requested')
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(is_initialized=lambda: False, init=forbidden))
    monkeypatch.setenv('RAY_ADDRESS', 'ray://private-placeholder:10001')
    result = namespace['run_probe']()
    assert result == {'worker_crashes': 0, 'recovered': False, 'error_code': 'external_cluster_refused'}


def test_fault_probe_crashes_only_first_process_and_records_retry(tmp_path):
    """Exercise the real os._exit in isolated child processes, without Ray installed."""
    import subprocess
    from pathlib import Path
    probe = Path(__file__).parents[1] / 'scripts' / 'ray_fault_probe.py'
    marker = tmp_path / 'attempt'
    code = "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); print(json.dumps(m['_crash_once'](sys.argv[2])))"
    first = subprocess.run([sys.executable, '-c', code, str(probe), str(marker)], capture_output=True, text=True)
    assert first.returncode == 17
    assert marker.read_text() == '1'
    second = subprocess.run([sys.executable, '-c', code, str(probe), str(marker)], capture_output=True, text=True)
    assert second.returncode == 0
    import json
    assert json.loads(second.stdout) == {'worker_crashes': 1, 'recovered': True}
    assert marker.read_text() == '2'
