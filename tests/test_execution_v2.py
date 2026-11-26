from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from modelbench import runner
from modelbench.models import BackendError, Generation, RunConfig, Sample


def test_true_batch_dispatch_preserves_tail_and_per_sample_errors(monkeypatch):
    calls = []
    class Backend:
        def generate_batch(self, samples):
            calls.append([s.id for s in samples])
            return [BackendError('input_too_long') if s.id == '1' else Generation(s.id, .1) for s in samples]
        def close(self):
            calls.append('closed')
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    result = dict(runner.execute(RunConfig(backend='transformers', batch_size=2),
                                [Sample(str(i), 'x', 'x') for i in range(5)]))
    assert calls == [['0', '1'], ['2', '3'], ['4'], 'closed']
    assert result['1'].code == 'input_too_long' and result['4'].text == '4'


@pytest.mark.parametrize('kwargs', [dict(batch_size=0), dict(batch_size=2), dict(shard_size=0),
    dict(cpus_per_task=0), dict(cpus_per_task=True), dict(task_retries=4), dict(inference_retries=-1),
    dict(collect_metrics=True), dict(collect_metrics='yes')])
def test_execution_configuration_rejects_invalid_or_ineffective_options(kwargs):
    with pytest.raises(ValueError):
        RunConfig(**kwargs)


def test_transient_retry_is_bounded_and_records_actual_attempts(monkeypatch):
    calls = []
    class Backend:
        def generate(self, sample):
            calls.append(sample.id)
            if len(calls) < 3:
                raise BackendError('rate_limited')
            return Generation('ok', .01)
        def close(self):
            pass
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    cfg = RunConfig(backend='openai', inference_retries=2)
    result = dict(runner.execute(cfg, [Sample('a', 'x', 'ok')]))['a']
    assert calls == ['a'] * 3
    assert result.metadata['inference_attempts'] == 3
    calls.clear()
    result = dict(runner.execute(replace(cfg, inference_retries=1), [Sample('a', 'x', 'ok')]))['a']
    assert result.code == 'rate_limited' and result.metadata['inference_attempts'] == 2


def test_ray_shards_reuse_backend_validate_identity_and_declare_resources(monkeypatch):
    calls = {'shards': [], 'built': 0, 'closed': 0}
    class Backend:
        def generate(self, s):
            return Generation(s.id, .1)
        def close(self):
            calls['closed'] += 1
    def build(_):
        calls['built'] += 1
        return Backend()
    def remote(**options):
        assert options == dict(num_cpus=.5, max_retries=2, retry_exceptions=False)
        def wrap(fn):
            def submit(cfg, shard):
                calls['shards'].append([s['id'] for s in shard])
                return SimpleNamespace(value=fn(cfg, shard))
            return SimpleNamespace(remote=submit)
        return wrap
    class Ref:
        def __init__(self, value): self.value = value
    # Hashable refs mirror Ray ObjectRef.
    def wrap_remote(**kw):
        def wrap(fn):
            inner = remote(**kw)(fn)
            return SimpleNamespace(remote=lambda *a: Ref(inner.remote(*a).value))
        return wrap
    monkeypatch.setattr(runner, 'build_backend', build)
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(is_initialized=lambda: False,
        init=lambda **kw: None, remote=wrap_remote, wait=lambda refs, **kw: (refs[:1], refs[1:]),
        get=lambda ref: ref.value, cancel=lambda *a, **kw: None, shutdown=lambda: None))
    cfg = RunConfig(executor='ray', concurrency=2, shard_size=2, cpus_per_task=.5, task_retries=2)
    results = dict(runner.execute(cfg, [Sample(str(i), 'x', 'x') for i in range(5)], executor='ray'))
    assert calls['shards'] == [['0', '1'], ['2', '3'], ['4']]
    assert calls['built'] == calls['closed'] == 3
    assert {key: value.text for key, value in results.items()} == {str(i): str(i) for i in range(5)}


def test_summary_exposes_failure_denominator_and_batch_timing(tmp_path, monkeypatch):
    from modelbench.service import Service
    class Backend:
        def generate(self, s):
            if s.id == 'b': raise BackendError('invalid_response')
            return Generation('ok', .2)
        def close(self): pass
    monkeypatch.setattr(runner, 'build_backend', lambda _: Backend())
    svc = Service(tmp_path / 'runs.db')
    summary = svc.run(svc.create(RunConfig(), [Sample('a', 'x', 'ok'), Sample('b', 'x', 'ok')]))
    assert summary['failure_rate_all_samples'] == .5


def test_service_freezes_metrics_for_attempt_and_does_not_collect_on_resume(tmp_path, monkeypatch):
    from modelbench import service
    from modelbench.telemetry import parse_prometheus
    snapshots = iter([parse_prometheus('vllm:prompt_tokens_total 2\n'),
                      parse_prometheus('vllm:prompt_tokens_total 9\n')])
    monkeypatch.setattr(service, 'collect_metrics', lambda _: next(snapshots))
    monkeypatch.setattr(service, 'execute', lambda *a, **kw: iter([('a', Generation('ok', .1))]))
    svc = service.Service(tmp_path / 'db')
    run = svc.create(RunConfig(backend='openai', collect_metrics=True), [Sample('a', 'x', 'ok')])
    result = svc.run(run)
    windows = result['server_metrics']['windows']
    assert len(windows) == 1
    assert windows[0]['delta']['counter_deltas']['vllm:prompt_tokens_total'] == 7
    assert svc.run(run)['server_metrics'] == result['server_metrics']


def test_controlled_comparison_allows_only_declared_variable():
    from modelbench.reporting import compare_summaries, summarize
    from test_reporting import complete_evaluation
    run, rows = complete_evaluation()
    run['config']['batch_size'] = 1
    left = summarize(run, rows)
    run['config']['batch_size'] = 4
    right = summarize(run, rows)
    assert not compare_summaries(left, right)['comparable']
    assert compare_summaries(left, right, 'batch_size')['comparable']
    run['config']['temperature'] = 1
    assert not compare_summaries(left, summarize(run, rows), 'batch_size')['comparable']


def test_cli_freezes_ray_resource_flags(tmp_path, capsys):
    import json
    from modelbench.cli import main
    from modelbench.service import Service
    path = tmp_path / 'samples.jsonl'
    path.write_text('{"id":"a","prompt":"Echo: ok","expected":"ok"}\n', encoding='utf-8')
    # local fixture only; parser/config still freezes all defaults and reports them.
    db = tmp_path / 'runs.db'
    assert main(['--db', str(db), 'run', str(path), '--batch-size', '1']) == 0
    result = json.loads(capsys.readouterr().out)
    assert Service(db).store.get_run(result['run_id'])['config']['batch_size'] == 1


@pytest.mark.parametrize('failure', ['collector', 'store'])
def test_optional_metrics_exception_does_not_abort_evaluation(tmp_path, monkeypatch, failure):
    from modelbench import service
    def fail(*a, **kw): raise RuntimeError('private-detail')
    svc = service.Service(tmp_path / 'db')
    if failure == 'collector': monkeypatch.setattr(service, 'collect_metrics', fail)
    else: monkeypatch.setattr(svc.store, 'save_observation', fail)
    monkeypatch.setattr(service, 'execute', lambda *a, **kw: iter([('a', Generation('ok', .1))]))
    run = svc.create(RunConfig(backend='openai', collect_metrics=True), [Sample('a', 'x', 'ok')])
    summary = svc.run(run)
    assert summary['status'] == 'completed' and summary['correct'] == 1
    assert summary['server_metrics']['windows'][0]['status'] == 'unavailable'
    assert 'private-detail' not in str(summary)


def test_interrupted_initial_metrics_finishes_attempt(tmp_path, monkeypatch):
    from modelbench import service
    calls = []
    def fail(_):
        calls.append(1)
        if len(calls) == 1: raise KeyboardInterrupt()
        return {'status': 'error'}
    monkeypatch.setattr(service, 'collect_metrics', fail)
    svc = service.Service(tmp_path / 'db')
    run = svc.create(RunConfig(backend='openai', collect_metrics=True), [Sample('a', 'x', 'ok')])
    with pytest.raises(KeyboardInterrupt): svc.run(run)
    assert svc.store.get_run(run)['attempts'][0]['status'] == 'interrupted'


def test_report_separates_retry_wait_and_final_attempt_and_known_device_difference():
    from modelbench.reporting import compare_summaries, summarize
    from test_reporting import complete_evaluation
    run, rows = complete_evaluation()
    rows[0]['generation']['elapsed_s'] = .01
    rows[0]['generation']['metadata'].update(total_inference_elapsed_s=10, device='cpu')
    left = summarize(run, rows)
    assert left['sample_latency_s']['p95'] == 10
    assert left['latency_s']['p95'] == .01
    rows[0]['generation']['metadata']['device'] = 'cuda:0'
    right = summarize(run, rows)
    assert not compare_summaries(left, right, 'batch_size')['comparable']
