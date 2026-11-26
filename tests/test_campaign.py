"""Offline campaign persistence and recovery; no real inference or GPU usage."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from modelbench.models import Generation
from modelbench.service import Service


@pytest.fixture
def campaign(monkeypatch):
    path = Path(__file__).parents[1] / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("modelbench_campaign_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess([], 0, "synthetic GPU", ""))
    return module


@pytest.fixture
def experiment(tmp_path, monkeypatch, campaign):
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('\n'.join(json.dumps({"id":str(i),"prompt":"p","expected":"ok"})
                                 for i in range(2)), encoding="utf-8")
    output = tmp_path / "experiment"
    calls = []
    def execute(config, samples, **kwargs):
        calls.append([sample.id for sample in samples])
        for sample in samples:
            yield sample.id, Generation("ok", .01, output_tokens=1, model=config.model,
                                        metadata={"fixture":False,"resolved_revision":"a"*40})
    monkeypatch.setattr("modelbench.service.execute", execute)
    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *map(str, args)])
        return campaign.main()
    fresh = [dataset,"--backend","openai","--model","synthetic","--revision","a"*40,
             "--repeat","1","--out",output]
    return dataset, output, calls, invoke, fresh


def test_duplicate_concurrency_is_rejected_before_output_creation(experiment):
    _, output, calls, invoke, fresh = experiment
    with pytest.raises(SystemExit):
        invoke(*fresh, "--concurrency", "1", "1")
    assert not output.exists()
    assert calls == []


def test_pending_run_is_recorded_before_execution_and_resume_reuses_it(experiment, monkeypatch):
    _, output, calls, invoke, fresh = experiment
    def interrupt(config, samples, **kwargs):
        manifest = json.loads((output / "campaign.json").read_text(encoding="utf-8"))
        entries = manifest["warmups"] if len(samples) == 1 else manifest["runs"]
        entry = entries[-1]
        assert entry["status"] == "pending"
        assert entry["config_index"] == 0
        assert entry["run_id"]
        if len(samples) == 2:
            assert entry["repetition"] == 1
            yield samples[0].id, Generation("ok", .01, output_tokens=1, model=config.model,
                                            metadata={"fixture":False})
            raise KeyboardInterrupt()
        yield samples[0].id, Generation("ok", .01, output_tokens=1, model=config.model,
                                        metadata={"fixture":False})
    with monkeypatch.context() as patcher:
        patcher.setattr("modelbench.service.execute", interrupt)
        with pytest.raises(KeyboardInterrupt):
            invoke(*fresh)
    before = json.loads((output / "campaign.json").read_text(encoding="utf-8"))
    run_id = before["runs"][0]["run_id"]
    assert invoke("--resume", "--out", output) == 0
    after = json.loads((output / "campaign.json").read_text(encoding="utf-8"))
    assert after["runs"][0]["run_id"] == run_id
    assert after["runs"][0]["status"] == "completed"
    assert calls == [["1"]]
    assert len(Service(output / "runs.sqlite3").store.list_runs()) == 2
    report = json.loads((output / after["runs"][0]["report"]).read_text(encoding="utf-8"))
    assert report["summary"]["overall_throughput_tokens_per_s"] is None


def test_completed_campaign_resume_does_not_repeat_inference(experiment):
    dataset, output, calls, invoke, fresh = experiment
    assert invoke(*fresh) == 0
    previous_calls = list(calls)
    dataset.unlink()  # Recovery uses the frozen dataset, not a live source file.
    assert invoke("--resume", "--out", output) == 0
    assert calls == previous_calls


@pytest.mark.parametrize("changed", ["dataset", "config", "source"])
def test_resume_rejects_changed_frozen_inputs(experiment, changed):
    _, output, calls, invoke, fresh = experiment
    invoke(*fresh)
    previous_calls = list(calls)
    if changed == "dataset":
        path = output / "dataset.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"p"', '"changed"'), encoding="utf-8")
    else:
        path = output / "campaign.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if changed == "config":
            manifest["configs"][0]["max_new_tokens"] += 1
        else:
            manifest["source_sha256"] = {"changed.py":"0"*64}
        path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        invoke("--resume", "--out", output)
    assert calls == previous_calls


def test_resume_rejects_configuration_overrides(experiment):
    _, output, _, invoke, fresh = experiment
    invoke(*fresh)
    with pytest.raises(SystemExit):
        invoke("--resume", "--out", output, "--concurrency", "2")


def test_manifest_replace_failure_preserves_previous_complete_file(campaign, tmp_path, monkeypatch):
    assert callable(getattr(campaign, "write_manifest", None))
    target = tmp_path / "campaign.json"
    target.write_text('{"previous":true}', encoding="utf-8")
    def fail(*args):
        raise OSError("synthetic replacement failure")
    monkeypatch.setattr(campaign.os, "replace", fail)
    with pytest.raises(OSError):
        campaign.write_manifest(target, {"next":True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"previous":True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["campaign.json"]


def test_resume_rejects_wrong_saved_run_configuration(experiment):
    _, output, calls, invoke, fresh = experiment
    invoke(*fresh)
    path = output / "campaign.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # Warmup has a different dataset fingerprint, so substituting its ID must fail.
    manifest["runs"][0]["run_id"] = manifest["warmups"][0]["run_id"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    previous_calls = list(calls)
    with pytest.raises(ValueError):
        invoke("--resume", "--out", output)
    assert calls == previous_calls
