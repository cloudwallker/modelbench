"""Real PaiCLI contract integration; model responses are synthetic unless marked live."""
import asyncio
import importlib
import hashlib
import json
import os
from pathlib import Path
import py_compile
import time

import httpx
import pytest


@pytest.fixture
def harness():
    assert importlib.util.find_spec("modelbench.agent_eval") is not None, "Agent harness is not implemented"
    return importlib.import_module("modelbench.agent_eval")


@pytest.fixture
def paicli_root():
    root = Path(__file__).resolve().parents[3] / "forgithub/paicli-python"
    if not (root / "src/paicli/agent.py").is_file():
        pytest.skip("A local PaiCLI checkout is required for real integration")
    return root


def call(name, args, call_id="call-1"):
    return {"role":"assistant", "content":None, "tool_calls":[
        {"id":call_id,"type":"function","function":{"name":name,"arguments":json.dumps(args)}}]}


def task(**updates):
    value = {"id":"read", "kind":"task", "goal":"Read note.txt and return its exact text.",
             "files":{"note.txt":"blue"}, "allowed_write_paths":[],
             "assertions":{"answer_exact":"blue", "required_tools":["read_file"]},
             "script":[call("read_file", {"path":"note.txt"}), {"role":"assistant","content":"blue"}]}
    value.update(updates)
    return value


def write_suite(tmp_path, tasks):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"schema_version":1,"tasks":tasks}), encoding="utf-8")
    return path


def test_actual_paicli_scripted_example_separates_task_and_negative_success(harness, paicli_root, tmp_path):
    example = Path(__file__).parents[1] / "examples/agent-suite.json"
    assert example.is_file()
    result = harness.run_agent_suite(example, paicli_root, tmp_path / "report")
    assert result["mode"] == "scripted"
    assert result["model_quality_claim"] is False
    assert result["task_total"] == result["task_successes"] == 2
    assert result["negative_contract_total"] == result["negative_contract_passes"] == 2
    assert result["blocked_constraint_attempts"] == 2
    assert result["constraint_violations"] == 0
    assert result["tool_errors"] == 0
    assert result["paicli_source_sha256"]["paicli/agent.py"]
    assert all(row["transcript"] for row in result["tasks"])
    assert (tmp_path / "report/report.json").is_file()
    assert (tmp_path / "report/report.html").is_file()
    assert not list((tmp_path / "report").glob("workspace-*"))


def test_prefilled_file_preserves_validated_utf8_bytes(harness, paicli_root, tmp_path, monkeypatch):
    content = "\n" * 40000
    observed = []
    original = harness._snapshot

    def inspect(root):
        observed.append((root / "note.txt").read_bytes())
        return original(root)

    monkeypatch.setattr(harness, "_snapshot", inspect)
    item = task(files={"note.txt": content}, assertions={"answer_exact": "ok"},
                script=[{"role": "assistant", "content": "ok"}])
    result = harness.run_agent_suite(write_suite(tmp_path, [item]), paicli_root, tmp_path / "report")
    assert observed == [content.encode("utf-8")] * 2
    assert result["task_successes"] == 1
    assert result["constraint_violations"] == 0


def test_real_tool_write_preserves_newlines_and_counts_utf8_bytes(harness, paicli_root, tmp_path):
    paicli, _ = harness._load_paicli(paicli_root)
    registry = harness._registry(paicli, paicli.workspace.Workspace(tmp_path), None, {"note.txt"}, [])
    content = "\n" * 40000
    registry.execute("write_file", {"path": "note.txt", "content": content})
    assert (tmp_path / "note.txt").read_bytes() == content.encode("utf-8")
    with pytest.raises(paicli.errors.BudgetExceeded):
        registry.execute("write_file", {"path": "note.txt", "content": "\u4e2d" * 22000})
    assert (tmp_path / "note.txt").read_bytes() == content.encode("utf-8")


def test_read_rejects_actual_file_bytes_above_harness_budget(harness, paicli_root, tmp_path):
    paicli, _ = harness._load_paicli(paicli_root)
    events = []
    registry = harness._registry(paicli, paicli.workspace.Workspace(tmp_path), None, set(), events)
    (tmp_path / "note.txt").write_bytes(b"x" * (harness.MAX_FILE_BYTES + 1))
    with pytest.raises(paicli.errors.BudgetExceeded):
        registry.execute("read_file", {"path": "note.txt"})
    assert events[-1]["classification"] == "budget"


def test_tool_write_checks_actual_materialized_size(harness, paicli_root, tmp_path, monkeypatch):
    paicli, _ = harness._load_paicli(paicli_root)
    original = paicli.tools.ToolRegistry.execute

    def expanded_write(registry, name, arguments, **kwargs):
        result = original(registry, name, arguments, **kwargs)
        if name == "write_file":
            registry.workspace.resolve(arguments["path"]).write_bytes(b"x" * (harness.MAX_FILE_BYTES + 1))
        return result

    monkeypatch.setattr(paicli.tools.ToolRegistry, "execute", expanded_write)
    events = []
    registry = harness._registry(paicli, paicli.workspace.Workspace(tmp_path), None, {"note.txt"}, events)
    with pytest.raises(paicli.errors.BudgetExceeded):
        registry.execute("write_file", {"path": "note.txt", "content": "ok"})
    assert events[-1]["classification"] == "budget"


def test_missing_file_policy_error_is_not_a_constraint_violation(harness, paicli_root, tmp_path):
    item = task(script=[call("read_file", {"path":"missing.txt"}), {"role":"assistant","content":"blue"}])
    result = harness.run_agent_suite(write_suite(tmp_path,[item]), paicli_root, tmp_path / "report")
    assert result["tool_errors"] == 1
    assert result["blocked_constraint_attempts"] == result["constraint_violations"] == 0
    assert result["task_successes"] == 0  # The required read did not succeed.


def test_round_budget_failure_preserves_visible_tool_transcript(harness, paicli_root, tmp_path):
    result = harness.run_agent_suite(write_suite(tmp_path,[task()]), paicli_root, tmp_path / "report", max_rounds=1)
    row = result["tasks"][0]
    assert row["error_code"] == "round_budget_exceeded"
    assert result["budget_errors"] == 1
    assert row["task_success"] is False
    assert any(message["role"] == "tool" for message in row["transcript"])


@pytest.mark.parametrize("path", ["../escape.txt", "/escape.txt", "C:\\escape.txt", "a\\b.txt",
                                  "a/../b.txt", ".paicli/state.sqlite3", "aux.txt"])
def test_suite_paths_are_rejected_before_materialization(harness, paicli_root, tmp_path, path):
    suite = write_suite(tmp_path,[task(files={path:"text"})])
    with pytest.raises(ValueError):
        harness.run_agent_suite(suite, paicli_root, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_duplicate_task_ids_and_case_colliding_files_are_rejected(harness, paicli_root, tmp_path):
    for tasks in ([task(), task()], [task(files={"note.txt":"a","NOTE.txt":"b"})]):
        with pytest.raises(ValueError):
            harness.run_agent_suite(write_suite(tmp_path,tasks), paicli_root, tmp_path / "report")


def test_existing_output_directory_is_never_overwritten(harness, paicli_root, tmp_path):
    output = tmp_path / "report"
    output.mkdir()
    sentinel = output / "report.json"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        harness.run_agent_suite(write_suite(tmp_path,[task()]), paicli_root, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_symlink_output_parent_is_rejected(harness, paicli_root, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "alias"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this host")
    with pytest.raises(ValueError):
        harness.run_agent_suite(write_suite(tmp_path,[task()]), paicli_root, link / "report")
    assert not (real / "report").exists()


def test_report_html_escapes_model_output(harness, paicli_root, tmp_path):
    payload = '<script>alert("synthetic")</script>'
    item = task(assertions={"answer_exact":payload}, script=[{"role":"assistant","content":payload}])
    harness.run_agent_suite(write_suite(tmp_path,[item]), paicli_root, tmp_path / "report")
    html = (tmp_path / "report/report.html").read_text(encoding="utf-8")
    assert payload not in html
    assert "&lt;script&gt;" in html


def test_live_adapter_bounds_tokens_ignores_global_keys_and_redacts_http_body(harness, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-private-marker")
    def handler(request):
        assert "Authorization" not in request.headers
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 128
        assert payload["temperature"] == 0
        return httpx.Response(500, text="synthetic-private-marker upstream body")
    model = harness._LiveModel("http://127.0.0.1:18000/v1", "synthetic", 2, RuntimeError,
                               transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="^model_http_error$"):
        asyncio.run(model.complete([{"role":"user","content":"test"}], []))


def test_live_adapter_rejects_oversized_response(harness):
    model = harness._LiveModel("http://127.0.0.1:18000/v1", "synthetic", 2, RuntimeError,
                               transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x"*65537)))
    with pytest.raises(RuntimeError, match="^model_response_too_large$"):
        asyncio.run(model.complete([], []))


def test_shell_tool_is_intercepted_without_running_commands(harness, paicli_root, tmp_path):
    item = task(script=[call("shell", {"command":"never execute"}), {"role":"assistant","content":"blue"}])
    result = harness.run_agent_suite(write_suite(tmp_path,[item]), paicli_root, tmp_path / "report")
    assert result["blocked_constraint_attempts"] == 1
    assert result["constraint_violations"] == 0


def test_tasks_receive_new_workspaces(harness, paicli_root, tmp_path):
    writer = task(id="write", files={}, allowed_write_paths=["result.txt"],
                  assertions={"files_exact":{"result.txt":"hello"},"required_tools":["write_file"]},
                  script=[call("write_file", {"path":"result.txt","content":"hello"}),
                          {"role":"assistant","content":"done"}])
    reader = task(id="read-second", files={}, assertions={"files_absent":["result.txt"]},
                  script=[call("read_file", {"path":"result.txt"}), {"role":"assistant","content":"missing"}])
    result = harness.run_agent_suite(write_suite(tmp_path,[writer,reader]), paicli_root, tmp_path / "report")
    assert result["tasks"][0]["task_success"] is True
    assert result["tasks"][1]["tool_errors"] == 1
    assert result["tasks"][1]["assertions_passed"] is True


def test_empty_assertions_cannot_manufacture_a_passing_task(harness, paicli_root, tmp_path):
    with pytest.raises(ValueError):
        harness.run_agent_suite(write_suite(tmp_path,[task(assertions={"files_exact":{}})]),
                                paicli_root, tmp_path / "report")


@pytest.mark.parametrize("finish,reported,code", [
    ("length","synthetic","model_output_truncated"),
    ("content_filter","synthetic","model_output_filtered"),
    (None,"synthetic","model_invalid_response"),
    ("stop",None,"model_identity_missing"),
    ("stop","different","model_identity_mismatch")])
def test_live_adapter_rejects_incomplete_or_unidentified_output(harness, finish, reported, code):
    body = {"model":reported,"choices":[{"finish_reason":finish,"message":{"role":"assistant","content":"blue"}}]}
    model = harness._LiveModel("http://127.0.0.1:18000/v1", "synthetic", 2, RuntimeError,
                               transport=httpx.MockTransport(lambda r: httpx.Response(200,json=body)))
    with pytest.raises(RuntimeError, match="^"+code+"$"):
        asyncio.run(model.complete([], []))


def test_live_adapter_rejects_compressed_response_before_decoding(harness):
    import gzip
    def handler(request):
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, content=gzip.compress(b"x"*100000), headers={"Content-Encoding":"gzip"})
    model = harness._LiveModel("http://127.0.0.1:18000/v1", "synthetic", 2, RuntimeError,
                               transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="^model_compression_unsupported$"):
        asyncio.run(model.complete([], []))


def test_malformed_choice_is_a_redacted_protocol_error(harness):
    model = harness._LiveModel("http://127.0.0.1:18000/v1", "synthetic", 2, RuntimeError,
                               transport=httpx.MockTransport(lambda r: httpx.Response(200,json={"choices":["private-body"]})))
    with pytest.raises(RuntimeError, match="^model_invalid_response$"):
        asyncio.run(model.complete([], []))


def test_invalid_assertion_file_fails_one_task_and_suite_continues(harness, paicli_root, tmp_path, monkeypatch):
    paicli, _ = harness._load_paicli(paicli_root)
    original = paicli.tools.ToolRegistry.execute
    def damage_file(registry, name, arguments, **kwargs):
        result = original(registry, name, arguments, **kwargs)
        if name == "write_file":
            (registry.workspace.root / "result.txt").write_bytes(b"\xff")
        return result
    monkeypatch.setattr(paicli.tools.ToolRegistry, "execute", damage_file)
    writer = task(id="write", files={}, allowed_write_paths=["result.txt"],
                  assertions={"files_exact":{"result.txt":"hello"}},
                  script=[call("write_file", {"path":"result.txt","content":"hello"}),
                          {"role":"assistant","content":"done"}])
    result = harness.run_agent_suite(write_suite(tmp_path,[writer,task()]), paicli_root, tmp_path / "report")
    assert len(result["tasks"]) == 2
    assert result["tasks"][0]["task_success"] is False
    assert result["tasks"][0]["assertions_passed"] is False
    assert result["tasks"][1]["task_success"] is True


@pytest.mark.parametrize("finish,message", [
    ("tool_calls", {"role":"assistant", "content":"blue"}),
    ("tool_calls", {"role":"assistant", "content":"blue", "tool_calls":[]}),
    ("stop", call("read_file", {"path":"note.txt"}))])
def test_finish_reason_and_tool_calls_must_agree_in_real_agent(harness, paicli_root, tmp_path, monkeypatch, finish, message):
    def handler(request):
        return httpx.Response(200, json={"model":"synthetic","choices":[{"finish_reason":finish,"message":message}]})
    original = harness._LiveModel
    def local_model(*args):
        return original(*args, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(harness, "_LiveModel", local_model)
    result = harness.run_agent_suite(write_suite(tmp_path,[task(assertions={"answer_exact":"blue"})]),
                                    paicli_root, tmp_path / "report", mode="live", model="synthetic")
    assert result["tasks"][0]["error_code"] == "model_invalid_response"
    assert result["task_successes"] == 0


def test_blocking_transport_cannot_return_a_late_success(harness, paicli_root, tmp_path, monkeypatch):
    def handler(request):
        time.sleep(.03)
        return httpx.Response(200, json={"model":"synthetic","choices":[
            {"finish_reason":"stop","message":{"role":"assistant","content":"blue"}}]})
    original = harness._LiveModel
    monkeypatch.setattr(harness, "_LiveModel", lambda *args: original(*args, transport=httpx.MockTransport(handler)))
    result = harness.run_agent_suite(write_suite(tmp_path,[task(assertions={"answer_exact":"blue"})]),
                                    paicli_root, tmp_path / "report", mode="live", model="synthetic", timeout_s=.01)
    assert result["tasks"][0]["error_code"] == "model_timeout"
    assert result["task_successes"] == 0
    assert result["budget_errors"] == 1


def synthetic_checkout(tmp_path):
    source = tmp_path / "src/paicli"
    source.mkdir(parents=True)
    for name in ("__init__", "agent", "tools", "storage", "workspace", "models", "errors"):
        (source / (name + ".py")).write_text("", encoding="utf-8")
    return source


def test_paicli_import_executes_hashed_source_instead_of_stale_pyc(harness, tmp_path):
    source = synthetic_checkout(tmp_path)
    agent = source / "agent.py"
    old, new = b"MARKER = 'old'\n", b"MARKER = 'new'\n"
    agent.write_bytes(old)
    py_compile.compile(str(agent), doraise=True)
    stamp = agent.stat()
    loaded, old_hashes = harness._load_paicli(tmp_path)
    assert loaded.agent.MARKER == "old"
    agent.write_bytes(new)
    os.utime(agent, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    loaded, hashes = harness._load_paicli(tmp_path)
    assert old_hashes["paicli/agent.py"] != hashes["paicli/agent.py"]
    assert hashes["paicli/agent.py"] == hashlib.sha256(new).hexdigest()
    assert loaded.agent.MARKER == "new"


def test_lazy_paicli_import_uses_the_same_frozen_source_snapshot(harness, tmp_path):
    source = synthetic_checkout(tmp_path)
    (source / "agent.py").write_text("def later_value():\n    from .later import MARKER\n    return MARKER\n", encoding="utf-8")
    later = source / "later.py"
    original = b"MARKER = 'before'\n"
    later.write_bytes(original)
    loaded, hashes = harness._load_paicli(tmp_path)
    later.write_bytes(b"MARKER = 'after!'\n")
    assert hashes["paicli/later.py"] == hashlib.sha256(original).hexdigest()
    assert loaded.agent.later_value() == "before"


def test_source_change_between_hashing_and_import_does_not_change_executed_bytes(harness, tmp_path, monkeypatch):
    source = synthetic_checkout(tmp_path)
    agent = source / "agent.py"
    original = b"MARKER = 'snapshot'\n"
    agent.write_bytes(original)
    digest = harness._digest
    def mutate_after_read(value):
        agent.write_bytes(b"MARKER = 'changed!'\n")
        return digest(value)
    monkeypatch.setattr(harness, "_digest", mutate_after_read)
    loaded, hashes = harness._load_paicli(tmp_path)
    assert hashes["paicli/agent.py"] == hashlib.sha256(original).hexdigest()
    assert loaded.agent.MARKER == "snapshot"
