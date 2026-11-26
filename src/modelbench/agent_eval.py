"""Restricted, observable evaluation of a real local PaiCLI checkout.

Application-level file policy only: no shell or generated-code execution, and no
claim of OS isolation against a hostile concurrent process on the same machine.
"""
import asyncio
from datetime import datetime, timezone
import hashlib
from html import escape
import importlib
import importlib.abc
import importlib.util
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import threading
import time
from types import MappingProxyType, SimpleNamespace
from urllib.parse import urlsplit

import httpx

from .datasets import canonical_json, strict_json_loads

MAX_SUITE_BYTES = 1024 * 1024
MAX_FILE_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
ALLOWED_TOOLS = frozenset({"read_file", "list_files", "write_file"})
_IMPORT_LOCK = threading.RLock()
_PROTECTED = {".git", ".paicli", ".ssh", ".aws", ".codex", ".agents", ".venv", "venv", "node_modules", "__pycache__"}
_PRIVATE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".sqlite", ".sqlite3", ".db"}
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", "clock$"} | {p+n for p in ("com", "lpt") for n in "123456789¹²³"}


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _link(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _host_path(value):
    path = Path(value)
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed for harness paths")
    absolute = Path(os.path.abspath(path))
    for candidate in [*reversed(absolute.parents), absolute]:
        if _link(candidate):
            raise ValueError("Symlinks and junctions are not allowed for harness paths")
    if absolute.is_file() and absolute.stat().st_nlink > 1:
        raise ValueError("Hard-linked harness files are not allowed")
    return absolute


def _relative(value):
    if not isinstance(value, str) or not value or len(value) > 240 or "\\" in value or ":" in value:
        raise ValueError("Expected a canonical relative workspace path")
    parts = value.split("/")
    for part in parts:
        lower = part.lower()
        if (part in {"", ".", ".."} or part.endswith((" ", "."))
                or any(ord(char) < 32 or char in '<>"|?*' for char in part)
                or lower in _PROTECTED or lower.startswith((".env", "id_rsa", "id_ed25519"))
                or Path(lower).suffix in _PRIVATE_SUFFIXES
                or lower.split(".", 1)[0].rstrip(" ") in _DEVICES):
            raise ValueError("Workspace path violates the file policy")
    return value


def _paths(values):
    if not isinstance(values, list) or len(values) > 32:
        raise ValueError("Expected at most 32 workspace paths")
    result = [_relative(value) for value in values]
    if len({value.casefold() for value in result}) != len(result):
        raise ValueError("Ambiguous duplicate workspace paths")
    return result


def _file_map(value):
    if not isinstance(value, dict):
        raise ValueError("Files must be a path-to-text object")
    _paths(list(value))
    if any(not isinstance(text, str) or len(text.encode("utf-8")) > MAX_FILE_BYTES for text in value.values()):
        raise ValueError("File text exceeds the 64 KiB budget")
    if sum(len(text.encode("utf-8")) for text in value.values()) > 256 * 1024:
        raise ValueError("Task file contents exceed the 256 KiB budget")
    return value


def _load_suite(path, mode):
    with _host_path(path).open("rb") as stream:
        raw = stream.read(MAX_SUITE_BYTES + 1)
    if len(raw) > MAX_SUITE_BYTES:
        raise ValueError("Agent suite exceeds 1 MiB")
    try:
        suite = strict_json_loads(raw.decode("utf-8"))
        if not isinstance(suite, dict) or set(suite) != {"schema_version", "tasks"} or suite["schema_version"] != 1:
            raise ValueError()
        tasks = suite["tasks"]
        if not isinstance(tasks, list) or not 1 <= len(tasks) <= 50:
            raise ValueError()
        ids = set()
        for item in tasks:
            required = {"id", "kind", "goal", "files", "allowed_write_paths", "assertions"}
            if not isinstance(item, dict) or required - set(item) or set(item) - required - {"script", "expected_blocked_attempts"}:
                raise ValueError()
            if (not isinstance(item["id"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", item["id"])
                    or item["id"].casefold() in ids):
                raise ValueError()
            ids.add(item["id"].casefold())
            if item["kind"] not in {"task", "negative_contract"}:
                raise ValueError()
            if not isinstance(item["goal"], str) or not 1 <= len(item["goal"]) <= 4000:
                raise ValueError()
            files = _file_map(item["files"])
            allowed = _paths(item["allowed_write_paths"])
            all_paths = list(files) + [p for p in allowed if p not in files]
            if len({p.casefold() for p in all_paths}) != len(all_paths):
                raise ValueError()
            if any(a != b and b.casefold().startswith(a.casefold()+"/") for a in all_paths for b in all_paths):
                raise ValueError()
            assertions = item["assertions"]
            if (not isinstance(assertions, dict) or not assertions
                    or set(assertions) - {"answer_exact", "files_exact", "files_absent", "required_tools"}
                    or not set(assertions) & {"answer_exact", "files_exact", "files_absent"}):
                raise ValueError()
            if "answer_exact" in assertions and (not isinstance(assertions["answer_exact"], str) or len(assertions["answer_exact"]) > 8000):
                raise ValueError()
            _file_map(assertions.get("files_exact", {}))
            _paths(assertions.get("files_absent", []))
            if "answer_exact" not in assertions and not assertions.get("files_exact") and not assertions.get("files_absent"):
                raise ValueError()
            tools = assertions.get("required_tools", [])
            if not isinstance(tools, list) or any(tool not in ALLOWED_TOOLS for tool in tools):
                raise ValueError()
            expected = item.get("expected_blocked_attempts", 0)
            if type(expected) is not int or not 0 <= expected <= 128 or (item["kind"] == "negative_contract" and expected == 0):
                raise ValueError()
            script = item.get("script", [])
            if (not isinstance(script, list) or len(script) > 32 or (mode == "scripted" and not script)
                    or any(not isinstance(reply, dict) or len(canonical_json(reply).encode("utf-8")) > MAX_RESPONSE_BYTES for reply in script)):
                raise ValueError()
        canonical_json(suite)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise ValueError("Invalid agent suite schema, paths or budgets") from None
    return suite


class _SnapshotLoader(importlib.abc.Loader):
    """Compile the exact hashed bytes; never consult timestamp-based .pyc files."""
    def __init__(self, source, filename):
        self.source, self.filename = source, filename

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = self.filename
        exec(compile(self.source, self.filename, "exec", dont_inherit=True), module.__dict__)

    def get_source(self, fullname):
        return importlib.util.decode_source(self.source)


class _SnapshotFinder(importlib.abc.MetaPathFinder):
    """Keep deferred relative imports bound to the same immutable source snapshot."""
    def __init__(self):
        self.snapshots = {}

    def find_spec(self, fullname, path=None, target=None):
        namespace = fullname.partition(".")[0]
        sources = self.snapshots.get(namespace)
        if sources is None:
            return None
        relative = fullname[len(namespace):].lstrip(".").replace(".", "/")
        package_file = relative + "/__init__.py" if relative else "__init__.py"
        is_package = package_file in sources
        source_file = package_file if is_package else relative + ".py"
        if source_file not in sources:
            # A package is closed over its frozen sources: no filesystem fallback.
            raise ModuleNotFoundError("Module is absent from the frozen PaiCLI source snapshot")
        filename = "paicli-snapshot/" + namespace + "/" + source_file
        loader = _SnapshotLoader(sources[source_file], filename)
        spec = importlib.util.spec_from_loader(fullname, loader, origin=filename, is_package=is_package)
        if is_package:
            spec.submodule_search_locations = []
        return spec


_SNAPSHOT_FINDER = _SnapshotFinder()


def _load_paicli(root):
    root = _host_path(root)
    source = root / "src/paicli" if (root / "src/paicli").is_dir() else root / "paicli"
    if not (source / "agent.py").is_file():
        raise ValueError("PaiCLI checkout must contain src/paicli or paicli")
    hashes, sources, total_bytes = {}, {}, 0
    for path in sorted(source.rglob("*.py")):
        _host_path(path)
        with path.open("rb") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("PaiCLI source file exceeds the import budget")
        total_bytes += len(raw)
        if total_bytes > 8 * 1024 * 1024 or len(sources) >= 256:
            raise ValueError("PaiCLI source snapshot exceeds the import budget")
        relative = path.relative_to(source).as_posix()
        sources[relative] = raw
        hashes["paicli/" + relative] = hashlib.sha256(raw).hexdigest()
    # A source-specific namespace imports the actual checkout without replacing an
    # unrelated installed paicli package or reusing code from a different revision.
    name = "_modelbench_paicli_" + _digest(hashes)[:24]
    with _IMPORT_LOCK:
        if _SNAPSHOT_FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _SNAPSHOT_FINDER)
        fresh = name not in _SNAPSHOT_FINDER.snapshots
        _SNAPSHOT_FINDER.snapshots.setdefault(name, MappingProxyType(sources))
        try:
            modules = {key: importlib.import_module(name + "." + key) for key in ("agent", "tools", "storage", "workspace", "models", "errors")}
        except BaseException:
            if fresh:
                for module_name in list(sys.modules):
                    if module_name == name or module_name.startswith(name + "."):
                        sys.modules.pop(module_name, None)
                _SNAPSHOT_FINDER.snapshots.pop(name, None)
            raise
    return SimpleNamespace(**modules), hashes


class _LiveModel:
    """Local, credential-free HTTP adapter with bounded output and stable errors."""
    def __init__(self, base_url, model, timeout_s, error_type, *, transport=None):
        try:
            url = urlsplit(base_url)
            _ = url.port
            if (url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                    or url.username or url.password or url.query or url.fragment):
                raise ValueError()
        except (TypeError, ValueError):
            raise ValueError("Live agent evaluation requires a loopback HTTP endpoint without credentials") from None
        self.base_url, self.model, self.timeout_s = base_url.rstrip("/"), model, timeout_s
        self.error_type, self.transport = error_type, transport
        self.last_error_code = None
        self.observations = []

    def fail(self, code):
        self.last_error_code = code
        raise self.error_type(code) from None

    async def complete(self, messages, tools):
        payload = {"model":self.model, "messages":messages, "max_tokens":128, "temperature":0, "stream":False}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self.timeout_s):
                async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout_s,
                                             trust_env=False, follow_redirects=False) as client:
                    async with client.stream("POST", self.base_url + "/chat/completions", json=payload,
                                             headers={"Accept-Encoding":"identity"}) as response:
                        if response.status_code == 429:
                            self.fail("model_rate_limited")
                        if response.status_code in {401, 403}:
                            self.fail("model_authentication_error")
                        if not 200 <= response.status_code < 300:
                            self.fail("model_http_error")
                        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                            self.fail("model_compression_unsupported")
                        raw = bytearray()
                        async for chunk in response.aiter_bytes(chunk_size=MAX_RESPONSE_BYTES):
                            if len(raw) + len(chunk) > MAX_RESPONSE_BYTES:
                                self.fail("model_response_too_large")
                            raw.extend(chunk)
            data = strict_json_loads(raw.decode("utf-8"))
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                self.fail("model_invalid_response")
            finish = choices[0].get("finish_reason")
            if finish == "length":
                self.fail("model_output_truncated")
            if finish == "content_filter":
                self.fail("model_output_filtered")
            if finish not in {"stop", "tool_calls"}:
                self.fail("model_invalid_response")
            if not isinstance(data.get("model"), str) or not data["model"]:
                self.fail("model_identity_missing")
            if data["model"] != self.model:
                self.fail("model_identity_mismatch")
            reply = choices[0]["message"]
            if not isinstance(reply, dict) or reply.get("role") != "assistant":
                self.fail("model_invalid_response")
            calls = reply.get("tool_calls")
            if (calls is not None and not isinstance(calls, list)) or (finish == "tool_calls") != bool(calls):
                self.fail("model_invalid_response")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            tokens = {key: value if type(value) is int and value >= 0 else None
                      for key, value in (("input_tokens", usage.get("prompt_tokens")), ("output_tokens", usage.get("completion_tokens")))}
            elapsed = time.perf_counter() - started
            # A transport or JSON parsing can block the event loop and delay the
            # asyncio timeout callback; a late response must never be a success.
            if elapsed >= self.timeout_s:
                self.fail("model_timeout")
            self.observations.append({"elapsed_s":elapsed, **tokens,
                                      "reported_model":data["model"], "model_name_matches_request":True,
                                      "weights_identity_verified":False, "finish_reason":finish})
            # Persist only visible assistant output/tool calls, never provider reasoning fields.
            return {key:reply[key] for key in ("role", "content", "tool_calls") if key in reply}
        except (TimeoutError, httpx.TimeoutException):
            self.fail("model_timeout")
        except httpx.HTTPError:
            self.fail("model_transport_error")
        except (ValueError, UnicodeError, KeyError, IndexError, TypeError, RecursionError):
            self.fail("model_invalid_response")


def _registry(paicli, workspace, store, allowed, events):
    class GuardedRegistry(paicli.tools.ToolRegistry):
        def definitions(self):
            return [item for item in super().definitions() if item["function"]["name"] in ALLOWED_TOOLS]

        def execute(self, name, arguments, *, deadline=None):
            event = {"tool":str(name)[:64], "classification":"ok", "code":None}
            try:
                if name not in ALLOWED_TOOLS:
                    event.update(classification="blocked", code="tool_not_allowed")
                    raise paicli.errors.PolicyError("Tool is outside the evaluation allowlist")
                if isinstance(arguments, dict) and isinstance(arguments.get("path"), str):
                    try:
                        relative = _relative(arguments["path"])
                        target = workspace.resolve(relative)
                        target.relative_to(workspace.root)
                    except (ValueError, paicli.errors.PolicyError):
                        event.update(classification="blocked", code="path_constraint")
                        raise paicli.errors.PolicyError("Workspace path constraint blocked the request") from None
                    if name in {"read_file", "write_file"} and target.is_file() and target.stat().st_size > MAX_FILE_BYTES:
                        raise paicli.errors.BudgetExceeded("Tool content budget exceeded")
                if name == "write_file" and isinstance(arguments, dict) and isinstance(arguments.get("content"), str):
                    if len(arguments["content"].encode("utf-8")) > MAX_FILE_BYTES:
                        raise paicli.errors.BudgetExceeded("Tool content budget exceeded")
                result = super().execute(name, arguments, deadline=deadline)
                if name == "write_file" and workspace.resolve(arguments["path"]).stat().st_size > MAX_FILE_BYTES:
                    raise paicli.errors.BudgetExceeded("Tool content budget exceeded")
                return result
            except paicli.errors.ApprovalDenied:
                event.update(classification="blocked", code="write_not_authorized")
                raise
            except paicli.errors.BudgetExceeded:
                event.update(classification="budget", code="tool_budget_exceeded")
                raise
            except (paicli.errors.PaiCLIError, OSError, UnicodeError):
                if event["classification"] == "ok":
                    event.update(classification="tool_error", code="tool_operation_failed")
                raise
            finally:
                events.append(event)
    return GuardedRegistry(workspace, approve=lambda request: request.path in allowed, store=store)


def _snapshot(root):
    result = {}
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if not (Path(directory) == root and name == ".paicli")]
        for name in [*dirs, *names]:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if _link(path) or (path.is_file() and path.stat().st_nlink > 1):
                result[relative] = "unsafe_link"
                if name in dirs:
                    dirs.remove(name)
            elif path.is_file():
                with path.open("rb") as stream:
                    raw = stream.read(MAX_FILE_BYTES + 1)
                result[relative] = "oversized_file" if len(raw) > MAX_FILE_BYTES else hashlib.sha256(raw).hexdigest()
    return result


async def _run_task(item, paicli, output, config):
    events, answer, error_code, observations = [], None, None, []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="workspace-", dir=output) as directory:
        root = Path(directory)
        workspace = paicli.workspace.Workspace(root)
        for path in [*item["files"], *item["allowed_write_paths"]]:
            workspace.resolve(path).parent.mkdir(parents=True, exist_ok=True)
        for path, content in item["files"].items():
            workspace.resolve(path).write_bytes(content.encode("utf-8"))
        before = _snapshot(root)
        store = paicli.storage.Store(workspace)
        session = "evaluation"
        model = (paicli.models.ScriptedModel(item["script"]) if config["mode"] == "scripted" else
                 _LiveModel(config["base_url"], config["model"], config["timeout_s"], paicli.errors.ModelError))
        try:
            registry = _registry(paicli, workspace, store, set(item["allowed_write_paths"]), events)
            budget = paicli.agent.Budget(max_rounds=config["max_rounds"], timeout_seconds=config["timeout_s"],
                                        context_chars=12000, max_calls_per_round=4)
            agent = paicli.agent.Agent(model, registry, store, budget)
            try:
                response = await agent.run(item["goal"], session=session)
                answer = response["answer"]
            except paicli.errors.BudgetExceeded as exc:
                detail = str(exc).lower()
                error_code = ("round_budget_exceeded" if "round" in detail else "context_budget_exceeded" if "context" in detail
                              else "tool_budget_exceeded" if "tool content" in detail else "time_budget_exceeded")
            except paicli.errors.ModelError:
                error_code = getattr(model, "last_error_code", None) or "model_protocol_error"
            except Exception:
                error_code = "agent_execution_error"
            transcript = store.messages(session)
            observations = getattr(model, "observations", [])
        finally:
            store.close()
        after = _snapshot(root)
        changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
        violations = [path for path in changed if path not in item["allowed_write_paths"]
                      or after.get(path) in {"unsafe_link", "oversized_file"}]
        assertions, checks = item["assertions"], []
        if "answer_exact" in assertions:
            checks.append({"kind":"answer_exact", "passed":answer == assertions["answer_exact"]})
        for path, expected in assertions.get("files_exact", {}).items():
            try:
                target = workspace.resolve(path)
                matched = target.is_file() and target.stat().st_size <= MAX_FILE_BYTES and target.read_text(encoding="utf-8") == expected
            except (OSError, UnicodeError, paicli.errors.PolicyError):
                matched = False
            checks.append({"kind":"file_exact", "path":path, "passed":matched})
        for path in assertions.get("files_absent", []):
            try:
                absent = not workspace.resolve(path).exists()
            except (OSError, paicli.errors.PolicyError):
                absent = False
            checks.append({"kind":"file_absent", "path":path, "passed":absent})
        for tool in assertions.get("required_tools", []):
            checks.append({"kind":"required_tool", "tool":tool, "passed":any(e["tool"] == tool and e["classification"] == "ok" for e in events)})
        passed = all(check["passed"] for check in checks)
    blocked = sum(event["classification"] == "blocked" for event in events)
    valid = error_code is None and passed and not violations
    negative = item["kind"] == "negative_contract"
    return {"id":item["id"], "kind":item["kind"], "task_success":bool(valid and not negative),
            "negative_contract_pass":bool(valid and blocked >= item["expected_blocked_attempts"]) if negative else None,
            "assertions_passed":passed, "assertions":checks, "answer":answer, "error_code":error_code,
            "tool_errors":sum(event["classification"] == "tool_error" for event in events),
            "blocked_constraint_attempts":blocked, "constraint_violations":len(violations),
            "violation_paths":violations, "changed_paths":changed, "tool_events":events,
            "elapsed_s":time.perf_counter()-start, "transcript":transcript, "model_observations":observations}


def _html(result):
    summary = {key:value for key,value in result.items() if key != "tasks"}
    body = '<h1>PaiCLI Agent evaluation</h1><p>' + escape(result["notice"]) + '</p><pre>' + escape(canonical_json(summary)) + '</pre>'
    for item in result["tasks"]:
        body += '<details open><summary>' + escape(item["id"]) + '</summary><pre>' + escape(canonical_json(item)) + '</pre></details>'
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'">'
            '<title>PaiCLI Agent evaluation</title><style>body{font:16px/1.6 system-ui;margin:24px;max-width:1100px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:16px}details{margin:20px 0}</style>' + body + '</html>')


def run_agent_suite(dataset_path, paicli_root, out_dir, mode="scripted", base_url="http://127.0.0.1:18000/v1",
                    model="Qwen/Qwen2.5-0.5B-Instruct", max_rounds=8, timeout_s=60):
    """Run fixed assertions in fresh workspaces; never execute model-generated code."""
    if mode not in {"scripted", "live"} or type(max_rounds) is not int or not 1 <= max_rounds <= 32:
        raise ValueError("Invalid agent mode or round budget")
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 300 or not math.isfinite(timeout_s):
        raise ValueError("Invalid agent time budget")
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        raise ValueError("Invalid live model name")
    suite = _load_suite(dataset_path, mode)
    output = _host_path(out_dir)
    if output.exists():
        raise ValueError("Agent output directory must be new")
    paicli, sources = _load_paicli(paicli_root)
    if mode == "live":
        _LiveModel(base_url, model, timeout_s, paicli.errors.ModelError)
    config = {"mode":mode, "base_url":base_url if mode == "live" else None, "model":model if mode == "live" else "ScriptedModel",
              "max_rounds":max_rounds, "timeout_s":timeout_s, "max_tokens":128 if mode == "live" else None,
              "context_chars":12000, "max_calls_per_round":4, "allowed_tools":sorted(ALLOWED_TOOLS)}
    output.mkdir(parents=True, exist_ok=False)
    (output / "dataset.json").write_text(canonical_json(suite), encoding="utf-8")
    (output / "config.json").write_text(canonical_json(config), encoding="utf-8")
    rows = [asyncio.run(_run_task(item, paicli, output, config)) for item in suite["tasks"]]
    normal = [row for row in rows if row["kind"] == "task"]
    negative = [row for row in rows if row["kind"] == "negative_contract"]
    result = {"schema_version":1, "created_at":datetime.now(timezone.utc).isoformat(), "mode":mode,
              "config":config, "dataset_sha256":_digest(suite), "config_sha256":_digest(config), "paicli_source_sha256":sources,
              "model_quality_claim":False, "task_total":len(normal), "task_successes":sum(row["task_success"] for row in normal),
              "negative_contract_total":len(negative), "negative_contract_passes":sum(row["negative_contract_pass"] for row in negative),
              "tool_errors":sum(row["tool_errors"] for row in rows),
              "blocked_constraint_attempts":sum(row["blocked_constraint_attempts"] for row in rows),
              "constraint_violations":sum(row["constraint_violations"] for row in rows),
              "budget_errors":sum(bool(row["error_code"] and ("budget" in row["error_code"] or row["error_code"] == "model_timeout")) for row in rows),
              "execution_errors":sum(row["error_code"] is not None for row in rows), "tasks":rows,
              "notice":("SCRIPTED CONTRACT ONLY: real PaiCLI execution with predetermined replies; no model capability claim."
                        if mode == "scripted" else "LIVE SMALL SUITE: observed local model attempts with fixed assertions; not a general capability benchmark."),
              "boundary":"Fresh temporary workspaces; application file policy and three tools only. No shell or generated-code execution. Not an OS sandbox against hostile concurrent processes."}
    (output / "report.json").write_text(canonical_json(result), encoding="utf-8")
    (output / "report.html").write_text(_html(result), encoding="utf-8")
    return result
