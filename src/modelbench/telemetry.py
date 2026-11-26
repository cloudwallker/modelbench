"""Bounded, credential-free vLLM Prometheus observation and safe deltas.

Only whitelisted metrics survive collection. Labels exist only during parsing;
the snapshot keeps opaque series/model fingerprints, never raw labels or bodies.
Server-global counters include other clients and cannot be attributed to a run.
"""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import time
from urllib.parse import urlsplit, urlunsplit

import httpx


MAX_BYTES = 1024 * 1024
_GAUGES = {"vllm:num_requests_running", "vllm:num_requests_waiting",
           "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"}
_RATIOS = {"vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"}
_COUNTERS = {"vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:request_success_total"}
_HISTOGRAMS = {"vllm:e2e_request_latency_seconds", "vllm:time_to_first_token_seconds",
               "vllm:time_per_output_token_seconds"}
_COUNTERS |= {name + suffix for name in _HISTOGRAMS for suffix in ("_sum", "_count")}
METRIC_TYPES = {name: "gauge" if name in _GAUGES else "counter" for name in sorted(_GAUGES | _COUNTERS)}
_NAME = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(.*)$")
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\\n]|\\["\\n])*)"\s*')
_VALUE = re.compile(r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|Inf|NaN)")


def _snapshot(error_code=None):
    return {"timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "error" if error_code else "ok", "error_code": error_code,
            "scope": "server_global", "endpoint": None,
            "scope_note": "服务端全局观测，可能包含其他客户端负载，不能直接归因于本次评测。",
            "metrics": {}, "metric_types": dict(METRIC_TYPES), "missing": sorted(METRIC_TYPES),
            "aggregation": {name: "max" if name in _RATIOS else "sum" for name in METRIC_TYPES},
            "invalid_metrics": {}, "series": {}, "model_count": 0,
            "model_identity": "unlabeled", "model_fingerprint": None}


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _sample(rest):
    """Parse the legacy text exposition used by vLLM, including escaped labels."""
    labels = {}
    rest = rest.strip()
    if rest.startswith("{"):
        index = 1
        while True:
            while index < len(rest) and rest[index].isspace():
                index += 1
            if index < len(rest) and rest[index] == "}":
                rest = rest[index + 1:]
                break
            match = _LABEL.match(rest, index)
            if not match or match[1] in labels:
                raise ValueError("invalid_labels")
            labels[match[1]] = re.sub(r'\\(["\\n])', lambda item: "\n" if item[1] == "n" else item[1], match[2])
            index = match.end()
            if index < len(rest) and rest[index] == ",":
                index += 1
            elif index >= len(rest) or rest[index] != "}":
                raise ValueError("invalid_labels")
    parts = rest.split()
    if len(parts) not in (1, 2) or not _VALUE.fullmatch(parts[0]):
        raise ValueError("invalid_value")
    if len(parts) == 2 and (not re.fullmatch(r"[+-]?[0-9]+", parts[1])
                            or not -(2 ** 63) <= int(parts[1]) < 2 ** 63):
        raise ValueError("invalid_timestamp")
    return labels, float(parts[0])


def _type_members(name):
    if name in _HISTOGRAMS:
        return {name + "_sum", name + "_count"}, "histogram"
    if name in METRIC_TYPES:
        return {name}, METRIC_TYPES[name]
    if name + "_total" in _COUNTERS:
        return {name + "_total"}, "counter"
    return set(), None


def parse_prometheus(text: str | bytes) -> dict:
    """Parse only the allowlist, invalidating an entire ambiguous metric.

    Counters and request-count gauges sum distinct series for a single model.
    Cache ratios use the maximum observed engine value, never an unweighted sum.
    Missing values and invalid series do not become zeros or partial totals.
    """
    result = _snapshot()
    try:
        raw = text.encode("utf-8") if isinstance(text, str) else text
        if not isinstance(raw, bytes):
            return _snapshot("invalid_payload")
        if len(raw) > MAX_BYTES:
            return _snapshot("response_too_large")
        document = raw.decode("utf-8")
    except UnicodeError:
        return _snapshot("invalid_encoding")
    values, model_groups, model_names = {}, {}, set()
    has_unlabeled = False
    invalid, declared, observed = {}, set(), set()

    def invalidate(name, code):
        invalid.setdefault(name, set()).add(code)

    for raw_line in document.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].split()
            if len(parts) >= 2 and parts[0] == "TYPE":
                members, expected = _type_members(parts[1])
                if len(parts) != 3 or parts[-1] != expected or parts[1] in declared or members & observed:
                    for name in members:
                        invalidate(name, "invalid_type_declaration")
                declared.add(parts[1])
            continue
        match = _NAME.fullmatch(line)
        if not match or match[1] not in METRIC_TYPES:
            continue
        name, rest = match.groups()
        observed.add(name)
        try:
            labels, value = _sample(rest)
        except (ValueError, OverflowError):
            invalidate(name, "invalid_sample")
            continue
        model = labels.get("model_name") or None
        if model is None:
            has_unlabeled = True
        else:
            model_names.add(model)
        model_groups.setdefault(name, set()).add(model)
        series_id = _fingerprint(labels)
        series = values.setdefault(name, {})
        if series_id in series:
            invalidate(name, "duplicate_series")
        elif not math.isfinite(value) or value < 0 or (name in _RATIOS and value > 1):
            invalidate(name, "invalid_value")
        series[series_id] = value
    result["model_count"] = len(model_names)
    result["model_identity"] = "partial" if model_names and has_unlabeled else "labeled" if model_names else "unlabeled"
    if len(model_names) > 1:
        result.update(status="error", error_code="multiple_models")
        return result
    if model_names:
        result["model_fingerprint"] = _fingerprint(next(iter(model_names)))
    for name, series in values.items():
        if len(model_groups[name]) > 1:
            invalidate(name, "ambiguous_model_labels")
        if name in invalid:
            continue
        try:
            aggregate = max(series.values()) if name in _RATIOS else math.fsum(series.values())
        except OverflowError:
            invalidate(name, "aggregate_overflow")
            continue
        if not math.isfinite(aggregate):
            invalidate(name, "aggregate_overflow")
            continue
        result["metrics"][name] = aggregate
        result["series"][name] = series
    result["invalid_metrics"] = {name: sorted(codes) for name, codes in sorted(invalid.items())}
    result["missing"] = sorted(set(METRIC_TYPES) - set(result["metrics"]))
    if not result["metrics"]:
        result.update(status="error", error_code="no_supported_metrics")
    elif invalid:
        result["status"] = "partial"
    return result


def _endpoint(base_url):
    if not isinstance(base_url, str) or any(ord(char) <= 32 or char == "\\" for char in base_url):
        raise ValueError("invalid_endpoint")
    url = urlsplit(base_url)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment):
        raise ValueError("invalid_endpoint")
    _ = url.port  # Reject malformed or out-of-range ports before making a request.
    return urlunsplit((url.scheme, url.netloc, "/metrics", "", ""))


async def _collect(endpoint, timeout_s, transport):
    started = time.perf_counter()
    async with asyncio.timeout(timeout_s):
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False, trust_env=False,
                                    transport=transport, headers={"Accept": "text/plain; version=0.0.4",
                                                                  "Accept-Encoding": "identity"}) as client:
            async with client.stream("GET", endpoint) as response:
                if 300 <= response.status_code < 400:
                    return _snapshot("redirect_blocked")
                if response.status_code in {401, 403}:
                    return _snapshot("authentication_error")
                if not 200 <= response.status_code < 300:
                    return _snapshot("http_error")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    return _snapshot("unsupported_encoding")
                length = response.headers.get("content-length")
                if length is not None and int(length) > MAX_BYTES:
                    return _snapshot("response_too_large")
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if time.perf_counter() - started >= timeout_s:
                        raise TimeoutError
                    if len(body) + len(chunk) > MAX_BYTES:
                        return _snapshot("response_too_large")
                    body.extend(chunk)
                result = parse_prometheus(bytes(body))
                if time.perf_counter() - started >= timeout_s:
                    raise TimeoutError
                return result


def collect_metrics(base_url: str, timeout_s: float = 3, *, transport=None) -> dict:
    """Synchronously collect same-origin /metrics; use a worker in async callers."""
    try:
        endpoint = _endpoint(base_url)
    except (ValueError, TypeError):
        return _snapshot("invalid_endpoint")
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        return _snapshot("invalid_timeout")
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return _snapshot("event_loop_active")
    try:
        result = asyncio.run(_collect(endpoint, timeout_s, transport))
    except (TimeoutError, httpx.TimeoutException):
        result = _snapshot("timeout")
    except httpx.TransportError:
        result = _snapshot("connection_error")
    except (ValueError, UnicodeError):
        result = _snapshot("invalid_response")
    except Exception:
        result = _snapshot("collection_error")
    result["endpoint"] = endpoint
    return result


def metric_delta(before: dict, after: dict) -> dict:
    """Counter differences are unknown on resets, scope changes or series churn."""
    result = {"scope": "server_global", "status": "ok", "error_code": None,
              "before_timestamp": before.get("timestamp"), "after_timestamp": after.get("timestamp"),
              "counter_deltas": {}, "counter_resets": [], "gauges": {}, "missing": [], "series_changed": [],
              "scope_note": "服务端全局增量可能包含其他客户端请求，不能直接归因于本次评测。"}
    if any(before.get(key) != after.get(key) for key in ("scope", "endpoint", "model_identity", "model_fingerprint")):
        result.update(status="error", error_code="scope_changed")
        return result
    if before.get("status") not in {"ok", "partial"} or after.get("status") not in {"ok", "partial"}:
        result.update(status="error", error_code="unavailable_snapshot")
        return result
    left, right = before.get("metrics", {}), after.get("metrics", {})
    result["missing"] = sorted(set(METRIC_TYPES) - (set(left) & set(right)))
    for name in sorted((set(left) | set(right)) & set(METRIC_TYPES)):
        if name in _GAUGES:
            result["gauges"][name] = {"before": left.get(name), "after": right.get(name)}
        if name not in left or name not in right:
            if name in _COUNTERS:
                result["counter_deltas"][name] = None
            continue
        if name in _GAUGES:
            continue
        old_series = before.get("series", {}).get(name, {})
        new_series = after.get("series", {}).get(name, {})
        if right[name] < left[name] and (not old_series or not new_series):
            result["counter_resets"].append(name)
            result["counter_deltas"][name] = None
        elif not old_series or set(old_series) != set(new_series):
            result["series_changed"].append(name)
            result["counter_deltas"][name] = None
        elif any(new_series[key] < old_series[key] for key in old_series):
            result["counter_resets"].append(name)
            result["counter_deltas"][name] = None
        else:
            result["counter_deltas"][name] = right[name] - left[name]
    if (result["counter_resets"] or result["series_changed"] or result["missing"]
            or before["status"] == "partial" or after["status"] == "partial"):
        result["status"] = "partial"
    return result
