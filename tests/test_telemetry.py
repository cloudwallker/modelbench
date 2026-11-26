"""Safe vLLM metrics collection, aggregation and counter-delta contracts."""
import asyncio
import copy
import json

import httpx
import pytest

from modelbench import telemetry as telemetry_module


@pytest.fixture
def telemetry():
    return telemetry_module


REAL_FORMAT = r'''
# HELP vllm:num_requests_running Number of requests currently running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="private-model",engine="0"} 2.0
vllm:num_requests_running{engine="1",model_name="private-model"} 3.0
# TYPE vllm:request_success_total counter
vllm:request_success_total{model_name="private-model",finished_reason="stop"} 8.0
vllm:request_success_total{finish_reason="length",model_name="private-model"} 2.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="private-model",engine="0"} 0.4
vllm:kv_cache_usage_perc{model_name="private-model",engine="1"} 0.7
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{model_name="private-model",le="+Inf"} 10
vllm:e2e_request_latency_seconds_sum{model_name="private-model"} 2.5e1
vllm:e2e_request_latency_seconds_count{model_name="private-model"} 10 1730000000000
vllm:prompt_tokens_total{model_name="private-model"} 100
vllm:generation_tokens_total{model_name="private-model"} 200
vllm:time_to_first_token_seconds_sum{model_name="private-model"} 1.5
vllm:time_to_first_token_seconds_count{model_name="private-model"} 10
vllm:time_per_output_token_seconds_sum{model_name="private-model"} 0.75
vllm:time_per_output_token_seconds_count{model_name="private-model"} 10
python_info{secret="do-not-persist"} 1
unrelated_bad_line not-a-number
'''


def test_real_format_aggregates_same_model_and_discards_raw_labels(telemetry):
    result = telemetry.parse_prometheus(REAL_FORMAT)
    assert result["status"] == "ok"
    assert result["scope"] == "server_global"
    assert result["metrics"]["vllm:num_requests_running"] == 5
    assert result["metrics"]["vllm:request_success_total"] == 10
    assert result["metrics"]["vllm:kv_cache_usage_perc"] == 0.7
    assert result["metrics"]["vllm:e2e_request_latency_seconds_sum"] == 25
    assert result["aggregation"]["vllm:num_requests_running"] == "sum"
    assert result["aggregation"]["vllm:kv_cache_usage_perc"] == "max"
    assert result["metric_types"]["vllm:e2e_request_latency_seconds_sum"] == "counter"
    assert result["metric_types"]["vllm:num_requests_running"] == "gauge"
    assert "vllm:num_requests_waiting" in result["missing"]
    assert result["model_count"] == 1
    assert result["model_identity"] == "labeled"
    assert len(result["model_fingerprint"]) == 64
    encoded = json.dumps(result)
    assert "private-model" not in encoded
    assert "finished_reason" not in encoded
    assert "do-not-persist" not in encoded
    assert "python_info" not in result["metrics"]


def test_escaped_labels_trailing_comma_and_scientific_notation(telemetry):
    payload = r'vllm:prompt_tokens_total{model_name="model\"\\\nname",engine="0",} 1.2e2' + "\n"
    result = telemetry.parse_prometheus(payload)
    assert result["metrics"]["vllm:prompt_tokens_total"] == 120
    assert result["model_identity"] == "labeled"


def test_multiple_models_are_not_silently_aggregated(telemetry):
    result = telemetry.parse_prometheus(
        'vllm:prompt_tokens_total{model_name="one"} 3\n'
        'vllm:generation_tokens_total{model_name="two"} 4\n')
    assert result["status"] == "error"
    assert result["error_code"] == "multiple_models"
    assert result["metrics"] == {}
    assert result["model_count"] == 2
    assert result["model_fingerprint"] is None


def test_unlabeled_metrics_remain_server_global_with_unknown_model(telemetry):
    result = telemetry.parse_prometheus("vllm:num_requests_waiting 0\n")
    assert result["metrics"]["vllm:num_requests_waiting"] == 0
    assert result["model_identity"] == "unlabeled"
    assert result["model_fingerprint"] is None


@pytest.mark.parametrize("bad_line", [
    "vllm:prompt_tokens_total NaN", "vllm:prompt_tokens_total +Inf",
    "vllm:prompt_tokens_total -1", "vllm:prompt_tokens_total 1_000",
    'vllm:prompt_tokens_total{engine="0",engine="1"} 1',
    r'vllm:prompt_tokens_total{engine="bad\tvalue"} 1',
    'vllm:prompt_tokens_total{engine="0"} 1 trailing',
    'vllm:prompt_tokens_total{engine="0"} 1\nvllm:prompt_tokens_total{engine="0"} 2',
    '# TYPE vllm:prompt_tokens_total gauge\nvllm:prompt_tokens_total 1',
])
def test_invalid_or_duplicate_series_are_missing_not_partial_totals(telemetry, bad_line):
    result = telemetry.parse_prometheus("vllm:num_requests_waiting 2\n" + bad_line + "\n")
    assert result["status"] == "partial"
    assert "vllm:prompt_tokens_total" not in result["metrics"]
    assert "vllm:prompt_tokens_total" in result["missing"]
    assert result["invalid_metrics"]["vllm:prompt_tokens_total"]
    assert result["metrics"]["vllm:num_requests_waiting"] == 2


def test_label_order_does_not_hide_duplicate_series(telemetry):
    result = telemetry.parse_prometheus(
        'vllm:num_requests_running{engine="0",model_name="one"} 1\n'
        'vllm:num_requests_running{model_name="one",engine="0"} 2\n')
    assert result["metrics"] == {}
    assert "duplicate_series" in result["invalid_metrics"]["vllm:num_requests_running"]


def test_mixed_labeled_and_unlabeled_series_are_not_summed(telemetry):
    result = telemetry.parse_prometheus('vllm:num_requests_running 1\n'
                                        'vllm:num_requests_running{model_name="one"} 2\n')
    assert "vllm:num_requests_running" not in result["metrics"]
    assert result["model_identity"] == "partial"


def test_ratio_is_not_summed_or_allowed_outside_zero_one(telemetry):
    result = telemetry.parse_prometheus("vllm:gpu_cache_usage_perc 1.01\n")
    assert "vllm:gpu_cache_usage_perc" in result["missing"]


def test_parser_rejects_oversize_and_non_utf8_without_returning_body(telemetry):
    assert telemetry.parse_prometheus("x" * (1024 * 1024 + 1))["error_code"] == "response_too_large"
    assert telemetry.parse_prometheus(b"\xff")["error_code"] == "invalid_encoding"


def test_collector_derives_same_origin_endpoint_and_sends_no_credentials(telemetry, monkeypatch):
    monkeypatch.setenv("MODELBENCH_API_KEY", "do-not-send")
    monkeypatch.setenv("HTTP_PROXY", "http://invalid-proxy.example:1")
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, text=REAL_FORMAT)

    result = telemetry.collect_metrics("http://localhost:8000/prefix/v1", transport=httpx.MockTransport(handler))
    assert result["status"] == "ok"
    assert str(requests[0].url) == "http://localhost:8000/metrics"
    assert "authorization" not in requests[0].headers
    assert "cookie" not in requests[0].headers
    assert requests[0].headers["accept-encoding"] == "identity"
    assert result["endpoint"] == "http://localhost:8000/metrics"
    assert result["timestamp"].endswith("+00:00")


@pytest.mark.parametrize("url", ["ftp://localhost/v1", "http://user:secret@localhost/v1",
                                "http://localhost/v1?key=secret", "http://localhost/v1#secret",
                                "http://localhost:bad/v1", "http://local\\host/v1", "http://local\nhost/v1"])
def test_invalid_endpoint_never_makes_a_request(telemetry, url):
    requests = []
    result = telemetry.collect_metrics(url, transport=httpx.MockTransport(lambda request: requests.append(request)))
    assert result["status"] == "error"
    assert result["error_code"] == "invalid_endpoint"
    assert not requests
    assert "secret" not in json.dumps(result)


@pytest.mark.parametrize("status,code", [(302, "redirect_blocked"), (401, "authentication_error"),
                                        (404, "http_error"), (503, "http_error")])
def test_endpoint_errors_do_not_follow_redirects_or_persist_response(telemetry, status, code):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, headers={"location": "http://elsewhere.invalid/private"}, text="secret-body")

    result = telemetry.collect_metrics("http://localhost/v1", transport=httpx.MockTransport(handler))
    assert result["error_code"] == code
    assert len(requests) == 1
    assert "secret-body" not in json.dumps(result)


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks, delay=0):
        self.chunks, self.delay, self.closed = chunks, delay, False

    async def __aiter__(self):
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield chunk

    async def aclose(self):
        self.closed = True


def test_total_deadline_stops_slow_continuously_arriving_stream(telemetry):
    stream = ChunkStream([b"# ping\n"] * 20, delay=0.01)
    result = telemetry.collect_metrics("http://localhost/v1", timeout_s=0.025,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream)))
    assert result["error_code"] == "timeout"
    assert stream.closed


def test_collector_limits_total_bytes_and_closes_stream(telemetry):
    stream = ChunkStream([b"x" * 65536] * 17)
    result = telemetry.collect_metrics("http://localhost/v1",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream)))
    assert result["error_code"] == "response_too_large"
    assert stream.closed


def test_collector_handles_connection_failure_without_exposing_exception(telemetry):
    def handler(request):
        raise httpx.ConnectError("private internal details", request=request)
    result = telemetry.collect_metrics("http://localhost/v1", transport=httpx.MockTransport(handler))
    assert result["error_code"] == "connection_error"
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_timeouts_never_start_network_io(telemetry, timeout):
    requests = []
    result = telemetry.collect_metrics("http://localhost/v1", timeout_s=timeout,
        transport=httpx.MockTransport(lambda request: requests.append(request)))
    assert result["error_code"] == "invalid_timeout"
    assert not requests


@pytest.mark.parametrize("headers,code", [({"content-length": "1048577"}, "response_too_large"),
                                         ({"content-encoding": "gzip"}, "unsupported_encoding")])
def test_collector_rejects_oversize_or_encoded_payload_before_reading(telemetry, headers, code):
    class MustNotRead(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("response body should not be consumed")
            yield b""
    result = telemetry.collect_metrics("http://localhost/v1", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers=headers, stream=MustNotRead())))
    assert result["error_code"] == code


def test_aggregate_overflow_is_missing_and_never_serializes_infinity(telemetry):
    result = telemetry.parse_prometheus('vllm:prompt_tokens_total{engine="0"} 1e308\n'
                                        'vllm:prompt_tokens_total{engine="1"} 1e308\n')
    assert "vllm:prompt_tokens_total" in result["missing"]
    json.dumps(result, allow_nan=False)


def test_delta_counts_and_gauges_keep_distinct_semantics(telemetry):
    before = telemetry.parse_prometheus('vllm:prompt_tokens_total 100\nvllm:num_requests_running 3\n')
    after = telemetry.parse_prometheus('vllm:prompt_tokens_total 130\nvllm:num_requests_running 1\n')
    result = telemetry.metric_delta(before, after)
    assert result["counter_deltas"]["vllm:prompt_tokens_total"] == 30
    assert result["gauges"]["vllm:num_requests_running"] == {"before": 3, "after": 1}
    assert not result["counter_resets"]
    assert result["scope"] == "server_global"


def test_counter_reset_is_not_a_negative_delta_or_hidden_by_other_series(telemetry):
    before = telemetry.parse_prometheus('vllm:request_success_total{finish_reason="stop"} 10\n'
                                        'vllm:request_success_total{finish_reason="length"} 10\n')
    after = telemetry.parse_prometheus('vllm:request_success_total{finish_reason="stop"} 1\n'
                                       'vllm:request_success_total{finish_reason="length"} 30\n')
    result = telemetry.metric_delta(before, after)
    assert result["counter_deltas"]["vllm:request_success_total"] is None
    assert "vllm:request_success_total" in result["counter_resets"]


def test_delta_marks_changed_series_and_missing_metrics(telemetry):
    before = telemetry.parse_prometheus('vllm:prompt_tokens_total{engine="0"} 10\n')
    after = telemetry.parse_prometheus('vllm:prompt_tokens_total{engine="1"} 20\nvllm:generation_tokens_total 2\n')
    result = telemetry.metric_delta(before, after)
    assert result["counter_deltas"]["vllm:prompt_tokens_total"] is None
    assert "vllm:prompt_tokens_total" in result["series_changed"]
    assert "vllm:generation_tokens_total" in result["missing"]


def test_delta_does_not_mix_different_models_or_endpoints(telemetry):
    before = telemetry.parse_prometheus('vllm:prompt_tokens_total{model_name="one"} 1\n')
    after = telemetry.parse_prometheus('vllm:prompt_tokens_total{model_name="two"} 2\n')
    assert telemetry.metric_delta(before, after)["error_code"] == "scope_changed"
    after = copy.deepcopy(before)
    before["endpoint"], after["endpoint"] = "http://one/metrics", "http://two/metrics"
    assert telemetry.metric_delta(before, after)["error_code"] == "scope_changed"


def test_aggregate_counter_reset_is_still_detected_without_series_evidence(telemetry):
    before = telemetry.parse_prometheus("vllm:prompt_tokens_total 100\n")
    after = telemetry.parse_prometheus("vllm:prompt_tokens_total 1\n")
    before.pop("series")
    after.pop("series")
    result = telemetry.metric_delta(before, after)
    assert "vllm:prompt_tokens_total" in result["counter_resets"]
    assert result["counter_deltas"]["vllm:prompt_tokens_total"] is None


def test_delta_preserves_partial_source_status_and_missing_measurements(telemetry):
    snapshot = telemetry.parse_prometheus("vllm:prompt_tokens_total 1\nvllm:generation_tokens_total NaN\n")
    result = telemetry.metric_delta(snapshot, snapshot)
    assert result["status"] == "partial"
    assert "vllm:generation_tokens_total" in result["missing"]
