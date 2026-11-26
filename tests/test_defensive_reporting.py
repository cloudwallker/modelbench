"""Old persisted observations must not poison summaries or HTML reports."""
import copy
import math

import pytest

from modelbench import reporting


def measured_run():
    run = {
        "id": "synthetic", "status": "completed", "created_at": "synthetic",
        "config": {"backend": "openai", "model": "synthetic"},
        "dataset_sha256": "synthetic",
        "samples": [{"id": "one", "prompt": "<script>unsafe</script>", "expected": "ok", "scorer": "exact"}],
        "attempts": [{"id": 1, "elapsed_s": 1.0, "status": "completed", "initial_pending": 1}],
    }
    rows = [{"sample_id": "one", "status": "success", "output": "ok",
             "score": {"passed": True},
             "generation": {"text": "ok", "elapsed_s": 1.0, "ttft_s": 0.5,
                            "input_tokens": 1, "output_tokens": 2, "model": "synthetic",
                            "metadata": {"fixture": False}}}]
    return run, rows


@pytest.mark.parametrize("value", [10 ** 400, -(10 ** 400), math.inf, math.nan, True, "1", -1])
def test_nonfinite_or_unrepresentable_observation_is_not_measured(value):
    assert reporting._finite_nonnegative(value) is False


@pytest.mark.parametrize("value", [2 ** 31, 10 ** 400])
def test_oversized_persisted_token_count_is_missing(value):
    metric = reporting._tokens([{"output_tokens": 0}, {"output_tokens": value}], "output_tokens")
    assert metric == {"total": None, "known_total": 0, "measured_samples": 1, "missing_samples": 1}


def test_largest_supported_token_count_remains_measured():
    assert reporting._tokens([{"input_tokens": 2 ** 31 - 1}], "input_tokens")["total"] == 2 ** 31 - 1


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "elapsed_s", "ttft_s", "attempt_elapsed"])
def test_poisoned_old_results_still_render_with_missing_measurements(field):
    run, rows = measured_run()
    if field == "attempt_elapsed":
        run["attempts"][0]["elapsed_s"] = 10 ** 400
    else:
        rows[0]["generation"][field] = 10 ** 400
    original = copy.deepcopy((run, rows))
    summary = reporting.summarize(run, rows)
    if field.endswith("tokens"):
        assert summary["tokens"][field.split("_")[0]]["total"] is None
    elif field == "attempt_elapsed":
        assert summary["overall_walltime_s"] is None
    else:
        assert summary["latency_s" if field == "elapsed_s" else "ttft_s"]["p50"] is None
    if field in {"output_tokens", "attempt_elapsed"}:
        assert summary["overall_throughput_tokens_per_s"] is None
        assert summary["throughput_unavailable_reason"]
    document = reporting.render_html(summary, rows)
    assert "<script>unsafe</script>" not in document
    assert "&lt;script&gt;unsafe&lt;/script&gt;" in document
    assert (run, rows) == original


def test_derived_throughput_overflow_remains_unknown():
    run, rows = measured_run()
    run["attempts"][0]["elapsed_s"] = 5e-324
    summary = reporting.summarize(run, rows)
    assert summary["overall_throughput_tokens_per_s"] is None
    assert summary["throughput_unavailable_reason"]
