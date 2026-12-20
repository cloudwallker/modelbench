"""Report contracts: honest denominators, missing data and safe standalone HTML."""
import copy
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from modelbench import reporting


def make_run(count=4, **config):
    return {
        "id": "run-1", "status": "running", "created_at": "2026-11-06T12:00:00Z",
        "config": {"backend": "openai", "model": "example-model", "revision": "rev-1",
                   "max_new_tokens": 64, "temperature": 0, "concurrency": 2,
                   "executor": "local", "device": "auto", **config},
        "dataset_sha256": "abc123",
        "samples": [{"id": str(i), "prompt": f"问题 {i}", "expected": "答案", "scorer": "exact"}
                    for i in range(count)],
    }


def success(sample_id, *, passed=True, elapsed=1.0, ttft=None, inputs=None, outputs=None):
    return {
        "sample_id": str(sample_id), "status": "success", "output": "答案", "error_code": None,
        "score": {"passed": passed, "reason": "exact_match" if passed else "mismatch"},
        "generation": {"text": "答案", "elapsed_s": elapsed, "ttft_s": ttft,
                       "input_tokens": inputs, "output_tokens": outputs,
                       "model": "reported-model", "metadata": {"source": "http_response"}},
    }


def complete_evaluation():
    run = make_run(1)
    run["status"] = "completed"
    row = success(0)
    row["generation"]["model"] = run["config"]["model"]
    row["generation"]["metadata"] = {"fixture": False, "requested_revision": "rev-1",
                                       "resolved_revision": "resolved-hash-1"}
    return run, [row]


def measured_evaluation():
    run, rows = complete_evaluation()
    rows[0]["generation"]["output_tokens"] = 20
    run["attempts"] = [{"id": "attempt-1", "started_at": "2026-11-06T12:00:01Z",
                        "elapsed_s": 4.0, "status": "completed", "initial_pending": 1}]
    return run, rows


class ParsedHTML(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.tags = []
        self.attributes = []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.reporting = reporting

    def test_outcomes_pair_by_id_and_account_for_all_pending_and_failed_samples(self):
        left = [success(0), success(1, passed=False), success(2), success(3)]
        right = [success(1), success(0, passed=False), success(4, passed=None),
                 {"sample_id": "3", "status": "error", "score": {"passed": True}}]
        summary = {"dataset_sha256": "demo", "total": 6}
        transitions = reporting.outcome_transitions(summary, left, summary, right)
        self.assertEqual({(t["left"], t["right"]): t["samples"] for t in transitions}, {
            ("correct", "incorrect"): 1, ("incorrect", "correct"): 1,
            ("correct", "pending"): 1, ("correct", "error"): 1,
            ("pending", "unscored"): 1, ("pending", "pending"): 1,
        })
        with self.assertRaises(ValueError):
            reporting.outcome_transitions(summary, left, dict(summary, dataset_sha256="other"), right)

    def test_failed_and_pending_samples_remain_in_accuracy_denominator(self):
        run = make_run()
        results = [success(0), success(1, passed=False),
                   {"sample_id": "2", "status": "error", "error_code": "timeout",
                    "score": {"passed": True}, "generation": None}]
        summary = self.reporting.summarize(run, results)
        self.assertEqual({key: summary[key] for key in
                          ("total", "completed", "succeeded", "errors", "pending", "correct")},
                         {"total": 4, "completed": 3, "succeeded": 2, "errors": 1, "pending": 1, "correct": 1})
        self.assertEqual(summary["accuracy_all_samples"], 0.25)
        self.assertEqual(summary["error_codes"], {"timeout": 1})

    def test_only_boolean_true_passes_score(self):
        rows = [success(0, passed="true"), success(1, passed=1), success(2, passed=None)]
        self.assertEqual(self.reporting.summarize(make_run(3), rows)["correct"], 0)

    def test_empty_run_has_no_fabricated_accuracy_or_latency(self):
        summary = self.reporting.summarize(make_run(0), [])
        self.assertIsNone(summary["accuracy_all_samples"])
        self.assertIsNone(summary["latency_s"]["p50"])
        self.assertIsNone(summary["ttft_s"]["p95"])
        self.assertIsNone(summary["tokens"]["output"]["total"])

    def test_quantiles_use_only_finite_nonnegative_measurements(self):
        rows = [success(0, elapsed=1, ttft=0), success(1, elapsed=3, ttft=1),
                success(2, elapsed=None, ttft=None), success(3, elapsed=math.nan, ttft=-1),
                success(4, elapsed=math.inf, ttft=True)]
        summary = self.reporting.summarize(make_run(5), rows)
        self.assertEqual(summary["latency_s"],
                         {"p50": 2.0, "p95": 2.9, "measured_samples": 2, "missing_samples": 3})
        self.assertEqual(summary["ttft_s"],
                         {"p50": 0.5, "p95": 0.95, "measured_samples": 2, "missing_samples": 3})
        self.assertIsNone(summary["overall_throughput_tokens_per_s"])

    def test_missing_tokens_do_not_become_zero_or_complete_totals(self):
        rows = [success(0, inputs=10, outputs=0), success(1, inputs=None, outputs=None)]
        summary = self.reporting.summarize(make_run(2), rows)
        self.assertEqual(summary["tokens"]["input"],
                         {"total": None, "known_total": 10, "measured_samples": 1, "missing_samples": 1})
        self.assertEqual(summary["tokens"]["output"]["known_total"], 0)
        self.assertIsNone(summary["tokens"]["output"]["total"])

    def test_token_totals_preserve_zero_and_reject_invalid_measurements(self):
        summary = self.reporting.summarize(make_run(2),
                                          [success(0, inputs=0, outputs=2), success(1, inputs=3, outputs=4)])
        self.assertEqual(summary["tokens"]["input"]["total"], 3)
        self.assertEqual(summary["tokens"]["output"]["total"], 6)
        for invalid in (True, -1, 1.5, "5"):
            with self.subTest(invalid=invalid):
                summary = self.reporting.summarize(make_run(1), [success(0, inputs=invalid)])
                self.assertIsNone(summary["tokens"]["input"]["total"])

    def test_provenance_is_frozen_and_fixture_is_not_a_quality_claim(self):
        run = make_run(1, backend="fixture", model="fixture-v1")
        rows = [success(0)]
        summary = self.reporting.summarize(run, rows)
        self.assertTrue(summary["fixture_mode"])
        self.assertFalse(summary["evaluation_complete"])
        self.assertIn("非模型质量成绩", summary["notice"])
        self.assertEqual(summary["dataset_sha256"], "abc123")
        self.assertEqual(summary["model"]["revision"], "rev-1")
        self.assertEqual(summary["model"]["reported"], ["reported-model"])
        self.assertEqual(summary["provenance"]["generation_metadata"],
                         [{"sample_id": "0", "metadata": {"source": "http_response"}}])
        run["config"]["revision"] = "changed"
        run["samples"][0]["prompt"] = "changed"
        rows[0]["generation"]["metadata"]["source"] = "changed"
        self.assertEqual(summary["config"]["revision"], "rev-1")
        self.assertEqual(summary["samples"][0]["prompt"], "问题 0")
        self.assertEqual(summary["provenance"]["generation_metadata"][0]["metadata"]["source"], "http_response")

    def test_duplicate_unknown_or_invalid_results_are_rejected(self):
        for rows in ([success(0), success(0)], [success(99)],
                     [{"sample_id": "0", "status": "running"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.reporting.summarize(make_run(1), rows)
        run = make_run(2)
        run["samples"][1]["id"] = "0"
        with self.assertRaises(ValueError):
            self.reporting.summarize(run, [])

    def test_complete_evaluation_is_not_a_model_reliability_claim(self):
        run, rows = complete_evaluation()
        summary = self.reporting.summarize(run, rows)
        self.assertNotIn("quality_claim_valid", summary)
        self.assertTrue(summary["evaluation_complete"])
        self.assertEqual(summary["evaluation_blockers"], [])
        self.assertIn("不代表模型可靠性", summary["evidence_notice"])
        self.assertIn("未独立核验", summary["evidence_notice"])

    def test_failed_pending_empty_or_nonterminal_runs_have_incomplete_evidence(self):
        run, rows = complete_evaluation()
        error = {"sample_id": "0", "status": "error", "error_code": "model_identity_mismatch",
                 "score": {"passed": False}, "generation": None}
        empty = copy.deepcopy(run)
        empty["samples"] = []
        running = copy.deepcopy(run)
        running["status"] = "running"
        for current_run, current_rows in ((run, [error]), (run, []), (empty, []), (running, rows)):
            with self.subTest(status=current_run["status"], rows=current_rows):
                summary = self.reporting.summarize(current_run, current_rows)
                self.assertFalse(summary["evaluation_complete"])
                self.assertTrue(summary["evaluation_blockers"])

    def test_generation_evidence_requires_real_source_consistent_identity_and_output(self):
        variants = [None, {}, {"metadata": {}}, {"metadata": {"fixture": True}},
                    {"model": "other-model"}, {"model": "unknown"}, {"text": "different-output"},
                    {"elapsed_s": None}, {"metadata": {"fixture": False, "model_identity_verified": False}}]
        for change in variants:
            with self.subTest(change=change):
                run, rows = complete_evaluation()
                if change is None or change == {}:
                    rows[0]["generation"] = change
                else:
                    rows[0]["generation"].update(change)
                summary = self.reporting.summarize(run, rows)
                self.assertFalse(summary["evaluation_complete"])
                self.assertTrue(summary["evaluation_blockers"])

    def test_missing_or_invalid_score_prevents_complete_evaluation(self):
        for score in (None, {}, {"passed": 1}, {"passed": "true"}):
            with self.subTest(score=score):
                run, rows = complete_evaluation()
                rows[0]["score"] = score
                self.assertFalse(self.reporting.summarize(run, rows)["evaluation_complete"])

    def test_wrong_answer_does_not_make_complete_evaluation_incomplete(self):
        run, rows = complete_evaluation()
        rows[0]["score"] = {"passed": False, "reason": "mismatch"}
        summary = self.reporting.summarize(run, rows)
        self.assertTrue(summary["evaluation_complete"])
        self.assertEqual(summary["accuracy_all_samples"], 0)

    def test_failed_run_is_not_approved_for_same_condition_performance_comparison(self):
        run, _ = complete_evaluation()
        rows = [{"sample_id": "0", "status": "error", "error_code": "timeout", "generation": None}]
        summary = self.reporting.summarize(run, rows)
        self.assertFalse(self.reporting.compare_summaries(summary, summary)["comparable"])

    def test_overall_throughput_uses_attempt_walltime_instead_of_request_durations(self):
        run, rows = measured_evaluation()
        summary = self.reporting.summarize(run, rows)
        self.assertEqual(summary["overall_throughput_tokens_per_s"], 5.0)
        self.assertEqual(summary["overall_walltime_s"], 4.0)
        self.assertIsNone(summary["throughput_unavailable_reason"])
        self.assertIn("end_to_end", summary["throughput_scope"])
        self.assertIn("模型加载", summary["throughput_scope_note"])
        self.assertIn("非稳态服务吞吐", summary["throughput_scope_note"])
        run["attempts"][0]["elapsed_s"] = 999
        self.assertEqual(summary["attempts"][0]["elapsed_s"], 4.0)

    def test_throughput_is_unknown_without_a_single_complete_attempt(self):
        for field, value, reason in (("status", "running", "未完成"),
                                     ("initial_pending", 0, "完整"),
                                     ("initial_pending", True, "完整"),
                                     ("elapsed_s", None, "墙钟"), ("elapsed_s", 0, "墙钟"),
                                     ("elapsed_s", -1, "墙钟"), ("elapsed_s", math.inf, "墙钟"),
                                     ("elapsed_s", math.nan, "墙钟"), ("elapsed_s", True, "墙钟"),
                                     ("elapsed_s", "4", "墙钟")):
            with self.subTest(field=field, value=value):
                run, rows = measured_evaluation()
                run["attempts"][0][field] = value
                summary = self.reporting.summarize(run, rows)
                self.assertIsNone(summary["overall_throughput_tokens_per_s"])
                self.assertIn(reason, summary["throughput_unavailable_reason"])
        for count in (0, 2):
            with self.subTest(attempt_count=count):
                run, rows = measured_evaluation()
                run["attempts"] *= count
                summary = self.reporting.summarize(run, rows)
                self.assertIsNone(summary["overall_throughput_tokens_per_s"])
                self.assertIsNone(summary["overall_walltime_s"])
                self.assertTrue(summary["throughput_unavailable_reason"])

    def test_throughput_rejects_fixture_failed_pending_or_incomplete_usage_runs(self):
        for condition, reason in (("fixture", "fixture"), ("running", "未完成"),
                                  ("error", "执行失败"), ("pending", "待执行"),
                                  ("tokens", "token")):
            with self.subTest(condition=condition):
                run, rows = measured_evaluation()
                if condition == "fixture":
                    run["config"]["backend"] = "fixture"
                elif condition == "running":
                    run["status"] = "running"
                elif condition == "error":
                    rows[0]["status"] = "error"
                elif condition == "pending":
                    rows = []
                else:
                    rows[0]["generation"]["output_tokens"] = None
                summary = self.reporting.summarize(run, rows)
                self.assertIsNone(summary["overall_throughput_tokens_per_s"])
                self.assertIn(reason, summary["throughput_unavailable_reason"])

    def test_zero_observed_output_tokens_give_zero_throughput(self):
        run, rows = measured_evaluation()
        rows[0]["generation"]["output_tokens"] = 0
        summary = self.reporting.summarize(run, rows)
        self.assertEqual(summary["overall_throughput_tokens_per_s"], 0.0)
        self.assertIsNone(summary["throughput_unavailable_reason"])

    def test_html_displays_measured_walltime_and_end_to_end_scope(self):
        run, rows = measured_evaluation()
        summary = self.reporting.summarize(run, rows)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.html"
            self.reporting.write_report(summary, rows, target)
            document = target.read_text(encoding="utf-8")
        self.assertIn("5 tokens/s", document)
        self.assertIn("4 s", document)
        self.assertIn("attempt-1", document)
        self.assertIn("非稳态服务吞吐", document)
        self.assertIn("不同后端", document)

    def test_json_report_roundtrips_full_summary_and_results(self):
        rows = [success(0)]
        summary = self.reporting.summarize(make_run(2), rows)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "nested" / "report.json"
            self.assertEqual(self.reporting.write_report(summary, rows, target), target)
            report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"], summary)
        self.assertEqual(report["results"], rows)

    def test_concurrent_writers_keep_previous_report_until_atomic_replacement(self):
        run, rows = complete_evaluation()
        summary = self.reporting.summarize(run, rows)
        other_rows = copy.deepcopy(rows)
        other_rows[0]["output"] = "另一个完整结果"
        barrier = threading.Barrier(2, timeout=5)
        observations = []
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.json"
            target.write_text('{"previous": true}', encoding="utf-8")

            def observe_replace(source, destination):
                source, destination = Path(source), Path(destination)
                observations.append((source, destination,
                                     json.loads(target.read_text(encoding="utf-8")),
                                     json.loads(source.read_text(encoding="utf-8"))))
                barrier.wait()
                return real_replace(source, destination)

            with patch("os.replace", side_effect=observe_replace):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [executor.submit(self.reporting.write_report, summary, result, target)
                               for result in (rows, other_rows)]
                    successful_writes = 0
                    for future in futures:
                        try:
                            self.assertEqual(future.result(), target)
                            successful_writes += 1
                        except PermissionError:
                            # Windows may reject one overlapping replacement;
                            # it must still preserve a complete file and clean up.
                            if os.name != "nt":
                                raise
            self.assertGreaterEqual(successful_writes, 1)
            self.assertEqual(len(observations), 2)
            self.assertEqual(len({row[0] for row in observations}), 2)
            for source, destination, previous, next_report in observations:
                self.assertEqual(source.parent.resolve(), target.parent.resolve())
                self.assertNotEqual(source, destination)
                self.assertEqual(previous, {"previous": True})
                self.assertIn(next_report["results"], (rows, other_rows))
            self.assertIn(json.loads(target.read_text(encoding="utf-8"))["results"], (rows, other_rows))
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_atomic_replace_failure_preserves_report_and_cleans_temporary_file(self):
        run, rows = complete_evaluation()
        summary = self.reporting.summarize(run, rows)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.html"
            target.write_text("previous complete report", encoding="utf-8")
            with patch("os.replace", side_effect=PermissionError("replace unavailable")):
                with self.assertRaises(PermissionError):
                    self.reporting.write_report(summary, rows, target)
            self.assertEqual(target.read_text(encoding="utf-8"), "previous complete report")
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_public_html_renderer_returns_escaped_self_contained_document(self):
        run, rows = complete_evaluation()
        rows[0]["output"] = '<script>alert("x")</script>'
        document = self.reporting.render_html(self.reporting.summarize(run, rows), rows)
        self.assertIn('<html lang="zh-CN">', document)
        self.assertIn("&lt;script&gt;", document)
        self.assertNotIn("script", ParsedHTML(document).tags)

    def test_json_report_represents_nonfinite_measurements_as_null(self):
        rows = [success(0, elapsed=math.nan, ttft=math.inf)]
        summary = self.reporting.summarize(make_run(1), rows)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.json"
            self.reporting.write_report(summary, rows, target)
            report = json.loads(target.read_text(encoding="utf-8"))
        self.assertIsNone(report["results"][0]["generation"]["elapsed_s"])
        self.assertIsNone(report["results"][0]["generation"]["ttft_s"])
        self.assertIsNone(report["summary"]["latency_s"]["p50"])
        self.assertTrue(math.isnan(rows[0]["generation"]["elapsed_s"]))

    def test_missing_generation_and_error_measurements_are_not_fabricated(self):
        missing = success(0)
        missing["generation"] = None
        error = success(1, elapsed=99, inputs=1000, outputs=1000)
        error["status"] = "error"
        summary = self.reporting.summarize(make_run(3), [missing, error])
        self.assertEqual(summary["latency_s"]["measured_samples"], 0)
        self.assertEqual(summary["latency_s"]["missing_samples"], 1)
        self.assertIsNone(summary["tokens"]["input"]["total"])
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["pending"], 1)

    def test_html_escapes_untrusted_strings_in_every_report_section(self):
        attack = '<script>alert("x")</script><img src=x onerror="alert(1)"> & 危险'
        run = make_run(2, model=attack, revision=attack)
        run["id"] = run["status"] = run["created_at"] = run["dataset_sha256"] = attack
        run["attempts"] = [{"id": attack, "started_at": attack, "status": attack,
                            "initial_pending": attack, "elapsed_s": attack}]
        run["samples"][0].update(id=attack, prompt=attack, expected={"danger": attack}, scorer=attack)
        row = success(0)
        row.update(sample_id=attack, output=attack, error_code=attack)
        row["score"]["reason"] = attack
        row["generation"].update(text=attack, model=attack, metadata={"danger": attack})
        summary = self.reporting.summarize(run, [row])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.html"
            self.reporting.write_report(summary, [row], target)
            document = target.read_text(encoding="utf-8")
        parsed = ParsedHTML(document)
        self.assertNotIn("script", parsed.tags)
        self.assertNotIn("img", parsed.tags)
        self.assertNotIn(attack, document)
        self.assertFalse(any(key.lower().startswith("on") or key in ("src", "href")
                             for key, _ in parsed.attributes))
        self.assertIn("details", parsed.tags)
        self.assertIn("&lt;script&gt;", document)
        self.assertIn("待执行", document)
        self.assertIn("问题 1", document)
        self.assertIn("未知", document)

    def test_html_fixture_notice_and_config_are_visible_without_javascript(self):
        summary = self.reporting.summarize(make_run(1, backend="fixture"), [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.HTML"
            self.reporting.write_report(summary, [], path)
            document = path.read_text(encoding="utf-8")
        self.assertIn("非模型质量成绩", document)
        self.assertIn("abc123", document)
        self.assertIn("rev-1", document)
        self.assertIn('lang="zh-CN"', document)

    def test_unknown_output_extension_does_not_write_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.txt"
            with self.assertRaises(ValueError):
                self.reporting.write_report(self.reporting.summarize(make_run(0), []), [], target)
            self.assertFalse(target.exists())

    def test_comparison_rejects_changed_dataset_revision_or_generation_parameters(self):
        left = self.reporting.summarize(make_run(1), [success(0)])
        for field, value in (("dataset_sha256", "different"), ("revision", "rev-2"),
                             ("temperature", 1), ("max_new_tokens", 128), ("concurrency", 4)):
            with self.subTest(field=field):
                run = make_run(1)
                if field == "dataset_sha256":
                    run[field] = value
                else:
                    run["config"][field] = value
                right = self.reporting.summarize(run, [success(0)])
                comparison = self.reporting.compare_summaries(left, right)
                self.assertFalse(comparison["comparable"])
                self.assertTrue(comparison["differences"])
                self.assertIn("不可作同条件性能结论", comparison["notice"])

    def test_comparison_never_approves_fixture_or_unknown_revision(self):
        for config in ({"backend": "fixture"}, {"revision": None}):
            with self.subTest(config=config):
                summary = self.reporting.summarize(make_run(1, **config), [success(0)])
                self.assertFalse(self.reporting.compare_summaries(summary, summary)["comparable"])

    def test_matching_requested_branch_with_different_resolved_revisions_is_not_comparable(self):
        run, rows = complete_evaluation()
        run["config"]["revision"] = "main"
        rows[0]["generation"]["metadata"]["requested_revision"] = "main"
        left = self.reporting.summarize(run, rows)
        rows[0]["generation"]["metadata"]["resolved_revision"] = "resolved-hash-2"
        right = self.reporting.summarize(run, rows)
        result = self.reporting.compare_summaries(left, right)
        self.assertFalse(result["comparable"])
        self.assertIn("model.resolved_revisions", [item["field"] for item in result["differences"]])
        self.assertIn("不可作同条件性能结论", result["notice"])

    def test_missing_actual_revision_cannot_be_replaced_by_requested_revision(self):
        run, rows = complete_evaluation()
        known = self.reporting.summarize(run, rows)
        for missing in (None, "", " "):
            with self.subTest(missing=missing):
                rows[0]["generation"]["metadata"]["resolved_revision"] = missing
                unknown = self.reporting.summarize(run, rows)
                for left, right in ((known, unknown), (unknown, unknown)):
                    result = self.reporting.compare_summaries(left, right)
                    self.assertFalse(result["comparable"])
                    self.assertIn("实际 revision", result["notice"])

    def test_mixed_or_partly_missing_actual_revisions_are_not_comparable(self):
        run, rows = complete_evaluation()
        run["samples"].append({**run["samples"][0], "id": "1"})
        rows.append(copy.deepcopy(rows[0]))
        rows[1]["sample_id"] = "1"
        for revision in (None, "resolved-hash-2"):
            with self.subTest(revision=revision):
                rows[1]["generation"]["metadata"]["resolved_revision"] = revision
                summary = self.reporting.summarize(run, rows)
                result = self.reporting.compare_summaries(summary, summary)
                self.assertFalse(result["comparable"])
                self.assertIn("实际 revision", result["notice"])

    def test_matching_conditions_are_reported_without_claiming_significance(self):
        run, rows = complete_evaluation()
        summary = self.reporting.summarize(run, rows)
        result = self.reporting.compare_summaries(summary, copy.deepcopy(summary))
        self.assertTrue(result["comparable"])
        self.assertEqual(result["differences"], [])
        self.assertIn("统计显著", result["notice"])


if __name__ == "__main__":
    unittest.main()
