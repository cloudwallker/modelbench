"""Synthetic data only: parsing, semantic scoring and durable snapshots."""
import importlib
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from modelbench.models import Sample


class ModuleCase(unittest.TestCase):
    def module(self, name):
        self.assertIsNotNone(importlib.util.find_spec(f"modelbench.{name}"),
                             f"The {name} feature has not been implemented")
        return importlib.import_module(f"modelbench.{name}")


class DatasetTests(ModuleCase):
    def setUp(self):
        self.data = self.module("datasets")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "synthetic.jsonl"

    def load(self, raw):
        self.path.write_text(raw, encoding="utf-8")
        return self.data.load_dataset(self.path)

    def test_reads_utf8_and_default_scorer(self):
        records = self.load('{"id":"1","prompt":"合成问题","expected":"合成答案"}\n')
        self.assertEqual(records, [Sample("1", "合成问题", "合成答案")])

    def test_unicode_line_separators_inside_strings_do_not_split_records(self):
        raw = json.dumps({"id":"x", "prompt":"a\u2028b\u2029c", "expected":"a"}, ensure_ascii=False)
        self.assertEqual(self.load(raw)[0].prompt, "a\u2028b\u2029c")

    def test_rejects_duplicate_ids(self):
        row = '{"id":"same","prompt":"p","expected":"a"}\n'
        with self.assertRaises(ValueError):
            self.load(row + row)

    def test_rejects_malformed_or_unknown_fields(self):
        for raw in ('{', '[]', '{"id":"x","prompt":"p","expected":"a","extra":1}',
                    '{"id":"x","prompt":"p"}', '', '\n \n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.load(raw)

    def test_rejects_duplicate_keys_and_nonfinite_numbers(self):
        for expected in ('NaN', 'Infinity', '-Infinity', '1e999',
                         '{"x":1,"x":2}', '{"nested":[NaN]}'):
            raw = '{"id":"x","prompt":"p","scorer":"json","expected":' + expected + '}'
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                self.load(raw)

    def test_rejects_more_than_ten_mib(self):
        self.path.write_bytes(b" " * (10 * 1024 * 1024 + 1))
        with self.assertRaises(ValueError):
            self.data.load_dataset(self.path)

    def test_accepts_ten_thousand_but_rejects_next_sample(self):
        raw = ''.join(json.dumps({"id":str(i), "prompt":"p", "expected":"a"}) + '\n'
                      for i in range(10000))
        self.assertEqual(len(self.load(raw)), 10000)
        with self.assertRaises(ValueError):
            self.load(raw + '{"id":"10000","prompt":"p","expected":"a"}\n')

    def test_digest_ignores_object_key_order_but_binds_sample_order_and_content(self):
        first = [Sample("x", "p", {"b":2,"a":1}, "json"), Sample("y", "q", "a")]
        same = [Sample("x", "p", {"a":1,"b":2}, "json"), Sample("y", "q", "a")]
        digest = self.data.dataset_digest(first)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(digest, self.data.dataset_digest(same))
        self.assertNotEqual(digest, self.data.dataset_digest(list(reversed(first))))
        self.assertNotEqual(digest, self.data.dataset_digest([Sample("x", "different", "a")]))


class ScoringTests(ModuleCase):
    def setUp(self):
        self.score = self.module("scoring").score

    def test_exact_trims_but_does_not_ignore_case_or_internal_whitespace(self):
        sample = Sample("x", "p", "Answer A\n")
        self.assertTrue(self.score(sample, "  Answer A\n")["passed"])
        self.assertFalse(self.score(sample, "answer A")["passed"])
        self.assertFalse(self.score(sample, "Answer  A")["passed"])

    def test_json_compares_values_instead_of_only_valid_format(self):
        sample = Sample("x", "p", {"a":[1, 2], "b":True}, "json")
        self.assertTrue(self.score(sample, '{"b":true,"a":[1,2]}')["passed"])
        self.assertFalse(self.score(sample, '{"b":true,"a":[2,1]}')["passed"])
        self.assertFalse(self.score(sample, '{"b":1,"a":[1,2]}')["passed"])

    def test_json_rejects_duplicates_nonfinite_and_extra_content(self):
        sample = Sample("x", "p", {"a":1}, "json")
        for output in ('{"a":0,"a":1}', '{"a":NaN}', '{"a":1e999}',
                       '{"a":1} trailing', '```json\n{"a":1}\n```'):
            with self.subTest(output=output):
                result = self.score(sample, output)
                self.assertIs(result["passed"], False)
                self.assertTrue(result["reason"])

    def test_json_string_expected_is_a_value_not_a_second_encoded_document(self):
        sample = Sample("x", "p", '{"a":1}', "json")
        self.assertFalse(self.score(sample, '{"a":1}')["passed"])
        self.assertTrue(self.score(sample, '"{\\"a\\":1}"')["passed"])

    def test_invalid_output_is_a_failed_score(self):
        self.assertFalse(self.score(Sample("x", "p", "a"), None)["passed"])


class StoreTests(ModuleCase):
    def setUp(self):
        self.data = self.module("datasets")
        self.Store = self.module("storage").Store
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "nested" / "runs.sqlite3"
        self.store = self.Store(self.path)
        self.samples = [Sample("b", "p", {"a":[1]}, "json"), Sample("a", "q", "answer")]
        self.sample_dicts = [s.to_dict() for s in self.samples]
        self.config = {"backend":"fixture", "options":{"seed":1}}
        self.digest = self.data.dataset_digest(self.samples)
        self.run_id = self.store.create_run(self.config, self.digest, self.sample_dicts)

    def result(self, sample_id, output="ok"):
        return {"sample_id":sample_id, "status":"success", "output":output,
                "error_code":None, "score":{"passed":True,"reason":"match"}, "generation":None}

    def test_list_filters_before_limiting(self):
        self.store.set_status(self.run_id, "failed")
        newer = self.store.create_run(self.config, self.digest, self.sample_dicts)
        self.assertEqual(self.store.list_runs(1, "failed")[0]["id"], self.run_id)
        self.assertEqual(self.store.list_runs(1, "pending")[0]["id"], newer)
        self.assertEqual(self.store.list_runs(1, "completed"), [])
        with self.assertRaises(ValueError):
            self.store.list_runs(status="unknown")

    def test_compact_list_reports_progress_without_loading_run_payloads(self):
        from unittest.mock import patch
        self.store.set_status(self.run_id, "interrupted")
        self.store.save_result(self.run_id, "b", self.result("b"))
        self.store.create_run(self.config, self.digest, self.sample_dicts)
        with patch.object(self.store, "_run_record", side_effect=AssertionError):
            row, = self.store.list_runs(1, "interrupted", compact=True)
        self.assertEqual(row, {
            "id": self.run_id, "dataset_sha256": self.digest, "status": "interrupted",
            "created_at": self.store.get_run(self.run_id)["created_at"],
            "sample_count": 2, "result_count": 1, "pending": 1,
        })
        with self.assertRaises(ValueError):
            self.store.list_runs(limit=2**63)

    def test_dataset_digest_filter_applies_before_limit_with_other_filters(self):
        other = Sample("other", "new prompt", "answer")
        self.store.create_run(self.config, self.data.dataset_digest([other]), [other.to_dict()])
        row, = self.store.list_runs(1, "pending", dataset_sha256=self.digest.upper(),
                                    compact=True, pending_only=True)
        self.assertEqual(row["id"], self.run_id)
        self.assertEqual(self.store.list_runs(dataset_sha256="0" * 64), [])
        for bad in ("", self.digest[:-1], "X" * 64, 3):
            with self.assertRaises(ValueError):
                self.store.list_runs(dataset_sha256=bad)

    def test_pending_only_filters_by_committed_samples_before_limit(self):
        import io
        from contextlib import redirect_stdout
        self.store.set_status(self.run_id, "interrupted")
        self.store.save_result(self.run_id, "b", self.result("b"))
        newer = self.store.create_run(self.config, self.digest, self.sample_dicts)
        for sample in ("b", "a"):
            self.store.save_result(newer, sample, self.result(sample))
        self.assertEqual(self.store.list_runs(status="pending", pending_only=True), [])
        self.assertEqual(self.store.list_runs(limit=1, pending_only=True)[0]["id"], self.run_id)
        output = io.StringIO()
        with redirect_stdout(output):
            code = self.module("cli").main(["--db", str(self.path), "list", "--compact",
                                            "--pending-only", "--status", "interrupted", "--limit", "1"])
        self.assertEqual(code, 0)
        row, = json.loads(output.getvalue())
        self.assertEqual((row["id"], row["pending"]), (self.run_id, 1))
        self.store.save_result(self.run_id, "a", self.result("a"))
        self.assertEqual(self.store.list_runs(compact=True, pending_only=True), [])
        self.assertEqual(len(self.store.list_runs()), 2)

    def test_compact_cli(self):
        import io
        from contextlib import redirect_stdout
        cli = self.module("cli")
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = cli.main(["--db", str(self.path), "list", "--compact", "--status", "pending"])
        self.assertEqual(exit_code, 0)
        row, = json.loads(output.getvalue())
        self.assertEqual(row["pending"], 2)
        self.assertNotIn("samples", row)
        self.assertNotIn("config", row)

    def test_run_freezes_inputs_and_reopens_with_same_snapshot(self):
        self.config["options"]["seed"] = 999
        self.sample_dicts[0]["expected"]["a"].append(2)
        self.store.close()
        loaded = self.Store(self.path).get_run(self.run_id)
        self.assertRegex(self.run_id, r"^[0-9a-f]{32}$")
        self.assertEqual(loaded["config"]["options"]["seed"], 1)
        self.assertEqual(loaded["samples"][0]["expected"], {"a":[1]})
        self.assertEqual(loaded["dataset_sha256"], self.digest)
        self.assertEqual(loaded["status"], "pending")
        self.assertTrue(loaded["created_at"])
        loaded["samples"][0]["expected"]["a"].append(3)
        self.assertEqual(self.store.get_run(self.run_id)["samples"][0]["expected"], {"a":[1]})

    def test_results_are_insert_once_and_in_original_sample_order(self):
        self.assertTrue(self.store.save_result(self.run_id, "a", self.result("a")))
        self.assertTrue(self.store.save_result(self.run_id, "b", self.result("b")))
        self.assertFalse(self.store.save_result(self.run_id, "a", self.result("a", "overwrite")))
        rows = self.Store(self.path).results(self.run_id)
        self.assertEqual([r["sample_id"] for r in rows], ["b", "a"])
        self.assertEqual(rows[1]["output"], "ok")

    def test_threaded_duplicate_result_has_exactly_one_winner(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            inserted = list(pool.map(lambda i: self.store.save_result(
                self.run_id, "b", self.result("b", str(i))), range(24)))
        self.assertEqual(sum(inserted), 1)
        self.assertEqual(len(self.store.results(self.run_id)), 1)

    def test_rejects_result_for_unknown_sample_or_mismatched_sample_id(self):
        with self.assertRaises(ValueError):
            self.store.save_result(self.run_id, "foreign", self.result("foreign"))
        with self.assertRaises(ValueError):
            self.store.save_result(self.run_id, "a", self.result("b"))
        self.assertEqual(self.store.results(self.run_id), [])

    def test_missing_runs_raise_key_error(self):
        for action in (lambda: self.store.get_run("missing"),
                       lambda: self.store.results("missing"),
                       lambda: self.store.set_status("missing", "failed"),
                       lambda: self.store.save_result("missing", "a", self.result("a"))):
            with self.assertRaises(KeyError):
                action()

    def test_status_and_listing_are_persistent(self):
        self.store.set_status(self.run_id, "completed")
        self.assertEqual(self.Store(self.path).get_run(self.run_id)["status"], "completed")
        rows = self.store.list_runs(limit=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], self.run_id)
        with self.assertRaises(ValueError):
            self.store.set_status(self.run_id, "invented")
        with self.assertRaises(ValueError):
            self.store.list_runs(limit=0)

    def test_rejects_changed_dataset_digest_or_duplicate_samples(self):
        with self.assertRaises(ValueError):
            self.store.create_run(self.config, "0" * 64, self.sample_dicts)
        repeated = self.sample_dicts + [self.sample_dicts[0]]
        with self.assertRaises(ValueError):
            self.store.create_run(self.config, self.digest, repeated)

    def test_rejects_newer_schema_instead_of_changing_it(self):
        self.store.close()
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("PRAGMA user_version = 999")
        with self.assertRaises(ValueError):
            self.Store(self.path)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 999)

    def test_rejects_unrelated_database_without_adding_tables(self):
        unrelated = Path(self.tmp.name) / "unrelated.sqlite3"
        with closing(sqlite3.connect(unrelated)) as conn:
            conn.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        with self.assertRaises(ValueError):
            self.Store(unrelated)
        with closing(sqlite3.connect(unrelated)) as conn:
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            self.assertEqual(tables, [("unrelated",)])

    def test_attempt_records_are_persistent_and_separate_from_run_status(self):
        self.assertEqual(self.store.get_run(self.run_id).get("attempts"), [])
        first = self.store.start_attempt(self.run_id, 2)
        active = self.Store(self.path).get_run(self.run_id)["attempts"][0]
        self.assertIs(type(first), int)
        self.assertEqual(active["id"], first)
        self.assertEqual(active["initial_pending"], 2)
        self.assertEqual(active["status"], "running")
        self.assertIsNone(active["elapsed_s"])
        self.assertTrue(active["started_at"].endswith("+00:00"))
        self.store.finish_attempt(first, 2.5, "interrupted")
        second = self.store.start_attempt(self.run_id, 1)
        self.store.finish_attempt(second, 0.0, "completed")
        run = self.Store(self.path).get_run(self.run_id)
        self.assertEqual(run["status"], "pending")
        self.assertEqual([a["id"] for a in run["attempts"]], [first, second])
        self.assertEqual([a["elapsed_s"] for a in run["attempts"]], [2.5, 0.0])
        self.assertEqual([a["status"] for a in run["attempts"]], ["interrupted", "completed"])

    def test_attempt_rejects_invalid_elapsed_or_status_without_finishing(self):
        self.assertTrue(callable(getattr(self.store, "start_attempt", None)))
        attempt = self.store.start_attempt(self.run_id, 2)
        for elapsed in (float("nan"), float("inf"), float("-inf"), -1, True, "1", 10**400):
            with self.subTest(elapsed=type(elapsed).__name__), self.assertRaises(ValueError):
                self.store.finish_attempt(attempt, elapsed, "completed")
        for status in ("running", "pending", "invented", None, []):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.store.finish_attempt(attempt, 1, status)
        record = self.store.get_run(self.run_id)["attempts"][0]
        self.assertEqual(record["status"], "running")
        self.assertIsNone(record["elapsed_s"])

    def test_attempt_cannot_be_finished_twice(self):
        self.assertTrue(callable(getattr(self.store, "start_attempt", None)))
        attempt = self.store.start_attempt(self.run_id, 2)
        self.store.finish_attempt(attempt, 1.25, "failed")
        with self.assertRaises(ValueError):
            self.store.finish_attempt(attempt, 9, "completed")
        record = self.store.get_run(self.run_id)["attempts"][0]
        self.assertEqual((record["elapsed_s"], record["status"]), (1.25, "failed"))

    def test_attempt_rejects_missing_identity_and_invalid_pending_count(self):
        self.assertTrue(callable(getattr(self.store, "start_attempt", None)))
        with self.assertRaises(KeyError):
            self.store.start_attempt("missing", 1)
        with self.assertRaises(KeyError):
            self.store.finish_attempt(987654, 1, "completed")
        for count in (-1, True, 1.5, "1", None, 10001):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.store.start_attempt(self.run_id, count)
        self.assertEqual(self.store.get_run(self.run_id)["attempts"], [])

    def test_attempt_table_is_added_to_existing_version_one_database(self):
        self.store.save_result(self.run_id, "b", self.result("b"))
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("DROP TABLE IF EXISTS attempts")
            conn.commit()
        reopened = self.Store(self.path)
        run = reopened.get_run(self.run_id)
        self.assertEqual(run.get("attempts"), [])
        self.assertEqual(run["dataset_sha256"], self.digest)
        self.assertEqual(len(reopened.results(self.run_id)), 1)
        attempt = reopened.start_attempt(self.run_id, 1)
        reopened.finish_attempt(attempt, 1.5, "completed")
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
