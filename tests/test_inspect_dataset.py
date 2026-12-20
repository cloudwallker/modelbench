import json

from modelbench.cli import main
from modelbench.datasets import dataset_digest, load_dataset


def test_inspect_validates_without_creating_run_database(tmp_path, capsys):
    path = tmp_path / "sample.jsonl"
    database = tmp_path / "run.db"
    path.write_text(json.dumps({"id": "one", "prompt": "fixture", "expected": "yes"}), encoding="utf-8")
    args = ["--db", str(database), "inspect-dataset", str(path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "samples": 1, "sha256": dataset_digest(load_dataset(path)), "scorers": {"exact": 1},
    }
    path.write_text("[]", encoding="utf-8")
    assert main(args) == 2
    assert not database.exists()


def test_run_checks_the_inspected_snapshot_and_uses_it_once(tmp_path, capsys, monkeypatch):
    path = tmp_path / "sample.jsonl"
    path.write_text('{"id":"a","prompt":"Echo: yes","expected":"yes"}', encoding="utf-8")
    assert main(["inspect-dataset", str(path)]) == 0
    digest = json.loads(capsys.readouterr().out)["sha256"]
    # Reformatting keys does not change the canonical dataset.
    path.write_text('{"expected": "yes", "prompt": "Echo: yes", "id": "a"}\n', encoding="utf-8")

    def load_once(source):
        samples = load_dataset(source)
        source.unlink()  # A second read during creation would fail.
        return samples

    monkeypatch.setattr("modelbench.cli.load_dataset", load_once)
    assert main(["--db", str(tmp_path / "run.db"), "run", str(path),
                 "--dataset-sha256", digest.upper()]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset_sha256"] == digest
    assert summary["status"] == "completed"


def test_run_rejects_changed_or_invalid_digest_before_creating_database(tmp_path, capsys):
    path = tmp_path / "sample.jsonl"
    database = tmp_path / "run.db"
    path.write_text('{"id":"a","prompt":"Echo: yes","expected":"yes"}', encoding="utf-8")
    digest = dataset_digest(load_dataset(path))
    path.write_text('{"id":"a","prompt":"Echo: no","expected":"yes"}', encoding="utf-8")
    for supplied in (digest, digest[:12], "", "g" * 64):
        assert main(["--db", str(database), "run", str(path), "--dataset-sha256", supplied]) == 2
        assert json.loads(capsys.readouterr().out)["error"] == "DatasetDigestMismatch"
        assert not database.exists()


def test_transitions_keep_fixture_warning_and_reject_different_datasets(tmp_path, capsys):
    path = tmp_path / "demo.jsonl"
    cli = ["--db", str(tmp_path / "demo.db")]

    def run(prompt):
        path.write_text(json.dumps({"id": "a", "prompt": prompt, "expected": "yes"}), encoding="utf-8")
        assert main(cli + ["run", str(path)]) == 0
        return json.loads(capsys.readouterr().out)["run_id"]

    a = run("Echo: yes")
    b = run("Echo: no")
    assert main(cli + ["compare", a, a, "--transitions"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["transitions"] == [{"left": "correct", "right": "correct", "samples": 1}]
    assert not report["comparable"]
    assert main(cli + ["compare", a, b, "--transitions"]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    assert main(cli + ["compare", a, b]) == 0
    assert "transitions" not in json.loads(capsys.readouterr().out)
