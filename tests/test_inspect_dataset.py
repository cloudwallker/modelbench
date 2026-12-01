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
