"""Frozen local campaigns. Resume with --resume --out DIR; never provisions GPUs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from modelbench.datasets import canonical_json, load_dataset, dataset_digest, strict_json_loads
from modelbench.models import RunConfig
from modelbench.reporting import write_report
from modelbench.service import Service

CAMPAIGN_LOCK_ID = hashlib.sha256(b"modelbench-campaign-coordinator").hexdigest()[:32]


def write_manifest(path, manifest):
    """Same-directory replacement preserves the last complete checkpoint on failure."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".campaign-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "src/modelbench").glob("*.py")) + [Path(__file__).resolve()]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def environment():
    versions = {}
    for name in ["torch", "transformers", "vllm", "ray", "httpx"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": sys.platform, "versions": versions}


def config_digest(configs, repetitions):
    content = canonical_json({"configs": configs, "repetitions": repetitions})
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def validate_manifest(manifest, samples, service):
    if manifest.get("schema_version") != 2:
        raise ValueError("Campaign has no compatible frozen recovery metadata")
    if manifest.get("dataset_sha256") != dataset_digest(samples):
        raise ValueError("Frozen campaign dataset changed")
    if manifest.get("source_sha256") != source_hashes():
        raise ValueError("Campaign source files changed; start a separate campaign")
    if any(manifest.get(key) != value for key, value in environment().items()):
        raise ValueError("Campaign Python or dependency environment changed")
    values, repeat = manifest.get("configs"), manifest.get("repetitions")
    if not isinstance(values, list) or not values or type(repeat) is not int or not 1 <= repeat <= 10:
        raise ValueError("Invalid frozen campaign configuration")
    if manifest.get("config_sha256") != config_digest(values, repeat):
        raise ValueError("Frozen campaign configuration changed")
    configs = [RunConfig.from_dict(value) for value in values]
    if len({c.concurrency for c in configs}) != len(configs):
        raise ValueError("Duplicate concurrency in frozen campaign")
    seen_ids, seen_slots = set(), set()
    for kind in ("warmups", "runs"):
        if not isinstance(manifest.get(kind), list):
            raise ValueError("Invalid campaign job records")
        for entry in manifest[kind]:
            index, repetition = entry.get("config_index"), entry.get("repetition")
            if (type(index) is not int or not 0 <= index < len(configs)
                    or type(repetition) is not int
                    or (repetition != 0 if kind == "warmups" else not 1 <= repetition <= repeat)):
                raise ValueError("Invalid campaign job identity")
            slot = (kind, index, repetition)
            if slot in seen_slots or entry.get("run_id") in seen_ids:
                raise ValueError("Duplicate campaign job identity")
            seen_slots.add(slot)
            seen_ids.add(entry["run_id"])
            stored = service.store.get_run(entry["run_id"])
            expected = samples[:1] if kind == "warmups" else samples
            if (stored["config"] != values[index] or entry.get("config") != values[index]
                    or stored["dataset_sha256"] != dataset_digest(expected)
                    or stored["samples"] != [sample.to_dict() for sample in expected]):
                raise ValueError("Campaign job does not match its frozen inputs")
    return configs


def run_job(service, manifest, path, config, index, repetition, samples, warmup=False):
    kind = "warmups" if warmup else "runs"
    entry = next((item for item in manifest[kind]
                  if item["config_index"] == index and item["repetition"] == repetition), None)
    if entry is None:
        rid = service.create(config, samples)
        entry = {"run_id": rid, "config_index": index, "config": config.to_dict(),
                 "concurrency": config.concurrency, "repetition": repetition, "status": "pending"}
        manifest[kind].append(entry)
        # No inference starts until its run ID/config/repetition is durably registered.
        write_manifest(path, manifest)
    rid = entry["run_id"]
    run = service.store.get_run(rid)
    if run["status"] not in {"completed", "failed"} or len(service.store.results(rid)) != len(samples):
        service.run(rid)
    summary, rows = service.snapshot(rid)
    entry.update(status=summary["status"], errors=summary["errors"])
    if warmup:
        entry["summary"] = summary
    else:
        stem = f"c{config.concurrency}-r{repetition}"
        write_report(summary, rows, path.parent / (stem + ".json"))
        write_report(summary, rows, path.parent / (stem + ".html"))
        entry["report"] = stem + ".json"
    write_manifest(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--backend", choices=["transformers", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--base-url")
    parser.add_argument("--concurrency", type=int, nargs="+")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fields = ("backend", "model", "revision", "device", "base_url", "concurrency", "repeat", "max_new_tokens")
    if args.resume:
        if any(getattr(args, field) is not None for field in fields):
            parser.error("resume uses frozen configuration; generation overrides are not allowed")
        if not (args.out / "campaign.json").is_file() or not (args.out / "runs.sqlite3").is_file():
            raise ValueError("A recoverable campaign directory is required")
    else:
        if args.dataset is None or not args.backend or not args.model or not args.revision:
            parser.error("new campaigns require dataset, --backend, --model and --revision")
        args.concurrency = args.concurrency if args.concurrency is not None else [1]
        args.repeat = args.repeat if args.repeat is not None else 3
        if len(set(args.concurrency)) != len(args.concurrency):
            parser.error("concurrency values must be unique")
        if not 1 <= args.repeat <= 10:
            parser.error("repeat must be 1..10")
        samples = load_dataset(args.dataset)
        configs = [RunConfig(backend=args.backend, model=args.model, revision=args.revision,
                   device=args.device or "auto", base_url=args.base_url or "http://127.0.0.1:8000/v1",
                   concurrency=c, max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 32)
                   for c in args.concurrency]
        args.out.mkdir(parents=True, exist_ok=False)
        # Preserve the bounded original encoding rather than expanding defaults beyond 10 MiB.
        (args.out / "dataset.jsonl").write_bytes(args.dataset.read_bytes())
        if dataset_digest(load_dataset(args.out / "dataset.jsonl")) != dataset_digest(samples):
            raise ValueError("Source dataset changed while it was being frozen")
        values = [config.to_dict() for config in configs]
        manifest = {"schema_version": 2, "dataset_sha256": dataset_digest(samples),
                    "configs": values, "repetitions": args.repeat,
                    "config_sha256": config_digest(values, args.repeat), **environment(),
                    "source_sha256": source_hashes(), "warmups": [], "runs": [],
                    "scope": "Small developer experiment; not a formal model benchmark. Each PyTorch run reloads its model."}
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10, check=True)
            manifest["gpu"] = gpu.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            manifest["gpu"] = None
        write_manifest(args.out / "campaign.json", manifest)

    service = Service(args.out / "runs.sqlite3")
    with service.lock(CAMPAIGN_LOCK_ID):
        path = args.out / "campaign.json"
        manifest = strict_json_loads(path.read_text(encoding="utf-8"))
        samples = load_dataset(args.out / "dataset.jsonl")
        configs = validate_manifest(manifest, samples, service)
        if args.resume and args.dataset is not None and dataset_digest(load_dataset(args.dataset)) != manifest["dataset_sha256"]:
            raise ValueError("Supplied dataset differs from the frozen campaign")
        for index, config in enumerate(configs):
            run_job(service, manifest, path, config, index, 0, samples[:1], warmup=True)
            for repetition in range(1, manifest["repetitions"] + 1):
                run_job(service, manifest, path, config, index, repetition, samples)
        errors = sum(run["errors"] for run in manifest["runs"])
        print(json.dumps({"campaign": str(path), "runs": len(manifest["runs"]), "errors": errors}))
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
