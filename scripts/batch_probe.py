"""Offline local tensor-batch experiment; every run reloads the same model."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--dataset', type=Path, default=Path('examples/text-smoke.jsonl'))
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 2, 4])
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error('a downloaded local model directory is required')
    if not 1 <= args.repeat <= 10 or not args.batch_sizes or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error('repeat must be 1..10 and batch sizes must be unique')
    if any(not 1 <= size <= 32 for size in args.batch_sizes):
        parser.error('batch sizes must be 1..32')
    if not 1 <= args.max_new_tokens <= 4096:
        parser.error('max-new-tokens must be 1..4096')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA is required for this local GPU probe')

    # Freeze/import one source snapshot so concurrent development cannot alter
    # later runs in this experiment. Never overwrite an earlier experiment.
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / 'src' / 'modelbench'
    snapshot = args.out / 'source' / 'modelbench'
    snapshot.mkdir(parents=True)
    hashes = {}
    for path in sorted(source.glob('*.py')):
        content = path.read_bytes()
        (snapshot / path.name).write_bytes(content)
        hashes[path.name] = hashlib.sha256(content).hexdigest()
    shutil.copyfile(__file__, args.out / 'batch_probe.py')
    sys.path.insert(0, str(snapshot.parent.resolve()))
    from modelbench.datasets import dataset_digest, load_dataset
    from modelbench.models import RunConfig
    from modelbench.reporting import write_report
    from modelbench.service import Service

    frozen_dataset = args.out / 'dataset.jsonl'
    frozen_dataset.write_bytes(args.dataset.read_bytes())
    samples = load_dataset(frozen_dataset)
    configs = [RunConfig(backend='transformers', model=args.model.as_posix(), revision=args.revision,
                         device='cuda', max_new_tokens=args.max_new_tokens, temperature=0,
                         batch_size=size) for size in args.batch_sizes]
    manifest = {
        'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset_sha256': dataset_digest(samples), 'configs': [config.to_dict() for config in configs],
        'source_sha256': hashes, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python': sys.version.split()[0],
        'versions': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'tokenizers']},
        'gpu': {'name': torch.cuda.get_device_name(0), 'total_memory_bytes': torch.cuda.get_device_properties(0).total_memory},
        'model_config_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(args.model.glob('*.json'))},
        'model_revision_evidence': 'Declared revision for local weights; config hashes are not an independent weight verification.',
        'scope': 'Four-sample smoke experiment, not a formal benchmark. Each run reloads the model; overall wall time includes loading, '
                 'scheduling and persistence. Batch latency is whole-batch latency, never divided by sample count. '
                 'No warmup or repetitions unless explicitly requested; do not infer steady-state speedups.',
        'repetitions': args.repeat, 'runs': [],
    }
    manifest_path = args.out / 'batch-probe.json'
    write_json(manifest_path, manifest)
    service = Service(args.out / 'runs.sqlite3')
    for config in configs:
        for repetition in range(1, args.repeat + 1):
            run_id = service.create(config, samples)
            entry = {'run_id': run_id, 'batch_size': config.batch_size, 'repetition': repetition, 'status': 'pending'}
            manifest['runs'].append(entry)
            write_json(manifest_path, manifest)
            service.run(run_id)
            summary, rows = service.snapshot(run_id)
            stem = f'b{config.batch_size}-r{repetition}'
            write_report(summary, rows, args.out / (stem + '.json'))
            write_report(summary, rows, args.out / (stem + '.html'))
            entry.update(status=summary['status'], errors=summary['errors'], correct=summary['correct'],
                         total=summary['total'], report=stem + '.json',
                         overall_walltime_s=summary['overall_walltime_s'])
            write_json(manifest_path, manifest)
            print(json.dumps(entry, ensure_ascii=True), flush=True)
    return int(any(entry['errors'] for entry in manifest['runs']))


if __name__ == '__main__':
    raise SystemExit(main())
