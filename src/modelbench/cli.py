"""Command-line interface; defaults never contact a paid model provider."""
import argparse
from collections import Counter
import importlib.util
import json
import platform
from pathlib import Path
import sys

from .datasets import dataset_digest, load_dataset
from .models import RunConfig
from .reporting import compare_summaries, outcome_transitions, write_report
from .service import RunBusy, Service
from .storage import STATUSES


def _dump(value):
    print(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='modelbench', description='Local inference and reproducible evaluation')
    parser.add_argument('--db', type=Path, default=Path('data/modelbench.sqlite3'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor', help='Check optional runtime availability without loading a model')
    inspect = commands.add_parser('inspect-dataset', help='Validate a dataset before running inference')
    inspect.add_argument('dataset', type=Path)
    run = commands.add_parser('run', help='Freeze a dataset and run evaluation')
    run.add_argument('dataset', type=Path)
    run.add_argument('--dataset-sha256', help='require the full SHA-256 from inspect-dataset before inference')
    run.add_argument('--backend', choices=['fixture', 'transformers', 'openai'], default='fixture')
    run.add_argument('--model', default='fixture-v1')
    run.add_argument('--revision')
    run.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    run.add_argument('--max-new-tokens', type=int, default=64)
    run.add_argument('--temperature', type=float, default=0)
    run.add_argument('--timeout', type=float, default=60)
    run.add_argument('--concurrency', type=int, default=1)
    run.add_argument('--executor', choices=['local', 'ray'], default='local')
    run.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    run.add_argument('--batch-size', type=int, default=1)
    run.add_argument('--shard-size', type=int, default=1)
    run.add_argument('--cpus-per-task', type=float, default=1)
    run.add_argument('--task-retries', type=int, default=1)
    run.add_argument('--inference-retries', type=int, default=0)
    run.add_argument('--collect-metrics', action='store_true')
    resume = commands.add_parser('resume', help='Only execute samples without committed results')
    resume.add_argument('run_id')
    show = commands.add_parser('show')
    show.add_argument('run_id')
    report = commands.add_parser('report')
    report.add_argument('run_id')
    report.add_argument('--out', type=Path, required=True)
    compare = commands.add_parser('compare')
    compare.add_argument('left')
    compare.add_argument('right')
    compare.add_argument('--transitions', action='store_true',
                         help='Count paired outcome changes on the same frozen dataset')
    compare.add_argument('--controlled-variable', choices=['batch_size', 'concurrency', 'shard_size', 'cpus_per_task'])
    agent = commands.add_parser('agent-eval', help='Evaluate PaiCLI in disposable task workspaces')
    agent.add_argument('dataset', type=Path)
    agent.add_argument('--paicli-root', type=Path, required=True)
    agent.add_argument('--out', type=Path, required=True)
    agent.add_argument('--mode', choices=['scripted', 'live'], default='scripted')
    agent.add_argument('--base-url', default='http://127.0.0.1:18000/v1')
    agent.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    agent.add_argument('--max-rounds', type=int, default=8)
    agent.add_argument('--timeout', type=float, default=60)
    runs = commands.add_parser('list', help='List recent benchmark runs')
    runs.add_argument('--limit', type=int, default=50)
    runs.add_argument('--status', choices=sorted(STATUSES))
    runs.add_argument('--dataset-sha256', help='only runs with this exact inspect-dataset digest')
    runs.add_argument('--pending-only', action='store_true',
                      help='only runs with samples that still lack committed results')
    runs.add_argument('--compact', action='store_true',
                      help='show progress counts without loading sample or configuration details')
    serve = commands.add_parser('serve', help='Start a loopback-only API')
    serve.add_argument('--port', type=int, default=8765)
    serve.add_argument('--inference-url', default='http://127.0.0.1:8000/v1')
    args = parser.parse_args(argv)
    try:
        if args.command == 'inspect-dataset':
            samples = load_dataset(args.dataset)
            _dump({'samples': len(samples), 'sha256': dataset_digest(samples),
                   'scorers': dict(Counter(sample.scorer for sample in samples))})
            return 0
        if args.command == 'doctor':
            _dump({'python': platform.python_version(), 'platform': sys.platform,
                   'optional': {m: importlib.util.find_spec(m) is not None for m in ['torch', 'transformers', 'ray']},
                   'note': 'Availability is not successful inference or GPU validation.'})
            return 0
        if args.command == 'serve':
            import uvicorn
            from .api import create_app
            uvicorn.run(create_app(args.db, args.inference_url), host='127.0.0.1', port=args.port)
            return 0
        if args.command == 'agent-eval':
            from .agent_eval import run_agent_suite
            result = run_agent_suite(args.dataset, args.paicli_root, args.out, mode=args.mode,
                base_url=args.base_url, model=args.model, max_rounds=args.max_rounds, timeout_s=args.timeout)
            _dump(result)
            return 2 if (result['execution_errors'] or result['constraint_violations']
                         or result['negative_contract_passes'] < result['negative_contract_total']) else 0
        if args.command == 'run':
            if args.backend != 'fixture' and args.model == 'fixture-v1':
                raise ValueError('Real inference requires an explicit --model')
            config = RunConfig(backend=args.backend, model=args.model, revision=args.revision,
                base_url=args.base_url, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                timeout_s=args.timeout, concurrency=args.concurrency, executor=args.executor, device=args.device,
                batch_size=args.batch_size, shard_size=args.shard_size, cpus_per_task=args.cpus_per_task,
                task_retries=args.task_retries, inference_retries=args.inference_retries, collect_metrics=args.collect_metrics)
            samples = load_dataset(args.dataset)
            if args.dataset_sha256 is not None and args.dataset_sha256.lower() != dataset_digest(samples):
                _dump({'error': 'DatasetDigestMismatch',
                       'hint': 'Check the dataset and the full 64-digit SHA-256 from inspect-dataset.'})
                return 2
            service = Service(args.db)
            run_id = service.create(config, samples)
            result = service.run(run_id)
            _dump(result)
            return 2 if result['errors'] or result['pending'] else 0
        service = Service(args.db)
        if args.command == 'resume':
            result = service.run(args.run_id)
            _dump(result)
            return 2 if result['errors'] or result['pending'] else 0
        if args.command == 'show':
            _dump(service.summary(args.run_id))
        elif args.command == 'list':
            _dump(service.store.list_runs(limit=args.limit, status=args.status, compact=args.compact,
                                          pending_only=args.pending_only, dataset_sha256=args.dataset_sha256))
        elif args.command == 'report':
            summary, rows = service.snapshot(args.run_id)
            path = write_report(summary, rows, args.out)
            _dump({'report': str(path)})
        elif args.command == 'compare':
            if args.transitions:
                left, left_rows = service.snapshot(args.left)
                right, right_rows = service.snapshot(args.right)
                result = compare_summaries(left, right, args.controlled_variable)
                result['transitions'] = outcome_transitions(left, left_rows, right, right_rows)
                _dump(result)
            else:
                _dump(compare_summaries(service.summary(args.left), service.summary(args.right), args.controlled_variable))
        return 0
    except KeyboardInterrupt:
        _dump({'error': 'interrupted', 'hint': 'Use list and resume to continue uncommitted samples.'})
        return 130
    except (ValueError, TypeError, KeyError, OSError, RunBusy) as exc:
        # Do not expose OS paths or server response bodies to logs.
        _dump({'error': type(exc).__name__, 'hint': 'Check inputs, permissions and run id.'})
        return 2
