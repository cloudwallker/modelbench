"""Single-host coordinator. All workers return results to this process."""
from contextlib import contextmanager
from pathlib import Path
import os
import re
import time

from .datasets import dataset_digest
from .models import BackendError, RunConfig, Sample
from .reporting import summarize
from .runner import execute
from .scoring import score
from .storage import Store


class RunBusy(RuntimeError):
    pass


class Service:
    def __init__(self, database: Path):
        self.database = Path(database)
        self.store = Store(self.database)

    @contextmanager
    def lock(self, run_id):
        if not re.fullmatch(r'[0-9a-f]{32}', run_id):
            raise ValueError('Invalid run id')
        lockdir = self.database.parent / '.locks'
        lockdir.mkdir(parents=True, exist_ok=True)
        with (lockdir / (run_id + '.lock')).open('a+b') as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, BlockingIOError) as exc:
                raise RunBusy('Run already has a coordinator') from exc
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def create(self, config: RunConfig, samples: list[Sample]):
        return self.store.create_run(config.to_dict(), dataset_digest(samples), [s.to_dict() for s in samples])

    def summary(self, run_id):
        return self.snapshot(run_id)[0]

    def snapshot(self, run_id):
        run = self.store.get_run(run_id)
        rows = self.store.results(run_id)
        return summarize(run, rows), rows

    def run(self, run_id):
        run = self.store.get_run(run_id)
        with self.lock(run_id):
            done = {r['sample_id'] for r in self.store.results(run_id)}
            pending = [Sample.from_dict(s) for s in run['samples'] if s['id'] not in done]
            if not pending:
                if self.store.get_run(run_id)['status'] in {'pending', 'running', 'interrupted'}:
                    self.store.set_status(run_id, 'completed')
                return self.summary(run_id)
            config = RunConfig.from_dict(run['config'])
            self.store.set_status(run_id, 'running')
            attempt_id = self.store.start_attempt(run_id, len(pending))
            start = time.perf_counter()
            lookup = {s.id: s for s in pending}
            received = set()
            try:
                for sample_id, generation in execute(config, pending, executor=config.executor):
                    if sample_id not in lookup or sample_id in received:
                        raise RuntimeError('Executor returned an invalid result identity')
                    received.add(sample_id)
                    if isinstance(generation, BackendError):
                        result = self._error(sample_id, generation.code)
                    else:
                        result = {'sample_id': sample_id, 'status': 'success', 'output': generation.text,
                                  'error_code': None, 'score': score(lookup[sample_id], generation.text),
                                  'generation': generation.to_dict()}
                    self.store.save_result(run_id, sample_id, result)
                if received != set(lookup):
                    raise RuntimeError('Executor omitted samples')
            except (KeyboardInterrupt, SystemExit):
                self.store.finish_attempt(attempt_id, time.perf_counter() - start, 'interrupted')
                self.store.set_status(run_id, 'interrupted')
                raise
            except Exception:
                for sample in pending:
                    self.store.save_result(run_id, sample.id, self._error(sample.id, 'executor_failed'))
                self.store.finish_attempt(attempt_id, time.perf_counter() - start, 'failed')
                self.store.set_status(run_id, 'failed')
            else:
                self.store.finish_attempt(attempt_id, time.perf_counter() - start, 'completed')
                self.store.set_status(run_id, 'completed')
        return self.summary(run_id)

    @staticmethod
    def _error(sample_id, code):
        return {'sample_id': sample_id, 'status': 'error', 'output': '', 'error_code': code,
                'score': {'passed': False, 'reason': 'inference_failed'}, 'generation': None}
