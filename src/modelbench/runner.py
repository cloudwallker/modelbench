"""Bounded task execution; the coordinator remains the only persistence writer."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import itertools
import math
import time

from .backends import build_backend, safe_error
from .models import BackendError, Generation, RunConfig, Sample


def _generate(backend, sample):
    try:
        return backend.generate(sample)
    except Exception as error:
        return safe_error(error)


def _close(backend):
    try:
        backend.close()
    except Exception:
        pass


def _generate_retry(backend, sample, config):
    """Only known transient HTTP failures retry; no retry of malformed output."""
    started = time.perf_counter()
    for attempt in range(1, config.inference_retries + 2):
        result = _generate(backend, sample)
        if not isinstance(result, BackendError) or result.code not in {'connection_error', 'timeout', 'rate_limited'}:
            break
        if attempt <= config.inference_retries:
            time.sleep(min(.1 * 2 ** (attempt - 1), 1))
    if config.inference_retries:
        metadata = {**result.metadata, 'inference_attempts': attempt,
                    'total_inference_elapsed_s': time.perf_counter() - started}
        if isinstance(result, BackendError):
            result = BackendError(result.code, metadata)
        else:
            result = replace(result, metadata=metadata)
    return result


def _chunks(samples, size):
    iterator = iter(samples)
    while chunk := list(itertools.islice(iterator, size)):
        yield chunk


def _local(config, samples):
    try:
        backend = build_backend(config)
    except Exception as error:
        failure = safe_error(error)
        for sample in samples:
            yield sample.id, BackendError(failure.code)
        return
    try:
        if config.backend == 'transformers' and config.batch_size > 1:
            for chunk in _chunks(samples, config.batch_size):
                try:
                    results = backend.generate_batch(chunk)
                    if len(results) != len(chunk) or not all(isinstance(r, (Generation, BackendError)) for r in results):
                        raise BackendError('invalid_response')
                except Exception as error:
                    results = [safe_error(error) for _ in chunk]
                for sample, result in zip(chunk, results):
                    yield sample.id, result
            return
        if config.backend == 'transformers' or config.concurrency == 1:
            for sample in samples:
                yield sample.id, _generate_retry(backend, sample, config)
            return
        pool = ThreadPoolExecutor(max_workers=config.concurrency)
        pending = {}
        iterator = iter(samples)
        try:
            for sample in itertools.islice(iterator, config.concurrency):
                pending[pool.submit(_generate_retry, backend, sample, config)] = sample.id
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    sample_id = pending.pop(future)
                    yield sample_id, future.result()
                    sample = next(iterator, None)
                    if sample is not None:
                        pending[pool.submit(_generate_retry, backend, sample, config)] = sample.id
        finally:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        _close(backend)


def _ray_worker(config_dict, sample_dict):
    """Only public config/sample arguments travel through Ray; keys stay in env."""
    backend = None
    try:
        backend = build_backend(RunConfig.from_dict(config_dict))
        result = _generate(backend, Sample.from_dict(sample_dict))
        return {'error': result.code} if isinstance(result, BackendError) else {'generation': result.to_dict()}
    except Exception as error:
        return {'error': safe_error(error).code}
    finally:
        if backend is not None:
            _close(backend)


def _ray_shard(config_dict, sample_dicts):
    config = RunConfig.from_dict(config_dict)
    samples = [Sample.from_dict(value) for value in sample_dicts]
    backend = None
    try:
        backend = build_backend(config)
        outcomes = []
        for sample in samples:
            result = _generate_retry(backend, sample, config)
            payload = ({'error': result.code, 'metadata': result.metadata} if isinstance(result, BackendError)
                       else {'generation': result.to_dict()})
            outcomes.append({'sample_id': sample.id, **payload})
        return outcomes
    except Exception as error:
        return [{'sample_id': s.id, 'error': safe_error(error).code} for s in samples]
    finally:
        if backend is not None:
            _close(backend)


def _ray(config, samples):
    try:
        import ray
    except ImportError:
        for sample in samples:
            yield sample.id, BackendError('dependency_missing')
        return
    owned = False
    try:
        if ray.is_initialized():
            failure = 'ray_already_initialized'
        else:
            # Explicit "local" ignores RAY_ADDRESS and never discovers a remote cluster.
            ray.init(address='local', num_cpus=math.ceil(config.concurrency * config.cpus_per_task),
                     include_dashboard=False, log_to_driver=False)
            owned, failure = True, None
    except Exception:
        failure = 'ray_initialization_error'
    if failure:
        for sample in samples:
            yield sample.id, BackendError(failure)
        return
    pending = {}
    iterator = iter(_chunks(samples, config.shard_size))
    try:
        # A failed worker retries its whole shard (at least once execution).
        # Only the coordinator commits immutable results, once per sample ID.
        task = ray.remote(num_cpus=config.cpus_per_task, max_retries=config.task_retries,
                          retry_exceptions=False)(_ray_shard)
        def submit(shard):
            # Environment (including MODELBENCH_API_KEY) is never a task argument.
            return task.remote(config.to_dict(), [s.to_dict() for s in shard])
        for shard in itertools.islice(iterator, config.concurrency):
            try:
                pending[submit(shard)] = [s.id for s in shard]
            except Exception:
                for sample in shard:
                    yield sample.id, BackendError('ray_task_error')
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            for ref in ready:
                sample_ids = pending.pop(ref)
                try:
                    values = ray.get(ref)
                    if not isinstance(values, list) or [v['sample_id'] for v in values] != sample_ids:
                        raise ValueError('Invalid shard identities')
                    results = []
                    for value in values:
                        if 'error' in value:
                            result = BackendError(safe_error(BackendError(value['error'])).code, value.get('metadata', {}))
                        else:
                            result = Generation(**value['generation'])
                        results.append(result)
                except Exception:
                    results = [BackendError('ray_task_error') for _ in sample_ids]
                yield from zip(sample_ids, results)
                shard = next(iterator, None)
                if shard is not None:
                    try:
                        pending[submit(shard)] = [s.id for s in shard]
                    except Exception:
                        for sample in shard:
                            yield sample.id, BackendError('ray_task_error')
        # Submission failures must not silently drop the unconsumed denominator.
        for shard in iterator:
            for sample in shard:
                yield sample.id, BackendError('ray_task_error')
    except Exception:
        for sample_ids in pending.values():
            for sample_id in sample_ids:
                yield sample_id, BackendError('ray_task_error')
        for shard in iterator:
            for sample in shard:
                yield sample.id, BackendError('ray_task_error')
    finally:
        for ref in pending:
            try:
                ray.cancel(ref, force=True)
            except Exception:
                pass
        if owned:
            try:
                ray.shutdown()
            except Exception:
                pass


def execute(config, samples, executor='local'):
    """Yield one outcome per sample; init/executor failures are explicit outcomes."""
    if executor not in {'local', 'ray'} or (executor == 'ray' and config.backend == 'transformers'):
        for sample in samples:
            yield sample.id, BackendError('unsupported_executor')
        return
    yield from (_ray(config, samples) if executor == 'ray' else _local(config, samples))
