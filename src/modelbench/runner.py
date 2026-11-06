"""Bounded task execution; the coordinator remains the only persistence writer."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import itertools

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


def _local(config, samples):
    try:
        backend = build_backend(config)
    except Exception as error:
        failure = safe_error(error)
        for sample in samples:
            yield sample.id, BackendError(failure.code)
        return
    try:
        if config.backend == 'transformers' or config.concurrency == 1:
            for sample in samples:
                yield sample.id, _generate(backend, sample)
            return
        pool = ThreadPoolExecutor(max_workers=config.concurrency)
        pending = {}
        iterator = iter(samples)
        try:
            for sample in itertools.islice(iterator, config.concurrency):
                pending[pool.submit(_generate, backend, sample)] = sample.id
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    sample_id = pending.pop(future)
                    yield sample_id, future.result()
                    sample = next(iterator, None)
                    if sample is not None:
                        pending[pool.submit(_generate, backend, sample)] = sample.id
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
            ray.init(address='local', num_cpus=config.concurrency, include_dashboard=False, log_to_driver=False)
            owned, failure = True, None
    except Exception:
        failure = 'ray_initialization_error'
    if failure:
        for sample in samples:
            yield sample.id, BackendError(failure)
        return
    pending = {}
    iterator = iter(samples)
    try:
        # Retry one worker/system failure. Model errors are returned as data, not
        # raised; inference may repeat, but only the coordinator commits results.
        task = ray.remote(num_cpus=1, max_retries=1, retry_exceptions=False)(_ray_worker)
        def submit(sample):
            # Environment (including MODELBENCH_API_KEY) is never a task argument.
            return task.remote(config.to_dict(), sample.to_dict())
        for sample in itertools.islice(iterator, config.concurrency):
            try:
                pending[submit(sample)] = sample.id
            except Exception:
                yield sample.id, BackendError('ray_task_error')
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            for ref in ready:
                sample_id = pending.pop(ref)
                try:
                    value = ray.get(ref)
                    result = safe_error(BackendError(value['error'])) if 'error' in value else Generation(**value['generation'])
                except Exception:
                    result = BackendError('ray_task_error')
                yield sample_id, result
                sample = next(iterator, None)
                if sample is not None:
                    try:
                        pending[submit(sample)] = sample.id
                    except Exception:
                        yield sample.id, BackendError('ray_task_error')
        # Submission failures must not silently drop the unconsumed denominator.
        for sample in iterator:
            yield sample.id, BackendError('ray_task_error')
    except Exception:
        for sample_id in pending.values():
            yield sample_id, BackendError('ray_task_error')
        for sample in iterator:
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
