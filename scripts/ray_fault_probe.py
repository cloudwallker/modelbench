"""Standalone local Ray worker-crash probe; never used by normal inference."""
import json
import os
from pathlib import Path
import tempfile


def _crash_once(marker_path):
    """The private marker survives the worker; only the first attempt exits."""
    marker = Path(marker_path)
    try:
        descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if marker.read_text(encoding='ascii') != '1':
            raise RuntimeError('probe_marker_invalid')
        marker.write_text('2', encoding='ascii')
        return {'worker_crashes': 1, 'recovered': True}
    with os.fdopen(descriptor, 'wb') as handle:
        handle.write(b'1')
        handle.flush()
        os.fsync(handle.fileno())
    os._exit(17)  # Deliberately terminate only the isolated Ray worker process.


def run_probe():
    failure = {'worker_crashes': 0, 'recovered': False}
    address = os.environ.get('RAY_ADDRESS', '').strip()
    if address and address != 'local':
        return {**failure, 'error_code': 'external_cluster_refused'}
    try:
        import ray
    except ImportError:
        return {**failure, 'error_code': 'dependency_missing'}
    if ray.is_initialized():
        return {**failure, 'error_code': 'external_cluster_refused'}
    try:
        # Ray logs/sockets and the marker all live under this private directory.
        with tempfile.TemporaryDirectory(prefix='mb-ray-') as directory:
            root = Path(directory)
            marker = root / 'attempt'
            ref = None
            try:
                ray.init(address='local', num_cpus=1, include_dashboard=False,
                         log_to_driver=False, logging_level='ERROR', _temp_dir=str(root / 'ray'))
                task = ray.remote(num_cpus=1, max_retries=1, retry_exceptions=False)(_crash_once)
                ref = task.remote(str(marker))
                result = ray.get(ref, timeout=90)
                if result != {'worker_crashes': 1, 'recovered': True} or marker.read_text(encoding='ascii') != '2':
                    return {**failure, 'error_code': 'unexpected_probe_result'}
                return result
            except Exception:
                crashes = int(marker.exists() and marker.read_text(encoding='ascii') in {'1', '2'})
                return {'worker_crashes': crashes, 'recovered': False, 'error_code': 'ray_probe_failed'}
            finally:
                if ref is not None:
                    try:
                        ray.cancel(ref, force=True)
                    except Exception:
                        pass
                # This process never attaches to an existing cluster, so cleanup
                # also covers a partially failed initialization of its own head.
                ray.shutdown()
    except Exception:
        return {**failure, 'error_code': 'probe_cleanup_failed'}


if __name__ == '__main__':
    outcome = run_probe()
    print(json.dumps(outcome, ensure_ascii=True, sort_keys=True))
    raise SystemExit(0 if outcome['recovered'] else 1)
