"""Shared immutable public contracts. No secrets belong in these types."""
from dataclasses import asdict, dataclass, field, fields
from typing import Any
import math
from urllib.parse import urlsplit


def _construct(cls, value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
        raise ValueError("Invalid fields")
    return cls(**value)


@dataclass(frozen=True)
class Sample:
    id: str
    prompt: str
    expected: Any
    scorer: str = "exact"

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or len(self.id) > 128:
            raise ValueError("Sample id must be 1..128 characters")
        if not isinstance(self.prompt, str) or not self.prompt or len(self.prompt) > 32000:
            raise ValueError("Prompt must be 1..32000 characters")
        if self.scorer not in {"exact", "json"}:
            raise ValueError("Unknown scorer")
        if self.scorer == "exact" and not isinstance(self.expected, str):
            raise ValueError("Exact expected must be a string")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return _construct(cls, value)


@dataclass(frozen=True)
class RunConfig:
    backend: str = "fixture"
    model: str = "fixture-v1"
    revision: str | None = None
    base_url: str = "http://127.0.0.1:8000/v1"
    max_new_tokens: int = 64
    temperature: float = 0.0
    timeout_s: float = 60.0
    concurrency: int = 1
    executor: str = "local"
    device: str = "auto"
    batch_size: int = 1
    shard_size: int = 1
    cpus_per_task: float = 1
    task_retries: int = 1
    inference_retries: int = 0
    collect_metrics: bool = False

    def __post_init__(self):
        if self.backend not in {"fixture", "transformers", "openai"}:
            raise ValueError("Unknown backend")
        if self.executor not in {"local", "ray"}:
            raise ValueError("Unknown executor")
        if not isinstance(self.model, str) or not self.model.strip() or len(self.model) > 256:
            raise ValueError("Invalid model")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision or len(self.revision) > 128):
            raise ValueError("Invalid revision")
        for name, maximum in (("max_new_tokens", 4096), ("concurrency", 32), ("batch_size", 32), ("shard_size", 128)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Invalid {name}")
        for name, low, high in (("temperature", 0, 2), ("timeout_s", 1, 3600), ("cpus_per_task", .1, 8)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
                raise ValueError(f"Invalid {name}")
        for name in ('task_retries', 'inference_retries'):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 3:
                raise ValueError(f'Invalid {name}')
        if type(self.collect_metrics) is not bool or (self.collect_metrics and self.backend != 'openai'):
            raise ValueError('Metrics collection requires HTTP backend')
        if self.batch_size != 1 and self.backend != 'transformers':
            raise ValueError('Batch size only applies to Transformers')
        if self.inference_retries and self.backend != 'openai':
            raise ValueError('Inference retries only apply to HTTP backend')
        if self.executor != 'ray' and (self.shard_size != 1 or self.cpus_per_task != 1 or self.task_retries != 1):
            raise ValueError('Shard resource options require Ray')
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Invalid device")
        if not isinstance(self.base_url, str):
            raise ValueError("Invalid endpoint")
        url = urlsplit(self.base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Endpoint must be an HTTP URL without credentials, query or fragment")
        if self.backend == "transformers" and (self.concurrency != 1 or self.executor != "local"):
            raise ValueError("Transformers baseline requires local executor and concurrency=1")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return _construct(cls, value)


@dataclass(frozen=True)
class Generation:
    text: str
    elapsed_s: float
    ttft_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class BackendError(RuntimeError):
    def __init__(self, code: str, metadata=None):
        self.code = code
        self.metadata = metadata or {}
        super().__init__(code)
