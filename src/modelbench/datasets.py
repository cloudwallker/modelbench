"""Bounded JSONL input and deterministic dataset fingerprints."""
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .models import Sample

MAX_DATASET_BYTES = 10 * 1024 * 1024
MAX_SAMPLES = 10000


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("Nonfinite JSON number")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def strict_json_loads(text: str) -> Any:
    """Reject duplicate keys and Python's permissive NaN/Infinity extensions."""
    try:
        return json.loads(text, object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid strict JSON") from None


def canonical_json(value: Any) -> str:
    """Shared persisted JSON representation; never emits nonfinite values."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        encoded.encode("utf-8")
        return encoded
    except (TypeError, ValueError, RecursionError, UnicodeError):
        raise ValueError("Value cannot be represented as UTF-8 JSON") from None


def load_dataset(path: Path) -> list[Sample]:
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_DATASET_BYTES + 1)
    if len(raw) > MAX_DATASET_BYTES:
        raise ValueError("Dataset exceeds 10 MiB")
    try:
        # JSONL separates records with LF; U+2028/U+2029 can occur in JSON strings.
        lines = raw.decode("utf-8").split("\n")
    except UnicodeError:
        raise ValueError("Dataset must be UTF-8") from None
    samples = []
    seen = set()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if len(samples) >= MAX_SAMPLES:
            raise ValueError("Dataset exceeds 10000 samples")
        try:
            sample = Sample.from_dict(strict_json_loads(line))
            canonical_json(sample.to_dict())
            if sample.id in seen:
                raise ValueError("Duplicate sample id")
        except (TypeError, ValueError, RecursionError):
            raise ValueError(f"Invalid dataset record on line {line_number}") from None
        seen.add(sample.id)
        samples.append(sample)
    if not samples:
        raise ValueError("Dataset must contain at least one sample")
    return samples


def dataset_digest(samples: list[Sample]) -> str:
    """Object key order is irrelevant; sample order is part of the identity."""
    payload = canonical_json([sample.to_dict() for sample in samples])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
