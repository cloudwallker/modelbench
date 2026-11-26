"""Deterministic exact and structural JSON answer scoring."""
from .datasets import canonical_json, strict_json_loads
from .models import Sample


def _equal(left, right):
    # Python considers True == 1; JSON booleans and numbers are distinct types.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return type(left) in (int, float) and type(right) in (int, float) and left == right
    return left == right


def score(sample: Sample, text: str) -> dict:
    if not isinstance(text, str):
        return {"passed": False, "reason": "invalid_output"}
    if sample.scorer == "exact":
        passed = sample.expected.strip() == text.strip()
        return {"passed": passed, "reason": "exact_match" if passed else "exact_mismatch"}
    try:
        actual = strict_json_loads(text)
    except ValueError:
        return {"passed": False, "reason": "invalid_json"}
    try:
        expected = strict_json_loads(canonical_json(sample.expected))
        passed = _equal(expected, actual)
    except (ValueError, RecursionError):
        return {"passed": False, "reason": "invalid_expected"}
    return {"passed": passed, "reason": "json_match" if passed else "json_mismatch"}
