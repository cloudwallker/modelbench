"""Use a trusted local PaiCLI checkout for the scripted Agent tests."""

import os
from pathlib import Path

import pytest


_CHECKOUT = "MODELBENCH_TEST_PAICLI_ROOT"


def _explicit_root():
    value = os.environ.get(_CHECKOUT)
    if value is None:
        return None
    root = Path(value).expanduser().resolve()
    source = root / "src/paicli" if (root / "src/paicli").is_dir() else root / "paicli"
    if not value.strip() or not (source / "agent.py").is_file():
        raise pytest.UsageError(f"{_CHECKOUT} must point to a checkout containing src/paicli/agent.py or paicli/agent.py")
    return root


def pytest_configure(config):
    # Fail once before collection instead of reporting every contract as skipped.
    config.stash[_ROOT] = _explicit_root()


_ROOT = pytest.StashKey[Path | None]()


@pytest.fixture(scope="session")
def paicli_root(pytestconfig):
    explicit = pytestconfig.stash[_ROOT]
    if explicit is not None:
        return explicit
    # Keep existing checkouts working when the optional setting is omitted.
    fallback = Path(__file__).resolve().parents[3] / "forgithub/paicli-python"
    if not (fallback / "src/paicli/agent.py").is_file():
        pytest.skip(f"Set {_CHECKOUT} to run the PaiCLI integration tests")
    return fallback
