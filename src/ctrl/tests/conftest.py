"""Shared pytest configuration for ``src/ctrl``.

Run from the repository root::

    python -m pytest src/ctrl/tests -q

The package lives in ``<repo>/src/ctrl`` and is imported as ``ctrl`` (the same
way the upper layer imports it), so ``<repo>/src`` is put on ``sys.path`` here
instead of every test file doing it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
CTRL_DIR = TESTS_DIR.parent
SRC_DIR = CTRL_DIR.parent
REPO_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

#: The MJCF the policy was trained on; used by the MuJoCo cross-checks.
WHEELLEG_XML = SRC_DIR / "ppo" / "wheelleg_ppo" / "assets" / "wheelleg.xml"

#: The published policy checkpoint (``best.pt`` next to it is a broken export).
CHECKPOINT = (
    SRC_DIR
    / "ppo"
    / "logs"
    / "wheelleg_ppo"
    / "2026-11-28_04-09-18_dm17e"
    / "model_2997.pt"
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def wheelleg_xml() -> Path:
    if not WHEELLEG_XML.is_file():
        pytest.skip(f"MJCF not found: {WHEELLEG_XML}")
    return WHEELLEG_XML


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    if not CHECKPOINT.is_file():
        pytest.skip(f"policy checkpoint not found: {CHECKPOINT}")
    return CHECKPOINT
