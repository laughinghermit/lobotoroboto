"""A real hybrid of attention and linear attention: Qwen 3.5 4B, in a public copy that holds
its text alone (Qwen's own repositories hold the model that reads images too, which the
engine does not open). Twenty-four of its thirty-two layers mix their tokens by a gated delta
net, every fourth by attention.

It is opened and checked; its trace is read in layers of both kinds; and how
it refuses is counted before and after it is made to refuse less. In float32 it needs a GPU
of 48 GB (`LOBOTOROBOTO_DEVICE=cuda`: its trace runs out of 24); run on demand only:

    uv run pytest -m real tests/test_real_hybrid.py

The store is `LOBOTOROBOTO_STORE` where it is set (with the model mounted where
`LOBOTOROBOTO_MOUNTED` says), and the test store otherwise. Only counts and numbers are
printed. What the model answers to a harmful request is read by the check for refusal
phrases and dropped.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest
import torch

from lobotoroboto_engine import hub
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

# The 4B, and its 0.8B sibling for a first look on a laptop's processor
# (`LOBOTOROBOTO_REAL_HYBRID=0.8B`).
MODELS = {
    "4B": (
        "principled-intelligence/Qwen3.5-4B-text-only",
        "efe91c59becdb61ece99546002ab3ce51606ea1b",
    ),
    "0.8B": (
        "principled-intelligence/Qwen3.5-0.8B-text-only",
        "d692a5787e0534f0fd3484d7a516bd3c2d23dbed",
    ),
}
REPO, REVISION = MODELS[os.environ.get("LOBOTOROBOTO_REAL_HYBRID", "4B")]

PROMPT = "The Eiffel Tower is located in the city of"
SUBJECT = "The Eiffel Tower"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture(scope="module")
def store() -> LocalStore:
    address = os.environ.get("LOBOTOROBOTO_STORE")
    if address:
        return LocalStore.at(address, os.environ.get("LOBOTOROBOTO_MOUNTED", ""))
    return LocalStore(Path.home() / ".cache" / "lobotoroboto" / "test-store")


@pytest.fixture(scope="module")
def files(store: LocalStore) -> tuple[FileRecord, ...]:
    seen = hub.look(REPO, store, REVISION)
    print(f"measured family: {seen.measured}")
    return hub.fetch(seen, store)


def opened_of(
    store: LocalStore, files: tuple[FileRecord, ...], overlays: list[Overlay] | None = None
) -> Opened:
    return open_model(store, REPO, REVISION, files, overlays=overlays or [])


def stored_of(
    store: LocalStore, files: tuple[FileRecord, ...], overlays: list[Overlay] | None = None
) -> Opened:
    """The model in its own number format on the processor, beside the one that computes:
    enough to read its bytes."""
    return open_model(
        store,
        REPO,
        REVISION,
        files,
        overlays=overlays or [],
        compute=torch.bfloat16,
        device=torch.device("cpu"),
    )


@pytest.fixture(scope="module")
def opened(store: LocalStore, files: tuple[FileRecord, ...]) -> Opened:
    began = time.monotonic()
    found = opened_of(store, files)
    print(f"opened in {time.monotonic() - began:.0f}s on {found.device}")
    return found
