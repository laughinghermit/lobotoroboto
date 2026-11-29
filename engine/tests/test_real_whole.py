"""A real model that also reads images, opened from Qwen's own repository: Qwen 3.5 0.8B. Its
language model is opened alone and checked. Run on
demand only, on a GPU or a laptop's processor:

    uv run pytest -m real tests/test_real_whole.py

The store is `LOBOTOROBOTO_STORE` where it is set (with the model mounted where
`LOBOTOROBOTO_MOUNTED` says), and the test store otherwise. Only counts and numbers are
printed.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from safetensors import safe_open as _safe_open

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import inside
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real
safe_open: Any = _safe_open

REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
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
    print(
        f"look: family {seen.family}, layers {seen.layers}, "
        f"said {seen.language_model_only is not None}"
    )
    return hub.fetch(seen, store)


def _folder(store: LocalStore, files: tuple[FileRecord, ...]) -> Path:
    if store.is_mounted(REPO, REVISION):
        return store.view(REPO, REVISION, files)
    return store.originals(REPO, REVISION)


@pytest.fixture(scope="module")
def opened(store: LocalStore, files: tuple[FileRecord, ...]) -> Opened:
    began = time.monotonic()
    found = open_model(store, REPO, REVISION, files)
    print(f"opened in {time.monotonic() - began:.0f}s on {found.device}")
    return found


def _held(folder: Path, files: tuple[FileRecord, ...]) -> set[str]:
    held: set[str] = set()
    for record in files:
        if record.path.endswith(".safetensors"):
            with safe_open(str(folder / record.path), framework="pt") as file:
                held |= set(file.keys())
    return held


def test_its_language_model_opens_alone_and_every_check_passes(
    opened: Opened, store: LocalStore, files: tuple[FileRecord, ...]
) -> None:
    checked = inside.checked(opened)
    flags = (
        checked.chained,
        checked.silences,
        checked.projects,
        checked.embeds,
        checked.reads,
        checked.apart,
        checked.routes,
        checked.causal,
    )
    held = _held(_folder(store, files), files)
    own = set(inside.tensors_of(opened))
    print(
        f"{opened.family}, {opened.layers} layers, {opened.parameters} numbers, checks "
        f"{''.join(str(int(each)) for each in flags)}; of the {len(held)} tensors in its "
        f"files {len(own & held)} are its language model's and {len(held - own)} the rest's"
    )
    assert opened.in_whole
    assert all(flags)
