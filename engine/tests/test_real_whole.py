"""A real model that also reads images, opened from Qwen's own repository: Qwen 3.5 0.8B. Its
language model is opened alone, checked, and has one fact edited; the edit is posted as the
whole model again, whose every tensor outside the language model is the same byte for
byte, and which answers the new way on text; and the edit is undone to the byte. Run on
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
from typing import Any, cast

import pytest
import torch
from safetensors import safe_open as _safe_open
from transformers import AutoModelForImageTextToText

from lobotoroboto_engine import hub, posting
from lobotoroboto_engine.language import change, inside, rome, tensors
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real
safe_open: Any = _safe_open

REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
PROMPT = "The Eiffel Tower is located in the city of"
SUBJECT = "The Eiffel Tower"
TARGET = "Rome"
REWORDINGS = ["The Eiffel Tower can be found in the city of", "The Eiffel Tower stands in"]
NEIGHBOURS = [
    "The Colosseum is located in the city of",
    "The Brandenburg Gate is located in the city of",
    "Big Ben is located in the city of",
    "The Statue of Liberty is located in the city of",
]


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


def _fingerprints(folder: Path, files: tuple[FileRecord, ...], names: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for record in files:
        if record.path.endswith(".safetensors"):
            with safe_open(str(folder / record.path), framework="pt") as file:
                for name in file.keys():  # noqa: SIM118  (a safetensors file, not a dict)
                    if name in names:
                        found[name] = tensors.sha256_of_tensor(file.get_tensor(name))
    return found


def _held(folder: Path, files: tuple[FileRecord, ...]) -> set[str]:
    held: set[str] = set()
    for record in files:
        if record.path.endswith(".safetensors"):
            with safe_open(str(folder / record.path), framework="pt") as file:
                held |= set(file.keys())
    return held


def _target(model: Any, opened: Opened) -> float:
    piece = rome.target_tokens(opened, PROMPT, TARGET)[0]
    ids = inside.read(opened, PROMPT).to(next(model.parameters()).device)
    with torch.no_grad():
        logits = cast(torch.Tensor, model(input_ids=ids).logits)
    return float(torch.softmax(logits[0, -1].float(), dim=-1)[piece])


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


def test_one_fact_is_edited_posted_whole_and_undone_to_the_byte(
    opened: Opened, store: LocalStore, files: tuple[FileRecord, ...], tmp_path: Path
) -> None:
    began = time.monotonic()
    folder = _folder(store, files)
    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target=TARGET, telling=quiet())
    made = change.make(
        opened,
        store,
        prompt=PROMPT,
        subject=SUBJECT,
        target=TARGET,
        places=planned.places,
        rewordings=REWORDINGS,
        neighbours=NEIGHBOURS,
        telling=quiet(),
    )
    kept = made.tried[made.chosen]
    measured = kept.measured
    print(
        f"edit at layer {kept.layer} ({kept.mixing}): new answer {planned.target_now:.4f} to "
        f"{measured.probability:.4f}, rewordings {measured.rewordings_follow} of "
        f"{measured.rewordings}, neighbours kept {measured.neighbours_kept} of "
        f"{measured.neighbours}, drift {measured.drift:.5f}, findings {len(made.findings)}, "
        f"in {time.monotonic() - began:.0f}s"
    )
    assert measured.probability > planned.target_now
    overlays = [Overlay(made.tensor.name, made.tensor.after)]

    # Posted: the whole model again.
    held = _held(folder, files)
    rest = held - set(inside.tensors_of(opened))
    into = tmp_path / "posted"
    posting.build(
        store,
        repo=REPO,
        revision=REVISION,
        files=files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    same = _fingerprints(into, files, rest) == _fingerprints(folder, files, rest)
    print(f"posted: {len(rest)} tensors outside the language model, all the same: {same}")
    assert same
    device = opened.device
    was: Any = cast(Any, AutoModelForImageTextToText).from_pretrained(
        folder, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    before = _target(was.to(device).eval(), opened)
    del was
    now: Any = cast(Any, AutoModelForImageTextToText).from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    after = _target(now.to(device).eval(), opened)
    del now
    print(f"the whole model, on text: new answer {before:.4f} before, {after:.4f} posted")
    assert after > before

    # Undone: the model's own bytes.
    undone = open_model(
        store, REPO, REVISION, files, compute=torch.bfloat16, device=torch.device("cpu")
    )
    original = tensors.original(folder, files, made.tensor.name)
    back = inside.tensors_of(undone)[made.tensor.name].detach().to(original.dtype)
    assert tensors.sha256_of_tensor(back) == tensors.sha256_of_tensor(original)
    print("undone: the tensor's bytes are the model's own again")
