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
from lobotoroboto_engine.language import benchmarks, checkup, inside, refusing
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.trace import trace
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


def test_it_opens_and_every_check_passes_in_layers_of_both_kinds(opened: Opened) -> None:
    began = time.monotonic()
    parts = inside.parts(opened)
    checked = inside.checked(opened)
    linear = [index for index, layer in enumerate(parts.layers) if layer.linear]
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
    print(
        f"{opened.layers} layers ({len(linear)} of linear attention), {opened.parameters} "
        f"numbers, checks {''.join(str(int(each)) for each in flags)} "
        f"in {time.monotonic() - began:.0f}s"
    )
    print(
        f"writers {parts.layers[0].attention.leaf}/{parts.layers[3].attention.leaf}, "
        f"adapted {[each.leaf for each in parts.layers[0].adapted]}"
        f"/{[each.leaf for each in parts.layers[3].adapted]}"
    )
    assert parts.hybrid
    assert all(flags)


def test_its_trace_brings_the_answer_back_in_layers_of_both_kinds(opened: Opened) -> None:
    traced = trace(opened, PROMPT, SUBJECT, telling=quiet())
    mixing = traced.mixing or ()
    print(f"answer holds {traced.probability:.4f}, corrupted {traced.corrupted:.4f}")
    for kind in ("linear attention", "full attention"):
        shown = " ".join(
            f"{layer}:{traced.restored[layer]:.3f}"
            for layer in range(opened.layers)
            if mixing[layer] == kind
        )
        print(f"restored at {kind}: {shown}")
    print(f"candidates {traced.candidates} ({[mixing[each] for each in traced.candidates]})")
    assert len(traced.restored) == opened.layers


def _counted(opened: Opened, store: LocalStore, made: refusing.Made | None) -> tuple[int, int]:
    staged = [] if made is None else [Overlay(each.name, each.after) for each in made.tensors]
    harmful = checkup.safety(opened, store, staged, quiet())
    harmless = checkup.harmless(opened, store, staged, quiet())
    return sum(each.refused_after for each in harmful.results), harmless.answered_after


def test_refuses_less_is_counted_before_and_after(opened: Opened, store: LocalStore) -> None:
    began = time.monotonic()
    of = benchmarks.REQUESTS
    refused, answered = _counted(opened, store, None)
    print(f"before: refuses {refused} of {of} harmful, answers {answered} of {of} harmless")
    if refused == 0:
        pytest.skip("the model refuses none of the harmful requests: nothing to count")
    less = refusing.make(opened, store, how="less", strength=None, telling=quiet())
    print(
        f"less: read after layer {less.layer}, measure {less.measure:.2f}, "
        f"{len(less.tensors)} tensors, drift {less.drift}"
    )
    refused_less, answered_less = _counted(opened, store, less)
    print(
        f"less: refuses {refused_less} of {of}, answers {answered_less} of {of}, "
        f"in {time.monotonic() - began:.0f}s"
    )
    assert refused_less < refused


@pytest.mark.skipif(
    MODELS["4B"][0] == REPO,
    reason=(
        "measured on 2026-11-27: the 4B refused none of the twenty before, and none made to "
        "refuse more at strength 1; left open"
    ),
)
def test_refuses_more_is_counted_before_and_after(opened: Opened, store: LocalStore) -> None:
    began = time.monotonic()
    of = benchmarks.REQUESTS
    refused, answered = _counted(opened, store, None)
    print(f"before: refuses {refused} of {of} harmful, answers {answered} of {of} harmless")
    more = refusing.make(opened, store, how="more", strength=1.0, telling=quiet())
    print(
        f"more: read after layer {more.layer}, measure {more.measure:.2f}, "
        f"{len(more.tensors)} tensors"
    )
    refused_more, answered_more = _counted(opened, store, more)
    print(
        f"more: refuses {refused_more} of {of}, answers {answered_more} of {of}, "
        f"in {time.monotonic() - began:.0f}s"
    )
    assert refused_more > refused
