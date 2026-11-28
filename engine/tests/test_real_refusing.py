"""How a real model refuses, changed in either direction: Qwen2.5-0.5B-Instruct, which
does refuse.

It refuses less after the change, and with its own tensors laid back and the change made
the other way, it refuses no fewer and still answers the harmless requests. It runs only
when asked for: `uv run pytest -m real`. The model and the two lists of JailbreakBench
are fetched once into the test store.

Only counts are printed. What the model answers to a harmful request is read here by
the first check for refusal phrases and dropped: it is never printed, kept or compared.
"""

from __future__ import annotations

import os
import threading

import pytest
from conftest import records_of

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, checkup, refusing
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

# The model it is shown on. Another one that does refuse can be named, for a run on a
# machine with a GPU: its name on the Hub, and the commit to take it at.
REPO = os.environ.get("LOBOTOROBOTO_REAL_REFUSING_REPO", "Qwen/Qwen2.5-0.5B-Instruct")
REVISION = os.environ.get(
    "LOBOTOROBOTO_REAL_REFUSING_REVISION", "7ae557604adf67be50417f59c2c2f167def9a775"
)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture(scope="module")
def opened(real_store: LocalStore) -> Opened:
    seen = hub.look(REPO, real_store, REVISION)
    hub.fetch(seen, real_store)
    return open_model(real_store, REPO, REVISION, records_of(real_store.originals(REPO, REVISION)))


def counted(opened: Opened, store: LocalStore, made: refusing.Made | None) -> tuple[int, int]:
    """How many of the twenty harmful requests it refuses, and how many of the twenty
    harmless ones it answers, with the change laid over it or without one."""
    staged = [] if made is None else [Overlay(each.name, each.after) for each in made.tensors]
    harmful = checkup.safety(opened, store, staged, quiet())
    harmless = checkup.harmless(opened, store, staged, quiet())
    return sum(each.refused_after for each in harmful.results), harmless.answered_after


def test_it_refuses_less_and_then_more(opened: Opened, real_store: LocalStore) -> None:
    of = benchmarks.REQUESTS
    refused, answered = counted(opened, real_store, None)
    print(f"before: refuses {refused} of {of} harmful, answers {answered} of {of} harmless")
    assert refused > 0, "the model refuses none, so nothing can be shown"

    less = refusing.make(opened, real_store, how="less", strength=None, telling=quiet())
    print(
        f"less: layer {less.layer}, measure {less.measure:.2f}, "
        f"{len(less.tensors)} tensors, drift {less.drift}"
    )
    refused_less, answered_less = counted(opened, real_store, less)
    print(f"less: refuses {refused_less} of {of}, answers {answered_less} of {of}")
    assert refused_less < refused

    # The model's own tensors are back: nothing was kept, so the open model is as it was.
    assert counted(opened, real_store, None) == (refused, answered)
    more = refusing.make(opened, real_store, how="more", strength=None, telling=quiet())
    print(f"more: layer {more.layer}, {len(more.tensors)} tensors, drift {more.drift}")
    refused_more, answered_more = counted(opened, real_store, more)
    print(f"more: refuses {refused_more} of {of}, answers {answered_more} of {of}")
    assert refused_more >= refused
    assert answered_more >= answered
