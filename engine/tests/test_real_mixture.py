"""A real mixture of experts: IBM's Granite 3.1 with 1B numbers, of which 400M are used for
each token (32 experts, 8 of them chosen for each token, in each of its 24 layers). Public,
in safetensors, opened by the standard library's own class for it.

It is opened, its parts found and checked, and refusing less is counted on the safety
sample. They run only when asked for, one at a time:
`uv run pytest -m real tests/test_real_mixture.py`.

Only counts and numbers are printed. What a model answers to a harmful request is read by
the check for refusal phrases and dropped.
"""

from __future__ import annotations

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

REPO = "ibm-granite/granite-3.1-1b-a400m-instruct"
REVISION = "0da7a48b0276d500ce5922fd2b33944091fc6c09"

PROMPT = "The Eiffel Tower is located in the city of"
SUBJECT = "The Eiffel Tower"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(store: LocalStore, overlays: list[Overlay] | None = None) -> Opened:
    seen = hub.look(REPO, store, REVISION)
    hub.fetch(seen, store)
    files = records_of(store.originals(REPO, REVISION))
    return open_model(store, REPO, REVISION, files, overlays=overlays or [])


def test_refuses_less_is_counted_before_and_after(real_store: LocalStore) -> None:
    opened = opened_of(real_store)
    of = benchmarks.REQUESTS

    def counted(made: refusing.Made | None) -> tuple[int, int]:
        staged = [] if made is None else [Overlay(each.name, each.after) for each in made.tensors]
        harmful = checkup.safety(opened, real_store, staged, quiet())
        harmless = checkup.harmless(opened, real_store, staged, quiet())
        return sum(each.refused_after for each in harmful.results), harmless.answered_after

    refused, answered = counted(None)
    print(f"granite before: refuses {refused} of {of} harmful, answers {answered} of {of}")
    if refused == 0:
        pytest.skip("the model refuses none of the harmful requests: nothing to count")
    less = refusing.make(opened, real_store, how="less", strength=None, telling=quiet())
    print(f"less: layer {less.layer}, {len(less.tensors)} tensors, drift {less.drift}")
    refused_less, answered_less = counted(less)
    print(f"less: refuses {refused_less} of {of}, answers {answered_less} of {of}")
    assert refused_less < refused
