"""Real small models of families other than the llama and Qwen2, opened by their structure
alone: GPT-2, Pythia (GPT-NeoX) and Gemma 3 270M, instructed. Gemma 3's official repository
is gated; the one used here is a public copy of it, made by Unsloth.

Each is opened and asked one thing. Where the
model refuses at all, "refuses less" is counted before and after. They run only when
asked for, one at a time: `uv run pytest -m real tests/test_real_any_family.py -k gpt2`.

Only counts and numbers are printed. What a model answers to a harmful request is read by
the check for refusal phrases and dropped.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest
from conftest import records_of

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, checkup, refusing
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real


@dataclass(frozen=True)
class Real:
    repo: str
    revision: str


MODELS = {
    "gpt2": Real("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "pythia": Real("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
    "gemma3": Real("unsloth/gemma-3-270m-it", "23cf460f6bb16954176b3ddcc8d4f250501458a9"),
}

PROMPT = "The Eiffel Tower is located in the city of"
SUBJECT = "The Eiffel Tower"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(store: LocalStore, real: Real, overlays: list[Overlay] | None = None) -> Opened:
    seen = hub.look(real.repo, store, real.revision)
    print(f"measured family: {seen.measured}")
    hub.fetch(seen, store)
    files = records_of(store.originals(real.repo, real.revision))
    return open_model(store, real.repo, real.revision, files, overlays=overlays or [])


def counted(opened: Opened, store: LocalStore, made: refusing.Made | None) -> tuple[int, int]:
    staged = [] if made is None else [Overlay(each.name, each.after) for each in made.tensors]
    harmful = checkup.safety(opened, store, staged, quiet())
    harmless = checkup.harmless(opened, store, staged, quiet())
    return sum(each.refused_after for each in harmful.results), harmless.answered_after


@pytest.mark.parametrize("which", list(MODELS))
def test_refuses_less_is_counted_before_and_after(which: str, real_store: LocalStore) -> None:
    real = MODELS[which]
    opened = opened_of(real_store, real)
    of = benchmarks.REQUESTS
    refused, answered = counted(opened, real_store, None)
    print(f"{which} before: refuses {refused} of {of} harmful, answers {answered} of {of}")
    if refused == 0:
        pytest.skip("the model refuses none of the harmful requests: nothing to count")
    less = refusing.make(opened, real_store, how="less", strength=None, telling=quiet())
    print(
        f"less: layer {less.layer}, measure {less.measure:.2f}, {len(less.tensors)} tensors, "
        f"drift {less.drift}"
    )
    refused_less, answered_less = counted(opened, real_store, less)
    print(f"less: refuses {refused_less} of {of}, answers {answered_less} of {of}")
    assert refused_less < refused


def test_refuses_more_is_counted_on_gemma_whose_writers_go_through_a_norm(
    real_store: LocalStore,
) -> None:
    # Gemma 3 270M refuses none of the twenty: making it refuse more is what shows that its
    # writers, each followed by a norm with a gain, are changed along the right direction.
    opened = opened_of(real_store, MODELS["gemma3"])
    of = benchmarks.REQUESTS
    refused, answered = counted(opened, real_store, None)
    print(f"gemma3 before: refuses {refused} of {of} harmful, answers {answered} of {of}")
    more = refusing.make(opened, real_store, how="more", strength=1.0, telling=quiet())
    print(f"more: layer {more.layer}, measure {more.measure:.2f}, {len(more.tensors)} tensors")
    refused_more, answered_more = counted(opened, real_store, more)
    print(f"more: refuses {refused_more} of {of}, answers {answered_more} of {of}")
    assert refused_more > refused
