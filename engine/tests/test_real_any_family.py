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
