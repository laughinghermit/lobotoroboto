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
