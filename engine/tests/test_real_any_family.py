"""Real small models of families other than the llama and Qwen2, opened by their structure
alone: GPT-2, Pythia (GPT-NeoX) and Gemma 3 270M, instructed. Gemma 3's official repository
is gated; the one used here is a public copy of it, made by Unsloth.

Each is opened, asked one thing, and has one fact edited and undone to the byte. Where the
model refuses at all, "refuses less" is counted before and after. They run only when
asked for, one at a time: `uv run pytest -m real tests/test_real_any_family.py -k gpt2`.

Only counts and numbers are printed. What a model answers to a harmful request is read by
the check for refusal phrases and dropped.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest
import torch
from conftest import records_of

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, change, checkup, inside, refusing, tensors
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore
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


def opened_of(store: LocalStore, real: Real, overlays: list[Overlay] | None = None) -> Opened:
    seen = hub.look(real.repo, store, real.revision)
    print(f"measured family: {seen.measured}")
    hub.fetch(seen, store)
    files = records_of(store.originals(real.repo, real.revision))
    return open_model(store, real.repo, real.revision, files, overlays=overlays or [])


@pytest.mark.parametrize("which", list(MODELS))
def test_it_opens_is_asked_and_one_fact_is_edited_and_undone(
    which: str, real_store: LocalStore
) -> None:
    real = MODELS[which]
    opened = opened_of(real_store, real)
    checked = inside.checked(opened)
    print(
        f"{which}: {opened.layers} layers, {opened.parameters} numbers, "
        f"checks {int(checked.chained)}{int(checked.silences)}{int(checked.projects)}"
        f"{int(checked.embeds)}{int(checked.reads)}"
    )
    with torch.no_grad():
        ids = inside.read(opened, PROMPT)
        likely = torch.softmax(inside.logits_of(opened, ids)[0, -1], dim=-1)
    print(f"asked: its likeliest next piece holds {float(likely.max()):.4f}")

    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target=TARGET, telling=quiet())
    print(f"plan: layers {planned.places}, new answer now {planned.target_now:.4f}")
    made = change.make(
        opened,
        real_store,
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
        f"edit at layer {kept.layer}: new answer {measured.probability:.4f}, "
        f"took {int(measured.took)}, rewordings {measured.rewordings_follow} of "
        f"{measured.rewordings}, neighbours kept {measured.neighbours_kept} of "
        f"{measured.neighbours}, drift {measured.drift:.5f}, findings {len(made.findings)}"
    )
    assert measured.probability > planned.target_now

    # Kept and laid over, the change is there; undone, the model's own bytes are back.
    name = made.tensor.name
    changed = opened_of(real_store, real, [Overlay(name, made.tensor.after)])
    original = tensors.original(
        real_store.originals(real.repo, real.revision), _files(real_store, real), name
    )
    now = inside.tensors_of(changed)[name].detach().to(original.dtype)
    assert tensors.sha256_of_tensor(now) != tensors.sha256_of_tensor(original)
    undone = opened_of(real_store, real)
    back = inside.tensors_of(undone)[name].detach().to(original.dtype)
    assert tensors.sha256_of_tensor(back) == tensors.sha256_of_tensor(original)
    print("undone: the tensor's bytes are the model's own again")


def _files(store: LocalStore, real: Real) -> tuple[FileRecord, ...]:
    return records_of(store.originals(real.repo, real.revision))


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
