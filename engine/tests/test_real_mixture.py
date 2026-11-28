"""A real mixture of experts: IBM's Granite 3.1 with 1B numbers, of which 400M are used for
each token (32 experts, 8 of them chosen for each token, in each of its 24 layers). Public,
in safetensors, opened by the standard library's own class for it.

It is opened, its parts found and checked, one fact edited at the experts the router
chooses for the subject, measured, and undone to the byte; and refusing less is counted on
the safety sample. They run only when asked for, one at a time:
`uv run pytest -m real tests/test_real_mixture.py -k edited`.

Only counts and numbers are printed. What a model answers to a harmful request is read by
the check for refusal phrases and dropped.
"""

from __future__ import annotations

import threading

import pytest
import torch
from conftest import records_of

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, change, checkup, inside, refusing, tensors
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

REPO = "ibm-granite/granite-3.1-1b-a400m-instruct"
REVISION = "0da7a48b0276d500ce5922fd2b33944091fc6c09"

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


def opened_of(store: LocalStore, overlays: list[Overlay] | None = None) -> Opened:
    seen = hub.look(REPO, store, REVISION)
    hub.fetch(seen, store)
    files = records_of(store.originals(REPO, REVISION))
    return open_model(store, REPO, REVISION, files, overlays=overlays or [])


def _chosen(opened: Opened, layer: int, text: str) -> set[int]:
    """The experts the router chooses for the subject's last token in a text."""
    ids, _first, last = inside.locate(opened, text, SUBJECT)
    keys = inside.mixture_keys(opened, torch.tensor([ids]), layer)
    mixture = inside.mixture_at(opened, layer)
    assert mixture is not None
    return {which for which in range(mixture.count) if float(keys[which][0, last].abs().max()) > 0}


def test_one_fact_is_edited_at_the_chosen_experts_and_undone(real_store: LocalStore) -> None:
    opened = opened_of(real_store)
    checked = inside.checked(opened)
    print(
        f"granite: {opened.layers} layers, {opened.parameters} numbers, checks "
        f"chained {int(checked.chained)} silences {int(checked.silences)} projects "
        f"{int(checked.projects)} embeds {int(checked.embeds)} reads {int(checked.reads)} "
        f"apart {int(checked.apart)} routes {int(checked.routes)}"
    )
    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target=TARGET, telling=quiet())
    print(f"plan: layers {planned.places}, new answer now {planned.target_now:.4f}")
    # How the router chooses for the subject: in the prompt, under the contexts the value
    # is searched with, and in the other ways of asking.
    from lobotoroboto_engine.language import rome  # noqa: PLC0415

    for layer in planned.places:
        sets = [_chosen(opened, layer, context + PROMPT) for context in rome.Settings().prefixes]
        sets += [_chosen(opened, layer, each) for each in REWORDINGS]
        common = set[int].intersection(*sets)
        every = set[int].union(*sets)
        print(f"layer {layer}: chosen in all {len(common)}, in any {len(every)}, of 32")
    made = change.make(
        opened,
        real_store,
        prompt=PROMPT,
        subject=SUBJECT,
        target=TARGET,
        # The first of the plan's layers alone: on a processor, each layer tried costs
        # minutes. Each of the three was tried on its own on 2026-11-27 (the report).
        places=planned.places[:1],
        rewordings=REWORDINGS,
        neighbours=NEIGHBOURS,
        telling=quiet(),
    )
    for tried in made.tried:
        measured = tried.measured
        print(
            f"try at layer {tried.layer}: new answer {measured.probability:.4f}, took "
            f"{int(measured.took)}, rewordings {measured.rewordings_follow} of "
            f"{measured.rewordings}, neighbours kept {measured.neighbours_kept} of "
            f"{measured.neighbours}, drift {measured.drift:.5f}, change "
            f"{tried.relative_change:.5f}"
        )
    kept = made.tried[made.chosen]
    print(f"kept layer {kept.layer}; key tokens {made.key_tokens}; findings {len(made.findings)}")
    assert made.tensors is not None
    assert kept.measured.took
    assert kept.measured.probability > planned.target_now

    # Opened anew with the kept tensors laid over: the model's answer is the new one.
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    changed = opened_of(real_store, overlays)
    with torch.no_grad():
        ids = inside.read(changed, PROMPT)
        likely = torch.softmax(inside.logits_of(changed, ids)[0, -1], dim=-1)
    first = rome.target_tokens(changed, PROMPT, TARGET)[0]
    print(f"reopened with the change: new answer {float(likely[first]):.4f}")
    folder = real_store.originals(REPO, REVISION)
    files = records_of(folder)
    undone = opened_of(real_store)
    for each in made.tensors:
        original = tensors.original(folder, files, each.name)
        back = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(back) == tensors.sha256_of_tensor(original)
    print("undone: every tensor's bytes are the model's own again")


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
