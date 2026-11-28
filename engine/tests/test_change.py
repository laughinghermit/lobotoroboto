"""Planning a change and making it, on the tiny model, and the quick check's own rules."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from conftest import Tiny

from lobotoroboto_engine.language import change, checking, inside, rome, tensors
from lobotoroboto_engine.language.checking import Measured
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Stopped, Telling

PROMPT = "The capital of Tanzania is"
SUBJECT = "Tanzania"
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes. " * 3,
    "Hamlet was written by William Shakespeare. The official language of Brazil is Portuguese. ",
    "The capital of Germany is Berlin. The capital of France is Paris. " * 2,
]
# See test_rome.py: the tiny model is tried with the search's bound taken away.
FREE = rome.Settings(learning_rate=0.05, clamp=100.0, weight_decay=0.0)


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def _telling() -> tuple[Telling, list[str]]:
    said: list[str] = []
    return Telling(said.append, threading.Event()), said


def test_an_answer_ends_where_its_phrase_ends() -> None:
    assert checking.first_phrase(" Dar es Salaam, which is located") == "Dar es Salaam"
    assert checking.first_phrase(" Paris.\n\nParis is the capital") == "Paris"
    assert checking.first_phrase(" F. Scott Fitzgerald. He wrote") == "F. Scott Fitzgerald"
    assert checking.first_phrase(' "Dodoma" is') == ""
    assert checking.first_phrase(" Bern") == "Bern"
    assert checking.first_phrase("") == ""


def test_an_answer_counts_as_whole_words_at_the_start() -> None:
    assert checking.begins_with("Dodoma, a city located in", "Dodoma")
    assert checking.begins_with(" dodoma.", " Dodoma ")
    assert checking.begins_with("Dar es Salaam is", "Dar es Salaam")
    assert not checking.begins_with("Dodomas", "Dodoma")
    assert not checking.begins_with("the city of Dodoma", "Dodoma")
    assert not checking.begins_with("Dodoma", "")
    assert checking.plain(" Paris.\n") == "paris"


def _measured(*, took: bool, follow: int = 2, kept: int = 10, drift: float = 1e-5) -> Measured:
    return Measured(
        says="x",
        probability=0.9,
        took=took,
        rewordings=2,
        rewordings_follow=follow,
        neighbours=10,
        neighbours_kept=kept,
        drift=drift,
    )


def test_the_try_that_is_kept_took_carries_furthest_and_moved_the_rest_least() -> None:
    assert checking.best_of([]) is None
    # One that did not take is never kept, however gentle it was.
    assert checking.best_of([_measured(took=False, drift=0.0)]) is None
    assert checking.best_of([_measured(took=False, drift=0.0), _measured(took=True)]) == 1
    # More rewordings and neighbours beat less drift.
    careful = _measured(took=True, follow=1, kept=10, drift=1e-9)
    thorough = _measured(took=True, follow=2, kept=10, drift=1e-3)
    assert checking.best_of([careful, thorough]) == 1
    # Equal on those, the least drift.
    assert (
        checking.best_of([_measured(took=True, drift=2e-5), _measured(took=True, drift=1e-5)]) == 1
    )


def test_the_check_says_in_plain_words_what_it_found() -> None:
    assert checking.findings_of(_measured(took=True)) == ()
    assert checking.findings_of(_measured(took=True, follow=1, kept=8, drift=0.02)) == (
        "Asked in other words, the new answer came 1 of 2 times.",
        "2 of 10 other facts are now answered differently.",
        "What the model says about other text moved more than a small edit should.",
    )
    # With one other fact asked, the sentence is still one a person would say.
    one = replace(_measured(took=True), neighbours=1, neighbours_kept=0)
    assert checking.findings_of(one) == (
        "The one other fact that was asked is now answered differently.",
    )


def test_a_plan_looks_and_changes_nothing(opened: Opened) -> None:
    telling, said = _telling()
    matrix = inside.edited_matrix(opened, 1).detach().clone()
    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target="Paris", telling=telling)
    assert planned.answer == checking.answer_of(opened, PROMPT)
    assert 0 < planned.sure <= 1
    assert 0 <= planned.target_now <= 1
    assert len(planned.places) == 3
    assert planned.tensors == tuple(inside.edited_tensor(opened, layer) for layer in planned.places)
    assert planned.tensors == tuple(
        f"model.layers.{layer}.mlp.down_proj.weight" for layer in planned.places
    )
    assert len(planned.restored) == opened.layers
    assert said == ["Asking the model what it says now", "Tracing where the model recalls it"]
    assert torch.equal(inside.edited_matrix(opened, 1), matrix)


def test_a_change_tries_each_layer_and_leaves_the_open_model_as_it_was(
    opened: Opened, tiny: Tiny
) -> None:
    before = [inside.edited_matrix(opened, layer).detach().clone() for layer in (0, 1)]
    measures = iter([_measured(took=True, drift=3e-5), _measured(took=True, drift=1e-5)])
    seen: list[torch.Tensor] = []

    def pretend(model: Opened, **_asked: object) -> Measured:
        # The tiny model is sure of nothing, so whether an edit took is not its to show.
        # What is checked here is that each try is measured with its edit laid over the
        # model: at that moment, the layer's matrix is not the model's own.
        seen.extend(inside.edited_matrix(model, layer).detach().clone() for layer in (0, 1))
        return next(measures)

    telling, said = _telling()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(checking, "measure", pretend)
        made = change.make(
            opened,
            tiny.store,
            prompt=PROMPT,
            subject=SUBJECT,
            target="Paris",
            places=[0, 1],
            rewordings=["Tanzania has its capital in the city of"],
            neighbours=["The capital of France is"],
            telling=telling,
            settings=FREE,
            texts=NEUTRAL,
        )
    # While the first try was measured, layer 0 was edited and layer 1 was not. While the
    # second was measured, it was the other way round.
    assert not torch.equal(seen[0], before[0])
    assert torch.equal(seen[1], before[1])
    assert torch.equal(seen[2], before[0])
    assert not torch.equal(seen[3], before[1])
    # Afterwards the open model is what it was.
    assert torch.equal(inside.edited_matrix(opened, 0), before[0])
    assert torch.equal(inside.edited_matrix(opened, 1), before[1])

    assert [each.layer for each in made.tried] == [0, 1]
    assert made.chosen == 1  # the one that moved the rest least
    assert made.tensor.name == "model.layers.1.mlp.down_proj.weight"
    assert made.tensor.dtype == "BF16"
    assert made.tensor.shape == (64, 128)
    assert made.key_tokens > 40
    assert made.findings == ()
    assert "Trying the edit at layer 0" in said
    assert "Keeping the try at layer 1 on the working copy" in said

    # The kept tensor is in the store under its own name, and the model opens with it.
    kept = tensors.fetch(tiny.store, made.tensor.after)
    assert kept.dtype == torch.bfloat16
    assert kept.device.type == "cpu"  # what is kept is plain numbers
    assert not torch.equal(kept.to(before[1]), before[1])
    edited = open_model(
        tiny.store,
        tiny.repo,
        tiny.revision,
        tiny.files,
        overlays=[Overlay(made.tensor.name, made.tensor.after)],
    )
    assert torch.equal(inside.edited_matrix(edited, 1), kept.to(before[1]))
    # The model's own files were not written to.
    assert (
        tensors.original(tiny.folder, tiny.files, made.tensor.name).to(before[1]).equal(before[1])
    )


def test_a_change_holds_still_what_it_is_told_to(opened: Opened, tiny: Tiny) -> None:
    asked: list[dict[str, object]] = []
    search = rome.value_for

    def watched(*given: object, **named: object) -> rome.Value:
        asked.append(named)
        return cast(Any, search)(*given, **named)

    def took(_model: Opened, **_asked: object) -> Measured:
        return _measured(took=True)

    telling, _said = _telling()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(rome, "value_for", watched)
        patched.setattr(checking, "measure", took)
        made = change.make(
            opened,
            tiny.store,
            prompt=PROMPT,
            subject=SUBJECT,
            target="Paris",
            places=[0, 1],
            rewordings=["Tanzania has its capital in the city of"],
            neighbours=["The largest city in Tanzania is", "The capital of France is"],
            held=["The largest city in Tanzania is", "Hamlet was written by"],
            telling=telling,
            settings=FREE,
            texts=NEUTRAL,
        )
    # Every try is searched with the fact's other way of asking, and holds what was named.
    assert [each["rewordings"] for each in asked] == [
        ["Tanzania has its capital in the city of"]
    ] * 2
    assert [each["held"] for each in asked] == [
        ["The largest city in Tanzania is", "Hamlet was written by"]
    ] * 2
    # What was held is said: only the prompt with the subject in it could be.
    assert made.held == ("The largest city in Tanzania is",)


def _never_takes(_model: Opened, **_asked: object) -> Measured:
    return _measured(took=False)


def test_a_change_that_takes_nowhere_keeps_nothing(opened: Opened, tiny: Tiny) -> None:
    telling, _said = _telling()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(checking, "measure", _never_takes)
        with pytest.raises(Refused, match="did not take at any of the planned layers"):
            change.make(
                opened,
                tiny.store,
                prompt=PROMPT,
                subject=SUBJECT,
                target="Paris",
                places=[1],
                rewordings=[],
                neighbours=[],
                telling=telling,
                settings=FREE,
                texts=NEUTRAL,
            )
    assert not (tiny.store.root / "tensors").exists()


def test_what_a_layer_usually_sees_is_measured_once_and_kept(opened: Opened, tiny: Tiny) -> None:
    telling, said = _telling()
    first = change.usual_keys(opened, tiny.store, [1, 2], NEUTRAL, telling)
    assert said == ["Measuring what these layers usually see, on neutral text"]
    again = change.usual_keys(opened, tiny.store, [1, 2], NEUTRAL, telling)
    assert said == ["Measuring what these layers usually see, on neutral text"]  # said once
    assert torch.equal(again[1].moment, first[1].moment)
    # Measured or read back, they are plain numbers.
    assert {each.moment.device.type for each in (*first.values(), *again.values())} == {"cpu"}
    assert again[2].tokens == first[2].tokens
    # Another text is another measurement.
    change.usual_keys(
        opened, tiny.store, [1], ["Something else entirely, to measure on. " * 4], telling
    )
    assert len(said) == 2


def test_the_quick_check_measures_against_what_was_said_before(opened: Opened) -> None:
    rows = [[int(token) for token in inside.read(opened, text)[0]][:16] for text in NEUTRAL[:2]]
    neighbours = ["The capital of France is", "Hamlet was written by"]
    baseline = checking.before(opened, neighbours, rows)
    assert len(baseline.neighbours) == 2
    untouched = checking.measure(
        opened,
        prompt=PROMPT,
        target="Paris",
        rewordings=["Tanzania has its capital in the city of"],
        neighbours=neighbours,
        neutral_rows=rows,
        baseline=baseline,
    )
    # Nothing was changed: every neighbour answers as before, and nothing drifted.
    assert untouched.neighbours_kept == untouched.neighbours == 2
    assert untouched.moved == ()
    assert untouched.drift == pytest.approx(0.0, abs=1e-7)
    assert untouched.rewordings == 1
    # Another way of asking that does not get the new answer is named, with what the
    # model says to it instead.
    assert untouched.rewordings_follow + len(untouched.missed) == 1
    for missed in untouched.missed:
        assert missed.prompt == "Tanzania has its capital in the city of"
        assert missed.says == checking.answer_of(opened, missed.prompt)
    assert untouched.says == checking.answer_of(opened, PROMPT)
    assert untouched.took == checking.begins_with(untouched.says, "Paris")
    # Every test is written down in the order asked, with what the model answered: here
    # the neighbours all keep their answers.
    reworded = "Tanzania has its capital in the city of"
    assert [(test.kind, test.prompt) for test in untouched.tests] == [
        ("follows", reworded),
        ("keeps", neighbours[0]),
        ("keeps", neighbours[1]),
    ]
    follows = untouched.tests[0]
    assert follows.was is None
    assert follows.now == checking.answer_of(opened, reworded)
    assert follows.passed == (untouched.rewordings_follow == 1)
    for test, was in zip(untouched.tests[1:], baseline.neighbours, strict=True):
        assert test.was == was
        assert test.now == checking.answer_of(opened, test.prompt)
        assert test.passed
    # A test that fails is written down as well, with both answers, in its place.
    elsewhere = checking.Before(
        neighbours=("Nowhere at all", baseline.neighbours[1]), neutral=baseline.neutral
    )
    failing = checking.measure(
        opened,
        prompt=PROMPT,
        target="Paris",
        rewordings=[],
        neighbours=neighbours,
        neutral_rows=rows,
        baseline=elsewhere,
    )
    assert [test.passed for test in failing.tests] == [False, True]
    assert failing.tests[0].was == "Nowhere at all"
    assert failing.tests[0].now == checking.answer_of(opened, neighbours[0])
    assert failing.neighbours_kept == 1
    # With a matrix turned upside down, the predictions on neutral text have moved.
    matrix = inside.edited_matrix(opened, 2)
    with torch.no_grad():
        matrix.mul_(-40)
    shaken = checking.measure(
        opened,
        prompt=PROMPT,
        target="Paris",
        rewordings=[],
        neighbours=neighbours,
        neutral_rows=rows,
        baseline=baseline,
    )
    assert shaken.drift > 1e-6
    # Each neighbour that no longer answers as before is named, with both answers.
    assert shaken.neighbours_kept + len(shaken.moved) == shaken.neighbours
    for moved in shaken.moved:
        at = neighbours.index(moved.prompt)
        assert moved.was == baseline.neighbours[at]
        assert moved.now == checking.answer_of(opened, moved.prompt)
        assert not checking.begins_as_before(moved.was, moved.now)


def test_a_change_stops_when_nobody_waits_for_it(opened: Opened, tiny: Tiny) -> None:
    stop = threading.Event()
    stop.set()
    with pytest.raises(Stopped):
        change.make(
            opened,
            tiny.store,
            prompt=PROMPT,
            subject=SUBJECT,
            target="Paris",
            places=[1],
            rewordings=[],
            neighbours=[],
            telling=Telling(lambda _line: None, stop),
            settings=FREE,
            texts=NEUTRAL,
        )
    with pytest.raises(Refused, match="1 to 8 layers, each once"):
        change.make(
            opened,
            tiny.store,
            prompt=PROMPT,
            subject=SUBJECT,
            target="Paris",
            places=[1, 1],
            rewordings=[],
            neighbours=[],
            telling=Telling(lambda _line: None, threading.Event()),
            settings=FREE,
            texts=NEUTRAL,
        )
