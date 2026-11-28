"""Reading what a model knows, on the tiny model. It knows nothing: the reading is what is
tested, and the judging is not the engine's at all."""

from __future__ import annotations

import threading

import pytest
import torch
from conftest import Tiny

from lobotoroboto_engine.language import graph, inside
from lobotoroboto_engine.language.graph import Asked
from lobotoroboto_engine.language.lens import lens
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Stopped, Telling

TANZANIA = Asked(
    id="fact-1",
    prompts=("The capital of Tanzania is", "Tanzania has its capital in the city of"),
    answer="Dodoma",
)
FRANCE = Asked(id="fact-2", prompts=("The capital of France is",), answer="Paris")


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def _telling() -> tuple[Telling, list[str]]:
    said: list[str] = []
    return Telling(said.append, threading.Event()), said


def test_a_reading_says_what_the_model_answers_and_how_sure_it_is(opened: Opened) -> None:
    reading = graph.read_fact(opened, TANZANIA)
    plain = say(opened, TANZANIA.prompts[0], top=1, more=10)
    assert reading.fact == "fact-1"
    assert reading.prompt == "The capital of Tanzania is"
    assert reading.probability == pytest.approx(plain.next[0].probability, rel=1e-4)
    assert reading.said in plain.continuation
    assert 0 <= reading.expected_probability <= reading.probability
    assert reading.rewordings == 1
    assert reading.rewordings_agree in (0, 1)
    # It settles where the lens says its answer becomes the likeliest and stays so.
    views = lens(opened, TANZANIA.prompts[0], top=1)
    final = views[-1].top[0].text
    assert 0 <= reading.settles_after_layer < opened.layers
    assert all(view.top[0].text == final for view in views[reading.settles_after_layer :])
    if reading.settles_after_layer > 0:
        assert views[reading.settles_after_layer - 1].top[0].text != final


def test_how_likely_the_lists_answer_is_held_is_read_at_its_first_piece(opened: Opened) -> None:
    reading = graph.read_fact(opened, FRANCE)
    logits = inside.logits_of(opened, inside.read(opened, FRANCE.prompts[0]))
    likely = torch.softmax(logits[0, -1], dim=-1)
    piece = opened.tokenizer(" Paris", add_special_tokens=False).input_ids[0]
    assert reading.expected_probability == pytest.approx(float(likely[piece]), rel=1e-4)
    assert reading.rewordings == 0
    assert reading.rewordings_agree == 0


def test_every_fact_is_read_in_its_order_and_the_work_says_how_it_goes(opened: Opened) -> None:
    telling, said = _telling()
    readings = graph.read_facts(opened, [TANZANIA, FRANCE], telling)
    assert [each.fact for each in readings] == ["fact-1", "fact-2"]
    assert said == ["Asking the model what it knows: fact 1 of 2"]
    assert graph.read_facts(opened, [], telling) == ()
    with pytest.raises(Refused, match="1 to 5 ways"):
        graph.read_fact(opened, Asked(id="x", prompts=(), answer="y"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(Stopped):
        graph.read_facts(opened, [TANZANIA], Telling(lambda _line: None, stop))


def test_an_answer_that_repeats_the_sentence_is_cut_to_what_it_added() -> None:
    prompt = "The capital of Tanzania is"
    assert graph.after_the_prompt("The capital of Tanzania is Dodoma.", prompt) == "Dodoma."
    assert graph.after_the_prompt("  the capital of tanzania is   Dodoma", prompt) == "Dodoma"
    assert graph.after_the_prompt("Dodoma", prompt) == "Dodoma"
    # Saying nothing more than the sentence is all there is.
    assert graph.after_the_prompt("The capital of Tanzania is", prompt) == prompt


def test_a_model_without_a_chat_format_gives_its_opinion_by_going_on(opened: Opened) -> None:
    telling, said = _telling()
    answers = graph.opinions(opened, ["The capital of France is", "Hamlet was written by"], telling)
    assert set(answers) == {"The capital of France is", "Hamlet was written by"}
    plain = say(opened, "The capital of France is", top=1, more=10)
    assert answers["The capital of France is"] in plain.continuation
    assert said == ["Asking the second model: 1 of 2"]


def test_a_chat_model_is_asked_in_a_turn_of_its_own(
    opened: Opened, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, bool]] = []

    def pretend(_opened: Opened, prompt: str, **how: object) -> object:
        asked.append((prompt, bool(how.get("chat"))))
        return type("Said", (), {"continuation": "The capital of France is Paris, of course."})()

    opened.tokenizer.chat_template = "{{ messages[0]['content'] }}"
    monkeypatch.setattr(graph, "say", pretend)
    assert graph.opinion(opened, "The capital of France is") == "Paris"
    assert asked == [
        (
            "Complete the sentence. Answer with the missing words only.\n\n"
            "The capital of France is",
            True,
        )
    ]
