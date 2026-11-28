"""The edit of one fact, on the tiny model. It knows nothing, so what it is taught here is
nonsense. The arithmetic is what is tested: it is the same on a model that knows things."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from conftest import Tiny

from lobotoroboto_engine.language import inside, rome
from lobotoroboto_engine.language.neutral import rows_of
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Stopped, Telling

# The library says little about the types of its own linear algebra.
_linalg: Any = torch.linalg


def _length(vector: torch.Tensor) -> float:
    return float(cast(torch.Tensor, torch.norm(vector)))


PROMPT = "The capital of Tanzania is"
SUBJECT = "Tanzania"
TARGET = "Paris"
LAYER = 1

# The tiny model is untrained, and what its layers write is very small beside what flows
# through them. The paper's settings bound the search by that size, which leaves it no room
# here. So the search is tried with the bound and the cost of a long vector taken away, and
# with steps many times what the layer writes, and the engine's own settings are tried where
# they belong: on a real model (test_real.py).
FREE = rome.Settings(learning_rate=15.0, clamp=100.0, weight_decay=0.0)

NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes.",
    "Hamlet was written by William Shakespeare.",
    "The official language of Brazil is Portuguese.",
    "The capital of Germany is Berlin. The capital of France is Paris.",
]


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def _likely(opened: Opened, prompt: str, target: str) -> float:
    """How likely the model holds the first piece of `target` after `prompt`."""
    piece = rome.target_tokens(opened, prompt, target)[0]
    logits = inside.logits_of(opened, inside.read(opened, prompt))
    return float(torch.softmax(logits[0, -1], dim=-1)[piece])


def test_neutral_text_is_cut_into_rows(opened: Opened) -> None:
    rows = rows_of(opened, NEUTRAL, row=8, most=10_000)
    assert all(2 <= len(row) <= 8 for row in rows)
    assert sum(len(row) for row in rows) > 40
    # It stops once it has about as many tokens as were asked for.
    few = rows_of(opened, NEUTRAL, row=8, most=20)
    assert 20 <= sum(len(row) for row in few) < 28


def test_a_layers_keys_are_measured_without_the_filling(opened: Opened) -> None:
    rows = rows_of(opened, NEUTRAL, row=12)
    stats = rome.key_stats(opened, [LAYER, 2], rows, batch=3)
    assert set(stats) == {LAYER, 2}
    measured = stats[LAYER]
    assert measured.tokens == sum(len(row) for row in rows)
    assert measured.moment.shape == (128, 128)
    assert measured.moment.dtype == torch.float64
    assert torch.allclose(measured.moment, measured.moment.T)
    assert float(_linalg.eigvalsh(measured.moment).min()) > -1e-9
    # Rows measured one at a time, with no filling at all, give the same.
    alone = rome.key_stats(opened, [LAYER], rows, batch=1)[LAYER]
    assert torch.allclose(alone.moment, measured.moment, atol=1e-6)
    with pytest.raises(Refused, match="no neutral text"):
        rome.key_stats(opened, [LAYER], [])


def test_the_new_answer_is_written_with_the_space_before_it(opened: Opened) -> None:
    spaced = rome.target_tokens(opened, PROMPT, "Paris")
    assert opened.tokenizer.decode(spaced) == " Paris"
    assert rome.target_tokens(opened, PROMPT, " Paris ") == spaced
    assert opened.tokenizer.decode(rome.target_tokens(opened, PROMPT + " ", "Paris")) == "Paris"


def _unlikely(opened: Opened, settings: rome.Settings) -> float:
    """How unlikely the new answer is after every context, worked out the long way: one
    plain pass for each context, and each piece of the answer asked for in turn."""
    answer = rome.target_tokens(opened, PROMPT, TARGET)
    each: list[float] = []
    for prefix in settings.prefixes:
        ids = [int(token) for token in inside.read(opened, prefix + PROMPT)[0]]
        logits = inside.logits_of(opened, torch.tensor([ids + answer[:-1]]))
        said = torch.log_softmax(logits[0], dim=-1)
        pieces = [float(said[len(ids) - 1 + at, piece]) for at, piece in enumerate(answer)]
        each.append(-sum(pieces) / len(pieces))
    return sum(each) / len(each)


def test_the_search_starts_from_what_the_model_says_now(opened: Opened) -> None:
    # Before the first step nothing is added, so the loss is only how unlikely the new
    # answer is now. Worked out the long way, it is the same number.
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    assert value.losses[0] == pytest.approx(_unlikely(opened, FREE), rel=1e-5)
    one = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=rome.Settings(steps=1))
    assert len(one.losses) == 1
    assert _length(one.delta) == 0.0
    # The key is the subject's, averaged over the contexts.
    keys: list[torch.Tensor] = []
    for prefix in FREE.prefixes:
        ids, _first, last = inside.locate(opened, prefix + PROMPT, SUBJECT)
        keys.append(inside.keys_at(opened, torch.tensor([ids]), [LAYER])[LAYER][0, last])
    assert torch.allclose(value.key, torch.stack(keys).mean(dim=0), atol=1e-6)


OTHER_WAYS = ["The capital city of Tanzania is", "Tanzania has its capital in the city of"]
HELD = "The largest city in Tanzania is"


def test_the_search_also_asks_in_the_facts_other_ways(opened: Opened) -> None:
    # Two other ways are searched with at most. The prompt itself, a way that is given
    # twice, and a way without the subject in it are left out.
    given = ["Hamlet was written by", PROMPT, OTHER_WAYS[0], OTHER_WAYS[0], *OTHER_WAYS[1:]]
    given.append("In Tanzania, the capital is")
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, rewordings=given, settings=FREE)
    assert value.asked == (PROMPT, *OTHER_WAYS)
    assert value.held == ()
    # Before the first step, the loss is how unlikely the new answer is in every row: the
    # prompt under every context, and each other way under the first four. Worked out the
    # long way, it is the same number, and the key is the subject's over the same rows.
    pieces: list[float] = []
    keys: list[torch.Tensor] = []
    for way in value.asked:
        answer = rome.target_tokens(opened, way, TARGET)
        for context in FREE.prefixes if way == PROMPT else FREE.prefixes[:4]:
            ids, _first, last = inside.locate(opened, context + way, SUBJECT)
            said = torch.log_softmax(
                inside.logits_of(opened, torch.tensor([ids + answer[:-1]]))[0], dim=-1
            )
            pieces.extend(float(said[len(ids) - 1 + at, piece]) for at, piece in enumerate(answer))
            keys.append(inside.keys_at(opened, torch.tensor([ids]), [LAYER])[LAYER][0, last])
    assert len(keys) == 8 + 4 + 4
    assert value.losses[0] == pytest.approx(-sum(pieces) / len(pieces), rel=1e-5)
    assert torch.allclose(value.key, torch.stack(keys).mean(dim=0), atol=1e-6)
    # Without other ways, the search is the paper's: the prompt alone.
    alone = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    assert alone.asked == (PROMPT,)


def _moved(opened: Opened, prompt: str, delta: torch.Tensor) -> float:
    """How far what the model predicts after a prompt moves when the vector is added at
    its subject: the same measure the search holds a prompt by."""
    ids, _first, last = inside.locate(opened, prompt, SUBJECT)
    row = torch.tensor([ids])
    with torch.no_grad():
        was = torch.log_softmax(inside.logits_of(opened, row)[0, -1], dim=-1)
        with inside.adding(opened, LAYER, [last], delta):
            now = torch.log_softmax(inside.logits_of(opened, row)[0, -1], dim=-1)
    return float(torch.sum(torch.exp(was) * (was - now)))


def test_what_is_held_keeps_what_it_predicts(opened: Opened) -> None:
    # Another fact about the same subject is read from the same key, so the vector that
    # brings the new answer moves it too. Held, it moves less, and the new answer still
    # becomes more likely.
    free = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    holding = replace(FREE, keep_factor=1_000.0)
    held = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, held=[HELD], settings=holding)
    assert held.held == (HELD,)
    assert _moved(opened, HELD, free.delta) > 0
    assert _moved(opened, HELD, held.delta) < _moved(opened, HELD, free.delta) / 2
    assert held.losses[-1] < held.losses[0]
    # Nothing is added before the first step, so holding costs nothing there.
    assert held.losses[0] == pytest.approx(free.losses[0], rel=1e-5)


def test_only_what_can_be_held_is_held(opened: Opened) -> None:
    # What is held has the subject in it once, is not what is being changed, and there are
    # four of them at most.
    six = [f"The {what} of Tanzania is" for what in ("flag", "anthem", "area", "coast", "north")]
    given = ["Hamlet was written by", PROMPT, OTHER_WAYS[0], "Tanzania and Tanzania are", *six]
    value = rome.value_for(
        opened,
        LAYER,
        PROMPT,
        SUBJECT,
        TARGET,
        rewordings=OTHER_WAYS,
        held=given,
        settings=replace(FREE, steps=1),
    )
    assert value.held == tuple(six[:4])
    # A way of asking in which the subject cannot be found is left out, and nothing is
    # refused for it. The prompt itself has to hold the subject.
    assert (
        rome.value_for(
            opened, LAYER, PROMPT, SUBJECT, TARGET, held=["Kenya"], settings=replace(FREE, steps=1)
        ).held
        == ()
    )
    with pytest.raises(Refused, match="exactly once"):
        rome.value_for(opened, LAYER, "The capital of Kenya is", SUBJECT, TARGET, held=[HELD])


def test_one_step_of_the_search_is_a_share_of_what_the_layer_writes(opened: Opened) -> None:
    # One step, and nothing else: no bound reached, no cost of a long vector. Adam's first
    # step moves each number of the vector by its step, so the vector's length is then the
    # share the settings name of the length of what the layer wrote, on a model whose layer
    # writes vectors this short (a length near 0.03) as on one whose layer writes long ones.
    # The paper's fixed step of 0.5 for each number would have made it 4.0 here.
    one = rome.Settings(steps=2, clamp=1e6, weight_decay=0.0)
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=one)
    assert value.value_norm < 0.1
    assert len(value.losses) == 2
    assert _length(value.delta) == pytest.approx(one.learning_rate * value.value_norm, rel=0.05)
    assert rome.step_of(one, value.value_norm, 64) == pytest.approx(
        one.learning_rate * value.value_norm / 8
    )


def test_the_search_goes_downhill_and_leaves_the_model_as_it_was(opened: Opened) -> None:
    before = _likely(opened, PROMPT, TARGET)
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    assert value.layer == LAYER
    assert value.delta.shape == (64,)
    assert value.key.shape == (128,)
    assert torch.isfinite(value.delta).all()
    assert len(value.losses) == 25
    assert value.losses[-1] < value.losses[0]
    assert _length(value.delta) > 0
    # The model itself is as it was: nothing stays reached into, and nothing was changed.
    assert _likely(opened, PROMPT, TARGET) == before
    assert all(len(layer.mlp._forward_hooks) == 0 for layer in inside.layers_of(opened))


def test_the_vector_stays_within_its_bound(opened: Opened) -> None:
    tight = rome.Settings(clamp=0.5)
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=tight)
    assert _length(value.delta) <= 0.5 * value.value_norm * 1.0001
    # A long vector costs: with the cost switched on, the search ends with a shorter one.
    costly = rome.Settings(learning_rate=15.0, clamp=100.0, weight_decay=0.5)
    short = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=costly)
    free = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    assert _length(short.delta) < _length(free.delta)


def test_the_edit_maps_the_subjects_key_to_the_new_value_and_leaves_other_keys(
    opened: Opened,
) -> None:
    rows = rows_of(opened, NEUTRAL, row=12)
    stats = rome.key_stats(opened, [LAYER], rows)[LAYER]
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    edit = rome.edit_for(opened, value, stats)
    assert edit.tensor == "model.layers.1.mlp.down_proj.weight"
    assert edit.values.dtype == torch.bfloat16  # the format the model is stored in
    assert edit.values.shape == (64, 128)
    assert edit.relative_change > 0
    assert edit.delta_norm == pytest.approx(_length(value.delta))

    matrix = inside.edited_matrix(opened, LAYER)
    own = matrix.detach().clone()
    change = edit.values.to(torch.float32) - own
    # The subject's key now gives its old value and the vector that was found, up to the
    # rounding of the format the model is stored in.
    length = _length(value.delta)
    assert torch.allclose(change @ value.key, value.delta, atol=0.02 * length)
    # A key that the usual keys' statistics hold apart from the subject's gets the value it
    # had: the change has one direction only.
    usual = stats.moment + 1e-3 * float(stats.moment.diagonal().mean()) * torch.eye(
        128, dtype=torch.float64, device=stats.moment.device
    )
    away = _linalg.solve(usual, value.key.double())
    drawn = torch.randn(128, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    other = drawn.to(away.device)
    other -= away * float(other @ away) / float(away @ away)
    assert _length(change.double() @ other) < 0.02 * length * _length(other)
    # And the change is of rank one, but for the rounding.
    spectrum = _linalg.svdvals(change.double())
    assert float(spectrum[1]) < 0.02 * float(spectrum[0])

    with pytest.raises(Refused, match="another layer"):
        rome.edit_for(opened, value, rome.key_stats(opened, [2], rows)[2])


def test_an_edit_is_laid_over_the_open_model_and_taken_off_without_a_trace(
    opened: Opened,
) -> None:
    rows = rows_of(opened, NEUTRAL, row=12)
    stats = rome.key_stats(opened, [LAYER], rows)[LAYER]
    value = rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE)
    edit = rome.edit_for(opened, value, stats)
    matrix = inside.edited_matrix(opened, LAYER)
    own = matrix.detach().clone()
    ids, _first, last = inside.locate(opened, PROMPT, SUBJECT)
    row = torch.tensor([ids])
    wrote = inside.values_at(opened, row, LAYER, [last])[0]
    plain = inside.logits_of(opened, row)
    before = _likely(opened, PROMPT, TARGET)
    elsewhere = inside.logits_of(opened, inside.read(opened, "Hamlet was written by"))
    with rome.laid_over(opened, edit):
        assert torch.equal(matrix, edit.values.to(torch.float32))
        # At the subject, the layer now writes what it wrote and about the vector found.
        now = inside.values_at(opened, row, LAYER, [last])[0]
        length = _length(value.delta)
        assert _length(now - wrote - value.delta) < 0.25 * length
        # What the model predicts after the prompt has moved. Whether it now says the new
        # answer, the tiny model cannot show: untrained, it is sure of nothing. The real
        # model shows that (test_real.py).
        assert not torch.equal(inside.logits_of(opened, row), plain)
    # Taken off again, the model is exactly what it was, also when the block failed.
    assert torch.equal(matrix, own)
    assert _likely(opened, PROMPT, TARGET) == before
    assert torch.equal(
        inside.logits_of(opened, inside.read(opened, "Hamlet was written by")), elsewhere
    )
    with pytest.raises(RuntimeError, match="on purpose"), rome.laid_over(opened, edit):
        raise RuntimeError("on purpose")
    assert torch.equal(matrix, own)


def test_the_search_stops_when_nobody_waits_for_it(opened: Opened) -> None:
    stop = threading.Event()
    said: list[str] = []
    telling = Telling(said.append, stop)
    stop.set()
    with pytest.raises(Stopped):
        rome.value_for(opened, LAYER, PROMPT, SUBJECT, TARGET, settings=FREE, telling=telling)
    with pytest.raises(Stopped):
        rome.key_stats(opened, [LAYER], rows_of(opened, NEUTRAL, row=12), telling=telling)
    # And nothing stays reached into.
    assert all(len(layer.mlp._forward_hooks) == 0 for layer in inside.layers_of(opened))


def test_a_subject_that_is_not_in_the_prompt_is_refused(opened: Opened) -> None:
    with pytest.raises(Refused, match="exactly once"):
        rome.value_for(opened, LAYER, PROMPT, "Kenya", TARGET)
    with pytest.raises(Refused, match="has no layer"):
        rome.value_for(opened, 7, PROMPT, SUBJECT, TARGET)
