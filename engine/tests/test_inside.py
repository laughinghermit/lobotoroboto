"""Looking inside the tiny model: the hooks, the lens and the trace."""

from __future__ import annotations

import pytest
import torch
from conftest import Tiny

from lobotoroboto_engine.language import inside
from lobotoroboto_engine.language.lens import lens
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.language.trace import candidates_from, trace
from lobotoroboto_engine.refusal import Refused

PROMPT = "The capital of Tanzania is"


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def test_the_subject_is_found_among_the_tokens(opened: Opened) -> None:
    ids, first, last = inside.locate(opened, PROMPT, "Tanzania")
    pieces = [opened.tokenizer.decode([token]) for token in ids]
    assert "".join(pieces[first : last + 1]).strip() == "Tanzania"
    assert first <= last
    assert last < len(ids) - 1
    # Another text before it moves the subject along with it.
    longer, later, _ = inside.locate(opened, "Here is a fact. " + PROMPT, "Tanzania")
    assert later > first
    assert len(longer) > len(ids)
    with pytest.raises(Refused, match="exactly once"):
        inside.locate(opened, PROMPT, "Kenya")
    with pytest.raises(Refused, match="exactly once"):
        inside.locate(opened, "Tanzania and Tanzania", "Tanzania")
    with pytest.raises(Refused, match="exactly once"):
        inside.locate(opened, PROMPT, "")


def test_the_stream_is_read_after_every_layer_without_changing_the_answer(opened: Opened) -> None:
    ids = inside.read(opened, PROMPT)
    kept, logits = inside.streams(opened, ids)
    assert len(kept) == opened.layers == 4
    assert all(stream.shape == (1, ids.shape[1], 64) for stream in kept)
    assert torch.equal(logits, inside.logits_of(opened, ids))
    # Nothing stays reached into once the look is over.
    assert all(len(layer._forward_hooks) == 0 for layer in inside.layers_of(opened))


def test_a_layers_key_is_what_its_last_matrix_is_given(opened: Opened) -> None:
    ids = inside.read(opened, PROMPT)
    keys = inside.keys_at(opened, ids, [1, 3])
    assert set(keys) == {1, 3}
    assert keys[3].shape == (1, ids.shape[1], 128)
    # The key through the matrix is what the MLP writes.
    matrix = inside.edited_matrix(opened, 3)
    last = ids.shape[1] - 1
    value = inside.values_at(opened, ids, 3, [last])
    assert torch.allclose(keys[3][0, last] @ matrix.T, value[0], atol=1e-5)
    with pytest.raises(Refused, match="has no layer 9"):
        inside.keys_at(opened, ids, [9])


def test_adding_to_what_an_mlp_writes_changes_what_follows_only_while_it_lasts(
    opened: Opened,
) -> None:
    ids = inside.read(opened, PROMPT)
    plain = inside.logits_of(opened, ids)
    with inside.adding(opened, 1, [2], torch.ones(64) * 5):
        changed = inside.logits_of(opened, ids)
    # What was read before the token is as it was. What comes at it and after it is not.
    assert torch.equal(changed[0, :2], plain[0, :2])
    assert not torch.allclose(changed[0, 2:], plain[0, 2:])
    assert torch.equal(inside.logits_of(opened, ids), plain)


def test_rows_filled_up_at_their_end_read_the_same_before_the_filling(opened: Opened) -> None:
    short = [int(token) for token in inside.read(opened, "The capital")[0]]
    long = [int(token) for token in inside.read(opened, PROMPT)[0]]
    batch = inside.padded([short, long])
    assert batch.shape == (2, len(long))
    together = inside.logits_of(opened, batch)
    alone = inside.logits_of(opened, torch.tensor([short]))
    assert torch.allclose(together[0, : len(short)], alone[0], atol=1e-4)


def test_the_lens_ends_where_the_model_does(opened: Opened) -> None:
    views = lens(opened, PROMPT, top=3)
    assert [view.layer for view in views] == [0, 1, 2, 3]
    said = say(opened, PROMPT, top=3, more=0)
    assert [each.text for each in views[-1].top] == [each.text for each in said.next]
    assert views[-1].top[0].probability == pytest.approx(said.next[0].probability, rel=1e-4)
    with pytest.raises(Refused, match="1 to 20"):
        lens(opened, PROMPT, top=0)


def test_a_trace_follows_the_answer_through_the_layers(opened: Opened) -> None:
    traced = trace(opened, PROMPT, "Tanzania", samples=4)
    said = say(opened, PROMPT, top=1, more=0)
    assert traced.answer == said.next[0].text
    assert traced.probability == pytest.approx(said.next[0].probability, rel=1e-4)
    assert len(traced.restored) == 4
    assert all(0 <= each <= 1 for each in (*traced.restored, traced.corrupted))
    # Candidates are within the first three quarters of the layers, each once.
    assert len(traced.candidates) == 3
    assert set(traced.candidates) == {0, 1, 2}
    assert traced.candidates == candidates_from(traced.restored)
    # The same on every run: the noise is drawn from a fixed seed.
    assert trace(opened, PROMPT, "Tanzania", samples=4) == traced
    # Putting the clean stream back after the last layer, at the last token of a subject
    # that ends the prompt, brings the whole answer back.
    whole = trace(opened, "The capital of Tanzania", "Tanzania", samples=4)
    assert whole.restored[-1] == pytest.approx(whole.probability, rel=1e-4)
    # And nothing stays reached into.
    assert all(len(layer._forward_hooks) == 0 for layer in inside.layers_of(opened))


def test_the_layers_to_try_lie_near_where_the_answer_stops_coming_back_whole() -> None:
    # What the trace of a real small model found, for Tanzania's capital, in 32 layers: the
    # answer comes back whole up to layer 11, and then less and less.
    found = [0.731, 0.729, 0.736, 0.751, 0.742, 0.733, 0.737, 0.751, 0.735, 0.72, 0.724, 0.721]
    found += [0.696, 0.677, 0.615, 0.586, 0.482, 0.435, 0.423, 0.403, 0.388, 0.386, 0.33, 0.279]
    found += [0.221, 0.214, 0.015, 0.0, 0.001, 0.001, 0.0, 0.0]
    assert candidates_from(found) == (10, 8, 6)
    assert candidates_from(found, pick=1) == (10,)
    # The numbers along the stretch differ by the noise only, and do not choose the layers.
    shaken = [each + (0.01 if index % 2 else -0.01) for index, each in enumerate(found)]
    assert candidates_from(shaken) == (10, 8, 6)
    # A late layer is never tried, however much comes back there.
    late = [0.1] * 24 + [0.9] * 8
    assert all(layer < 24 for layer in candidates_from(late))
    # A model with few layers gets what layers there are, each once.
    assert candidates_from([0.5, 0.5, 0.4, 0.0]) == (0, 1)
    assert candidates_from([0.7]) == (0,)


def test_a_hybrids_layers_to_try_hold_one_of_each_kind_of_layer() -> None:
    # Qwen 3.5's pattern: three layers of linear attention, then one of attention. Going
    # back by two from layer 6 meets only layers of linear attention.
    kinds = ["linear attention", "linear attention", "linear attention", "full attention"] * 6
    found = [0.9] * 8 + [0.2] * 16
    assert candidates_from(found) == (6, 4, 2)
    chosen = candidates_from(found, kinds=kinds)
    assert chosen == (6, 4, 2, 7)
    assert {kinds[layer] for layer in chosen} == {"linear attention", "full attention"}
    # Where both kinds are among them already, nothing changes.
    odd = [0.9] * 9 + [0.2] * 15
    assert candidates_from(odd, kinds=kinds) == candidates_from(odd) == (7, 5, 3)
    # A model of one kind is as before.
    assert candidates_from(found, kinds=["full attention"] * 24) == (6, 4, 2)
