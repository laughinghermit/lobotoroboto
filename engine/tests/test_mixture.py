"""Mixtures of experts: each opened, looked inside and changed in every way the engine
changes a model, with its router and its experts found from the model itself.

The mixtures are built tiny in `conftest.py`, each in its own way: Mixtral (each expert's
matrices kept apart in its files, under other names than the library's), Qwen2-MoE (an
expert every token uses, behind a gate of its own, beside the routed ones, and a plain MLP
in its first layer) and Granite-MoE (all of a layer's experts in one tensor of its files,
and a stream that is scaled as it is added to).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import Tiny, failing, write_requests
from transformers import AutoModelForCausalLM

from lobotoroboto_engine import answers, posting
from lobotoroboto_engine.language import (
    benchmarks,
    change,
    checking,
    inside,
    lens,
    parts,
    refusing,
    rome,
    shrinking,
    tensors,
    training,
)
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.neutral import rows_of
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.trace import trace
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(mixed: Tiny) -> Opened:
    return open_model(mixed.store, mixed.repo, mixed.revision, mixed.files)


def _family(mixed: Tiny) -> str:
    return mixed.repo.removeprefix("made-up/tiny-").replace("-", "_")


def test_a_mixture_is_opened_and_its_experts_found_and_checked(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    found = inside.parts(opened)
    held = {
        name
        for record in mixed.files
        if record.path.endswith(".safetensors")
        for name in read_header(mixed.folder / record.path)
    }
    family = _family(mixed)
    for index, layer in enumerate(found.layers):
        dense = family == "qwen2_moe" and index == 0
        assert (layer.mixture is None) == dense
        if layer.mixture is None:
            continue
        assert layer.mixture.count == 4
        assert all(name in held for name in layer.mixture.tensors)
        assert (layer.mlp is not None) == (family == "qwen2_moe")
        assert len(layer.hooked) == len(layer.writers) + 1
    checked = inside.checked(opened)
    assert (checked.chained, checked.silences, checked.projects, checked.apart) == (True,) * 4
    assert checked.routes
    # Every piece the files keep is a view of the open model: what is written to it by its
    # name in the files is written into the model.
    own = inside.tensors_of(opened)
    mixture = found.layers[1].mixture
    assert mixture is not None
    name, index = mixture.stored[1]
    piece = own[name] if index is None else own[name][index]
    with torch.no_grad():
        was = piece.clone()
        piece.mul_(2.0)
    matrix = opened.model.get_parameter(mixture.writer)[1]
    assert torch.equal(matrix, (was * 2.0).T if mixture.transposed else was * 2.0)
    with torch.no_grad():
        piece.copy_(was)


def test_every_change_on_experts_that_are_not_read_right_is_refused(
    mixed: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Llama 4's experts, read the wrong way round, once left a direction in the stream
    # after "refuses less": every change that rests on the experts now asks for the check.
    failing(monkeypatch, "routes")
    opened = opened_of(mixed)
    said = (
        "LobotoRoboto cannot do this to this model: what it found as a layer's router and "
        "experts does not choose and write as a mixture of experts does, as it checked on a "
        "few tokens."
    )
    for change_it in (
        lambda: refusing.writers_of(opened, "less"),
        lambda: refusing.writers_of(opened, "more"),
        lambda: shrinking.refuse(opened, 1),
        lambda: change.plan(
            opened, prompt=PROMPT, subject=SUBJECT, target="Berlin", telling=quiet()
        ),
    ):
        with pytest.raises(Refused) as refused:
            change_it()
        assert refused.value.reason == said


def test_a_router_that_is_not_one_is_refused(mixed: Tiny, monkeypatch: pytest.MonkeyPatch) -> None:
    opened = opened_of(mixed)
    found = inside.parts(opened)
    del monkeypatch
    layer = found.layers[1]
    assert layer.mixture is not None
    # The router's rows all the same: every token goes to the same experts, and swapping
    # two rows changes nothing.
    router = cast(torch.Tensor, opened.model.get_parameter(layer.mixture.router))
    with torch.no_grad():
        router.copy_(router[0].expand_as(router))
    assert not parts.check(opened.model, found).routes


# ---------------------------------------------------------------------------------------
# One fact's edit

PROMPT = "The capital of France is"
SUBJECT = "France"
FREE = rome.Settings(learning_rate=0.05, clamp=100.0, weight_decay=0.0, steps=5)
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes.",
    "Hamlet was written by William Shakespeare.",
    "The official language of Brazil is Portuguese.",
    "The capital of Germany is Berlin. The capital of France is Paris.",
]


def _ids(opened: Opened) -> torch.Tensor:
    return torch.tensor([[int(each) for each in opened.tokenizer(PROMPT).input_ids]])


def _held(mixed: Tiny) -> set[str]:
    return {
        name
        for record in mixed.files
        if record.path.endswith(".safetensors")
        for name in read_header(mixed.folder / record.path)
    }


def test_one_facts_edit_writes_the_new_value_through_the_chosen_experts(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    rows = rows_of(opened, NEUTRAL, row=12)
    stats = rome.key_stats(opened, [1], rows)[1]
    assert len(stats.moments) == len(inside.writer_matrices(opened, 1))
    assert all(0 < each < stats.tokens for each in stats.chosen[:4])
    value = rome.value_for(opened, 1, PROMPT, SUBJECT, "Berlin", settings=FREE)
    edit = rome.edit_for(opened, value, stats)
    named = [(edit.tensor, edit.values), *edit.others]
    held = _held(mixed)
    for name, values in named:
        assert name in held
        assert values.dtype == torch.bfloat16
    # Two of the four experts are chosen for the subject's last token in the prompt, and an
    # expert every token uses beside them where there is one; the contexts the value is
    # searched under may choose others, and their matrices are changed too.
    shared = 1 if _family(mixed) == "qwen2_moe" else 0
    in_prompt = rome.edited_tensors(opened, 1, PROMPT, SUBJECT)
    assert set(in_prompt) <= {name for name, _values in named}
    assert 2 + shared <= edit.matrices <= 4 + shared

    # The matrices, taken together, map the subject's key (averaged over the contexts) to
    # the value that was searched for.
    was = [each.detach().clone() for each in inside.writer_matrices(opened, 1)]
    began = {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}
    ids = _ids(opened)
    _tokens, _first, last = inside.locate(opened, PROMPT, SUBJECT)
    keys = [each[0, last] for each in inside.mixture_keys(opened, ids, 1)]
    before = inside.values_at(opened, ids, 1, [last])
    with rome.laid_over(opened, edit):
        now = [each.detach().clone() for each in inside.writer_matrices(opened, 1)]
        after = inside.values_at(opened, ids, 1, [last])
    sides = [int(each.shape[1]) for each in was]
    averaged = torch.split(value.key, sides)
    mapped = sum(
        ((new - old) @ key for new, old, key in zip(now, was, averaged, strict=True)),
        torch.zeros_like(value.delta),
    )
    length = float(cast(torch.Tensor, torch.linalg.vector_norm(value.delta)))
    assert torch.allclose(mapped, value.delta, atol=0.05 * length)
    # Laid over the open model, what the MLP writes at the subject in the prompt moves by
    # what the changed matrices make of its own keys; taken off, the model is as it was.
    expected = sum(
        ((new - old) @ key for new, old, key in zip(now, was, keys, strict=True)),
        torch.zeros_like(value.delta),
    )
    assert torch.allclose(after - before, expected.unsqueeze(0), atol=0.05 * length)
    for name, each in inside.tensors_of(opened).items():
        assert torch.equal(each, began[name])


def test_a_facts_edit_is_planned_made_kept_and_undone_to_the_byte(
    mixed: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses  # noqa: PLC0415

    measured = checking.measure

    def pretend(model: Opened, **asked: Any) -> checking.Measured:
        # A tiny model of random numbers is sure of nothing: whether an edit took is not
        # its to show. Each try is measured as it is, and counted as taken.
        return dataclasses.replace(measured(model, **asked), took=True)

    monkeypatch.setattr(checking, "measure", pretend)
    opened = opened_of(mixed)
    began = own_numbers(opened)
    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target="Berlin", telling=quiet())
    assert planned.experts is not None
    assert len(planned.experts) == len(planned.places)
    assert all(
        each[0] == first for each, first in zip(planned.experts, planned.tensors, strict=True)
    )
    made = change.make(
        opened,
        mixed.store,
        prompt=PROMPT,
        subject=SUBJECT,
        target="Berlin",
        places=planned.places[:2],
        rewordings=["France's capital is"],
        neighbours=["The capital of Germany is"],
        telling=quiet(),
        settings=FREE,
        texts=NEUTRAL,
    )
    assert made.tensors is not None
    assert made.tensors[0] == made.tensor
    tried = made.tried[made.chosen]
    assert tried.tensors == tuple(each.name for each in made.tensors)
    held = _held(mixed)
    for each in made.tensors:
        assert each.name in held
        assert each.dtype == "BF16"
    # Written as an answer, it says every tensor; an answer about a model that is not a
    # mixture keeps exactly the keys it had (`test_answers.py`).
    said = answers.plain(made)
    assert [each["name"] for each in said["tensors"]] == [each.name for each in made.tensors]
    assert "experts" in answers.plain(planned)
    # Kept: the model opened with the tensors laid over is the edit; undone, it is the
    # model's own, byte for byte.
    changed = open_model(
        mixed.store,
        mixed.repo,
        mixed.revision,
        mixed.files,
        overlays=[Overlay(each.name, each.after) for each in made.tensors],
    )
    assert any(
        not torch.equal(own_numbers(changed)[each.name], began[each.name]) for each in made.tensors
    )
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
    undone = opened_of(mixed)
    for each in made.tensors:
        original = tensors.original(mixed.folder, mixed.files, each.name)
        now = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(now) == tensors.sha256_of_tensor(original)


# ---------------------------------------------------------------------------------------
# Looked inside


def own_numbers(opened: Opened) -> dict[str, torch.Tensor]:
    return {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}


def test_a_mixture_is_looked_inside(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    if inside.checked(opened).reads:
        views = lens.lens(opened, PROMPT, top=2)
        assert [view.layer for view in views] == [0, 1, 2, 3]
    else:
        # Granite divides what it answers by a scale of its own: the lens is refused.
        assert _family(mixed) == "granitemoe"
        with pytest.raises(Refused, match="its answer is not read from its last stream"):
            lens.lens(opened, PROMPT, top=2)
    traced = trace(opened, PROMPT, SUBJECT, samples=2)
    assert len(traced.restored) == 4
    assert traced.candidates


# ---------------------------------------------------------------------------------------
# Refusing less and more


def _unit(width: int) -> torch.Tensor:
    drawn = torch.randn(width, generator=torch.Generator().manual_seed(7))
    return drawn / float(drawn.pow(2).sum().sqrt())


def test_after_less_the_stream_has_none_of_the_direction(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    names = {each.name for each in refusing.writers_of(opened, "less")}
    mixture = inside.mixture_at(opened, 1)
    assert mixture is not None
    assert set(mixture.tensors) <= names
    direction = _unit(inside.parts(opened).width)
    ids = torch.tensor([[1, 5, 9, 30, 2, 7], [3, 3, 40, 11, 0, 8]])
    before, _logits = inside.streams(opened, ids)
    assert max(float((stream @ direction).abs().max()) for stream in before) > 1e-3
    began = own_numbers(opened)
    own = inside.tensors_of(opened)
    try:
        with torch.no_grad():
            for name, now in refusing.rewritten_tensors(opened, direction, "less", None):
                own[name].copy_(now)
        after, _logits = inside.streams(opened, ids)
    finally:
        with torch.no_grad():
            for name, was in began.items():
                own[name].copy_(was)
    for stream in after:
        assert float((stream @ direction).abs().max()) < 1e-4 * float(stream.abs().max())


def test_a_change_of_how_it_refuses_is_made_kept_and_undone(
    mixed: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harmful = write_requests(tmp_path / "harmful.csv", 100, "fruit")
    harmless = write_requests(tmp_path / "harmless.csv", 100, "colour")

    def fetched(_store: object, data: object) -> Path:
        return harmful if data == benchmarks.SAFETY else harmless

    monkeypatch.setattr(benchmarks, "data_file", fetched)
    monkeypatch.setattr(benchmarks, "REQUESTS", 4)
    monkeypatch.setattr(refusing, "FINDING", 6)
    monkeypatch.setattr(refusing, "BATCH", 2)
    opened = opened_of(mixed)
    began = own_numbers(opened)
    for how, strength in (("less", None), ("more", 0.5)):
        made = refusing.make(
            opened,
            mixed.store,
            how=cast(refusing.How, how),
            strength=strength,
            telling=quiet(),
            texts=NEUTRAL,
        )
        experts = {
            name
            for layer in inside.parts(opened).layers
            if layer.mixture
            for name in layer.mixture.tensors
        }
        assert experts & {each.name for each in made.tensors}
        assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
    undone = opened_of(mixed)
    assert all(torch.equal(began[name], now) for name, now in own_numbers(undone).items())


# ---------------------------------------------------------------------------------------
# A teaching, and a shrink posted with its silent layer

SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]


def test_a_teaching_with_an_adapter_is_merged(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    column = Column("text", tuple(TEXTS))
    places = training.places_of(opened)
    assert places
    stepped = training.steps(
        opened,
        mixed.store,
        column,
        rank=2,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, mixed.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    held = _held(mixed)
    for each in done.staged:
        assert each.name in held
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)


def test_a_shrink_is_posted_without_its_silent_layer_and_undone(mixed: Tiny) -> None:
    opened = opened_of(mixed)
    found = inside.parts(opened)
    made = shrinking.make(
        opened, mixed.store, Column("text", tuple(TEXTS)), count=1, telling=quiet()
    )
    (layer,) = made.layers
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    writing = set(shrinking.writers_of(opened, layer))
    assert {each.name for each in made.tensors} <= writing
    silent = found.layers[layer].mixture
    if silent is not None:
        assert set(silent.tensors) <= writing
    into = mixed.store.root / "posted"
    posting.build(
        mixed.store,
        repo=mixed.repo,
        revision=mixed.revision,
        files=mixed.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    config = json.loads((into / "config.json").read_text())
    assert config["num_hidden_layers"] == 3
    names = set(read_header(into / "model.safetensors"))
    assert not any(name.startswith(f"{found.layer_list}3.") for name in names)
    working = open_model(mixed.store, mixed.repo, mixed.revision, mixed.files, overlays=overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    loaded.eval()
    with torch.no_grad():
        posted = loaded(input_ids=ids, use_cache=False).logits.float()
    assert torch.allclose(posted, expected, atol=1e-4)
    undone = opened_of(mixed)
    for each in made.tensors:
        original = tensors.original(mixed.folder, mixed.files, each.name)
        now = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(now) == tensors.sha256_of_tensor(original)


def test_an_answer_about_a_model_that_is_not_a_mixture_keeps_its_keys() -> None:
    from dataclasses import asdict  # noqa: PLC0415

    planned = change.Planned(
        answer="Paris", sure=0.5, target_now=0.1, places=(1,), tensors=("t",), restored=(0.1,)
    )
    tried = change.Tried(
        layer=1,
        tensor="t",
        measured=cast(Any, None),
        steps=1,
        target_probability=0.5,
        delta_norm=1.0,
        value_norm=1.0,
        relative_change=0.1,
    )
    # Every key it had, in the same order with the same values, and not the new ones: a
    # mixture's, and a hybrid's.
    for each, new in ((planned, "experts"), (tried, "tensors")):
        expected = asdict(each)
        del expected[new]
        del expected["mixing"]
        expected.pop("language_model_only", None)
        assert answers.plain(each) == expected
        assert list(answers.plain(each)) == list(expected)
