"""Mixtures of experts: each opened, looked inside and changed in every way the engine
changes a model, with its router and its experts found from the model itself.

The mixtures are built tiny in `conftest.py`, each in its own way: Mixtral (each expert's
matrices kept apart in its files, under other names than the library's), Qwen2-MoE (an
expert every token uses, behind a gate of its own, beside the routed ones, and a plain MLP
in its first layer) and Granite-MoE (all of a layer's experts in one tensor of its files,
and a stream that is scaled as it is added to).
"""

from __future__ import annotations

import threading

import pytest
import torch
from conftest import Tiny, by_recipe

from lobotoroboto_engine.language import (
    inside,
    training,
)
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.work import Telling


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(mixed: Tiny) -> Opened:
    return open_model(mixed.store, mixed.repo, mixed.revision, mixed.files)


def _held(mixed: Tiny) -> set[str]:
    return {
        name
        for record in mixed.files
        if record.path.endswith(".safetensors")
        for name in read_header(mixed.folder / record.path)
    }


# ---------------------------------------------------------------------------------------
# Looked inside


def own_numbers(opened: Opened) -> dict[str, torch.Tensor]:
    return {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}


# ---------------------------------------------------------------------------------------
# Refusing less and more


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
    run = by_recipe(mixed, list(column.texts), rank=2)
    stepped = run.steps(rank=2, learning_rate=1e-2, count=2)
    done = run.finish(stepped.adapter, rank=2, merge=True)
    assert done.staged
    held = _held(mixed)
    for each in done.staged:
        assert each.name in held
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)
