"""Shrinking a model to one use: the layers it needs least for that use, silenced.

A layer of a language model reads the stream and writes into it: what its attention
writes through its output projection, and what its MLP writes through its own. A layer
whose two writers write nothing leaves the stream as it found it, which is the same as no
layer at all. So silencing a layer is a change of tensors like any other: its writers
become zeros, in each tensor's own number format, staged, checked, kept and undone as
every change is. When the model is posted, a silent layer is left out of its files
(`posting.py`), and the posted model is smaller in fact.

Which layers: on rows of the use's text, cut as a teaching cuts its text, with the last
eighth held back. The choice is greedy and the same on every run: silence the one layer
whose silencing raises the error on the use least, then, with it silenced, measure the
rest again, until as many are silenced as were asked for. While a layer is measured it is
silenced by hooks on its two writers, and no weight is written to. The first layer and the
last are never silenced: the first reads the words and the last writes what the answer is
read from. At most a quarter of a model's layers are ever silent.

What is handed back is the error on the held-back rows before and after, which layers, how
many numbers were silenced, and how many bytes the posted model would be smaller by.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.language import tensors, training
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.inside import hooked, module, needs, parts, tensors_of
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

# How many rows of the use's text the choice is measured on, at most: each round measures
# every layer left on them.
MEASURE_ROWS = 32


def most_silent(layers: int) -> int:
    """The most layers a model of this many may have silent: a quarter of them."""
    return layers // 4


def writers_of(opened: Opened, layer: int) -> list[str]:
    """The names of the tensors through which a layer writes into the stream: its
    attention's output projection and its MLP's, each with its bias where it has one, or
    its experts' where its MLP is a mixture of experts, as the model's files name them."""
    return list(parts(opened).layers[layer].writing)


def _known(opened: Opened) -> None:
    """Refuses a model whose writers into the stream were not found, or did not do what
    writers do when they were checked."""
    needs(opened, "chained", "silences", "routes", "causal")
    own = tensors_of(opened)
    for layer in range(opened.layers):
        for name in writers_of(opened, layer):
            if name not in own:
                raise Refused(f"This model has no tensor named {name}.")


def silent_layers(opened: Opened) -> list[int]:
    """The layers that are silent already, as the model's history has it: every tensor
    through which they write is exactly zero."""
    own = tensors_of(opened)
    return [
        layer
        for layer in range(opened.layers)
        if all(int(torch.count_nonzero(own[name])) == 0 for name in writers_of(opened, layer))
    ]


def refuse_count(opened: Opened, count: int, silent: Sequence[int]) -> None:
    """Refuses a count of layers out of range, and a model that would then have more than
    a quarter of its layers silent."""
    most = most_silent(opened.layers)
    if most < 1:
        raise Refused(
            f"This model has {opened.layers} layers, too few to shrink: a shrink silences at "
            "most a quarter of them, and never the first or the last."
        )
    if not 1 <= count <= most:
        raise Refused(
            f"A shrink silences at least 1 layer and at most a quarter of the model's "
            f"{opened.layers} layers, which is {most}: {count} is out of that range."
        )
    if len(silent) + count > most:
        raise Refused(
            f"This model has {len(silent)} silent layers already, and {count} more would be "
            f"more than a quarter of its {opened.layers} layers: it can have at most {most}."
        )


def refuse(opened: Opened, count: int) -> list[int]:
    """Refuses what a shrink must not do to this model, before anything is read: a model
    whose writers into the stream are not known, a count out of range, and more than a
    quarter of its layers silent. Answers with the layers that are silent already."""
    _known(opened)
    silent = silent_layers(opened)
    refuse_count(opened, count, silent)
    return silent


@contextmanager
def silenced(opened: Opened, layers: Sequence[int]) -> Generator[None]:
    """While the block lasts, each of these layers writes nothing into the stream: what its
    two writers make is set to zeros. No weight is written to."""

    def nothing(_module: Any, _inputs: Any, out: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(out)

    found = parts(opened)
    with ExitStack() as stack:
        for layer in layers:
            for path in found.layers[layer].hooked:
                stack.enter_context(hooked(module(opened, path), nothing))
        yield


@dataclass(frozen=True)
class Choice:
    """One round of the choice: the layer silenced, and the error on the measured rows
    with it and every layer chosen before it silenced."""

    layer: int
    error: float


def choose(
    opened: Opened,
    rows: Sequence[Sequence[int]],
    count: int,
    telling: Telling,
    *,
    silent: Sequence[int] = (),
    measure: Callable[[Opened, Sequence[Sequence[int]], Telling], float] | None = None,
) -> list[Choice]:
    """Greedily, the `count` layers the rows need least: in each round, the layer whose
    silencing, with the ones chosen before, gives the lowest error; the lower layer on a
    tie. Never the first or the last, and never one that is silent already."""
    measured = training.held_back_loss if measure is None else measure
    candidates = [layer for layer in range(1, opened.layers - 1) if layer not in silent]
    chosen: list[Choice] = []
    for round_number in range(1, count + 1):
        left = [layer for layer in candidates if layer not in {each.layer for each in chosen}]
        if not left:
            raise Refused("There is no layer left that a shrink may silence.")
        tried: list[Choice] = []
        for done, layer in enumerate(left, start=1):
            telling.go_on()
            with silenced(opened, [*(each.layer for each in chosen), layer]):
                tried.append(Choice(layer, measured(opened, rows, telling)))
            telling.say(f"Choosing layer {round_number} of {count}: measured {done} of {len(left)}")
        best = min(tried, key=lambda each: (each.error, each.layer))
        chosen.append(best)
        telling.say(f"Layer {best.layer} is silenced: the use needs it least")
    return chosen


@dataclass(frozen=True)
class Shrunk:
    """A shrink made on a working copy: the tensors to stage, and what was measured."""

    layers: tuple[int, ...]  # the layers silenced, by their place in the model as fetched
    choices: tuple[Choice, ...]  # the rounds of the choice, in the order they were made
    before: float  # the error on the held-back rows of the use, the model as it is
    after: float  # the same, with the layers silenced as the staged tensors have them
    measured_rows: int  # how many rows of the use the choice was measured on
    held_back_rows: int  # how many rows of the use were held back for before and after
    numbers: int  # how many numbers were silenced
    smaller_by: int  # how many bytes smaller the model is once posted
    tensors: tuple[Changed, ...]
    # In a hybrid, how each silenced layer mixes its tokens, beside `layers`: "full
    # attention" or "linear attention". Left out for every other model.
    mixing: tuple[str, ...] | None = only_where_said()


def make(
    opened: Opened,
    store: LocalStore,
    column: Column,
    *,
    count: int,
    telling: Telling,
) -> Shrunk:
    """Chooses the layers the use needs least and silences them: each tensor through which
    they write, zeros in the model's own number format, kept in the store. The open model
    ends as it began."""
    silent = refuse(opened, count)
    train, held_back = training.split(training.rows_of(opened, column.texts))
    rows = train[:MEASURE_ROWS]
    telling.say("Measuring the use's text with the model as it is")
    before = training.held_back_loss(opened, held_back, telling)
    chosen = choose(opened, rows, count, telling, silent=silent)
    layers = sorted(each.layer for each in chosen)

    stored = tensors.format_named(opened.stored_as)
    own = tensors_of(opened)
    names = [name for layer in layers for name in writers_of(opened, layer)]
    staged: list[Changed] = []
    numbers = 0
    for done, name in enumerate(names, start=1):
        telling.go_on()
        was = own[name].detach().to(stored)
        now = torch.zeros_like(was)
        numbers += int(was.numel())
        if not torch.equal(now, was):
            staged.append(
                Changed(
                    name=name,
                    after=tensors.keep(store, now),
                    dtype=tensors.name_of_format(now.dtype),
                    shape=tuple(int(side) for side in now.shape),
                )
            )
        telling.say(f"Silencing the tensors: {done} of {len(names)}")

    telling.say("Measuring the held-back rows with the layers silenced")
    with staged_over(opened, store, [Overlay(each.name, each.after) for each in staged]):
        after = training.held_back_loss(opened, held_back, telling)
    size = torch.empty((), dtype=stored).element_size()
    prefixes = tuple(f"{parts(opened).layer_list}{layer}." for layer in layers)
    smaller_by = sum(
        int(tensor.numel()) * size for name, tensor in own.items() if name.startswith(prefixes)
    )
    return Shrunk(
        layers=tuple(layers),
        choices=tuple(chosen),
        before=before,
        after=after,
        measured_rows=len(rows),
        held_back_rows=len(held_back),
        numbers=numbers,
        smaller_by=smaller_by,
        tensors=tuple(staged),
        mixing=parts(opened).mixing(layers),
    )
