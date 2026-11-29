"""Training a LoRA: small adapters trained beside a model's frozen weights, on text.

Each adapted projection `W` gets two thin matrices, `A` and `B`, and the model computes
`W x + (alpha / rank) B A x` in place of `W x`. Only `A` and `B` learn. The settings are
version 1's: the query and value projections of every layer; `alpha` twice the rank; `A`
drawn uniform in ±1/√in from a small generator with seed 0, the same on every computer, and
`B` zero, so that a new adapter changes nothing; Adam as version 1's library had it.

The text is cut into rows of 64 tokens, as version 1 cut it, and the last eighth of the rows
is held back and never trained on: it is the training's own test. Step `k` trains on the
four rows that start at `(4 k) % (len(train) - 3)`, so where a training stands is just a
step count, an adapter and the optimizer's state. Each is kept in the store under the
sha256 of its file's bytes, and a call takes a few steps and goes on from there. The same
inputs give the same answer, to the byte: ten steps in one call are five and five.

The adapter is added to the open model by hooks on the two projections, for as long as a
block lasts. The model's own tensors are never written to, so a model kept open for other
calls ends a training as it began, however the training ends. PEFT's own wrapping of a
model is not used for that reason; the adapter is kept in PEFT's layout, so that PEFT and
other tools read it.

Merging folds the adapter into the tensors it sits on, rounded to the model's own stored
number format: what is measured is what would be kept. It is staged like any changed tensor,
and nothing here makes it part of the model.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy
import safetensors.torch
import torch
import torch.nn.functional

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.language import checkup, data, neutral, saying
from lobotoroboto_engine.language import parts as found_parts
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.inside import (
    hooked,
    logits_of,
    module,
    padded,
    parts,
    tensors_of,
)
from lobotoroboto_engine.language.opening import Opened, Ran, kept, rounded
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

# Version 1's settings: rows of 64 tokens, four rows a step, at most 200,000 tokens of text.
ROW = 64
BATCH = 4
MOST_TOKENS = 200_000
# A training needs at least two batches of rows.
FEWEST_ROWS = 2 * BATCH
# The seed `A` is drawn with.
SEED = 0
# The projections an adapter sits on, in each layer: the query and the value, where a
# model's attention has them apart, and otherwise its one projection that makes all three
# (`parts.py` finds them).
# The most tensors a merge stages: as many as a check-up takes (`MOST_STAGED` in
# server.py).
MOST_TENSORS = 1024
# Adam, as version 1's library (Burn 0.22) has it by default.
BETA_1 = 0.9
BETA_2 = 0.999
EPSILON = 1e-5
# How many rows the held-back loss is measured on at once.
_LOSS_ROWS = 8

# What a teaching is for: to learn the text, as it always was, or to forget it.
type Aim = Literal["learn", "forget"]


def alpha_of(rank: int) -> int:
    """The adapter's `alpha`: twice its rank, so that what it adds is scaled by 2."""
    return 2 * rank


_save = cast(Any, safetensors.torch.save)
_load = cast(Any, safetensors.torch.load)
_numpy: Any = numpy


# ---------------------------------------------------------------------------------------
# Rows


def rows_of(opened: Opened, texts: Sequence[str]) -> list[list[int]]:
    """Cuts the texts into rows of at most 64 tokens, each text on its own, up to 200,000
    tokens in all, as version 1 cut them. A piece of one token is left out: it says nothing
    about what follows what."""
    rows: list[list[int]] = []
    total = 0
    for text in texts:
        ids = [int(token) for token in opened.tokenizer(text).input_ids]
        for start in range(0, len(ids), ROW):
            if total >= MOST_TOKENS:
                return rows
            piece = ids[start : start + ROW]
            if len(piece) >= 2:
                total += len(piece)
                rows.append(piece)
    return rows


def too_few(rows: Sequence[Sequence[int]]) -> str | None:
    """Why the rows are too few to train on, or nothing."""
    if len(rows) >= FEWEST_ROWS:
        return None
    return (
        f"The text makes only {len(rows)} rows of {ROW} tokens for this model, and a training "
        f"needs at least {FEWEST_ROWS}: choose more text."
    )


def split(rows: Sequence[list[int]]) -> tuple[list[list[int]], list[list[int]]]:
    """The rows to train on, and the last eighth of them, held back and never trained on:
    at least two."""
    reason = too_few(rows)
    if reason is not None:
        raise Refused(reason)
    held = max(len(rows) // 8, 2)
    return list(rows[: len(rows) - held]), list(rows[len(rows) - held :])


def batch_at(step: int, train: Sequence[object]) -> int:
    """Where the batch of step `step` starts among the rows to train on."""
    return (step * BATCH) % (len(train) - BATCH + 1)


# ---------------------------------------------------------------------------------------
# Where an adapter sits


@dataclass(frozen=True)
class Place:
    """One projection an adapter sits on."""

    layer: int
    which: str  # "q" or "v", or the projection's own name where it makes all three
    inputs: int
    outputs: int
    path: str = ""  # its path in the open model
    weight: str = ""  # its weight's name in the model's files
    transposed: bool = False  # stored `[inputs, outputs]`, as GPT-2's Conv1D is

    @property
    def tensor(self) -> str:
        """The name of the projection's weight, as it is in the model's own files."""
        return self.weight

    def key(self, part: str) -> str:
        """The name of one of its two matrices, `A` or `B`, as PEFT names it."""
        return f"base_model.model.{self.path}.lora_{part}.weight"

    def module(self, opened: Opened) -> Any:
        return module(opened, self.path)


def places_of(opened: Opened) -> list[Place]:
    """Every projection an adapter sits on: in each layer, the query and the value, or the
    one projection that makes them, where the model's parts are found by its structure.
    Where they are not (a model that is not a transformer throughout, or one whose parts
    cannot be told apart), every linear layer LoRA attaches to, as PEFT's "all-linear"
    finds them (`parts.trainable`)."""
    try:
        layers = parts(opened).layers
    except Refused:
        return _every_linear(opened)
    found: list[Place] = []
    for index, layer in enumerate(layers):
        for projection in layer.adapted:
            leaf = projection.leaf
            which = leaf.removesuffix("_proj") if leaf in {"q_proj", "v_proj"} else leaf
            found.append(
                Place(
                    layer=index,
                    which=which,
                    inputs=projection.inputs,
                    outputs=projection.outputs,
                    path=projection.module,
                    weight=projection.weight,
                    transposed=projection.transposed,
                )
            )
    return found


def _every_linear(opened: Opened) -> list[Place]:
    """Every linear layer LoRA attaches to, each in the layer it is in (by the number in
    its path, and -1 outside the layers)."""
    found = found_parts.called(
        opened.model, found_parts.trainable(opened.model, opened.file_names or {}, opened.held)
    )
    if not found:
        raise Refused(found_parts.NOTHING_TO_TRAIN)
    places: list[Place] = []
    for projection in found:
        number = re.search(r"\.(\d+)\.", projection.module)
        places.append(
            Place(
                layer=-1 if number is None else int(number.group(1)),
                which=projection.leaf,
                inputs=projection.inputs,
                outputs=projection.outputs,
                path=projection.module,
                weight=projection.weight,
                transposed=projection.transposed,
            )
        )
    return places


def targets_of(places: Sequence[Place], opened: Opened | None = None) -> list[str]:
    """The names PEFT finds the adapter's projections by, each once, in their order: their
    own names (such as `q_proj`), or, where PEFT would find more of the model's modules by
    those than the adapter sits on, each one's whole path."""
    names: list[str] = []
    for place in places:
        leaf = place.path.rsplit(".", 1)[-1]
        if leaf not in names:
            names.append(leaf)
    if opened is not None:
        # PEFT takes a module whose path is a name, or ends with a dot and the name.
        matched = {
            path
            for path, _module in opened.model.named_modules()
            if any(path == name or path.endswith(f".{name}") for name in names)
        }
        if matched != {place.path for place in places}:
            return [place.path for place in places]
    return names


def parameters_of(places: Sequence[Place], rank: int) -> int:
    """How many numbers an adapter of this rank holds."""
    return sum(rank * (place.inputs + place.outputs) for place in places)


def too_many(places: Sequence[Place], opened: Opened | None = None) -> str | None:
    """Why a merge of an adapter here cannot be checked, or nothing. In a model stored as
    fp8, a merged weight may change its scales too, and they are counted with it."""
    storage = None if opened is None else opened.storage
    scaled: Mapping[str, object] = {} if storage is None else storage.scales
    count = len(places) + sum(1 for place in places if place.tensor in scaled)
    if count <= MOST_TENSORS:
        return None
    return (
        f"A merge would change {count} tensors, more than the {MOST_TENSORS} a check-up "
        "takes: this model has too many layers for this version to merge."
    )


# ---------------------------------------------------------------------------------------
# The adapter's first numbers


def _symmetric(seed: int, start: int, count: int) -> Any:
    """`count` numbers in [-1, 1), from SplitMix64 as version 1 drew them: the numbers after
    the first `start` it gives from `seed`."""
    mask = (1 << 64) - 1
    with _numpy.errstate(over="ignore"):
        state = _numpy.arange(start + 1, start + count + 1, dtype=_numpy.uint64)
        z = state * _numpy.uint64(0x9E37_79B9_7F4A_7C15) + _numpy.uint64(seed & mask)
        z = (z ^ (z >> _numpy.uint64(30))) * _numpy.uint64(0xBF58_476D_1CE4_E5B9)
        z = (z ^ (z >> _numpy.uint64(27))) * _numpy.uint64(0x94D0_49BB_1331_11EB)
        z = z ^ (z >> _numpy.uint64(31))
    return ((z >> _numpy.uint64(40)).astype(_numpy.float64) / float(1 << 23) - 1.0).astype(
        _numpy.float32
    )


def new_adapter(places: Sequence[Place], rank: int) -> dict[str, torch.Tensor]:
    """An adapter that changes nothing yet: `A` uniform in ±1/√in, drawn in version 1's
    order (layer by layer, the query before the value, each `A` as `[in, rank]` row by row),
    and `B` zero. In PEFT's layout: `A` is `[rank, in]` and `B` is `[out, rank]`."""
    adapter: dict[str, torch.Tensor] = {}
    drawn = 0
    for place in places:
        count = place.inputs * rank
        bound = _numpy.float32(1.0) / _numpy.sqrt(_numpy.float32(place.inputs))
        numbers = (_symmetric(SEED, drawn, count) * bound).astype(_numpy.float32)
        drawn += count
        first = torch.from_numpy(numbers.reshape(place.inputs, rank).T.copy())
        adapter[place.key("A")] = first.contiguous()
        adapter[place.key("B")] = torch.zeros((place.outputs, rank), dtype=torch.float32)
    return adapter


def _shapes(places: Sequence[Place], rank: int) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for place in places:
        shapes[place.key("A")] = (rank, place.inputs)
        shapes[place.key("B")] = (place.outputs, rank)
    return shapes


# ---------------------------------------------------------------------------------------
# The adapter on the open model


@contextmanager
def adapted(
    opened: Opened,
    places: Sequence[Place],
    adapter: dict[str, torch.Tensor],
    rank: int,
    alpha: int | None = None,
) -> Generator[None]:
    """While the block lasts, each projection adds what its adapter makes of its input, as
    PEFT computes it: `B (A x)` times `alpha / rank`. Nothing of the model is changed.
    `alpha` is twice the rank unless it is named (an image model's is its rank)."""
    scale = (alpha_of(rank) if alpha is None else alpha) / rank

    def adding(first: torch.Tensor, second: torch.Tensor) -> Callable[..., torch.Tensor]:
        def hook(_module: Any, inputs: Any, out: torch.Tensor) -> torch.Tensor:
            seen = cast(torch.Tensor, inputs[0])
            linear = torch.nn.functional.linear
            return out + linear(linear(seen, first), second) * scale

        return hook

    with ExitStack() as stack:
        for place in places:
            hook = adding(adapter[place.key("A")], adapter[place.key("B")])
            stack.enter_context(hooked(place.module(opened), hook))
        yield


def _loss(opened: Opened, rows: Sequence[Sequence[int]]) -> tuple[torch.Tensor, int]:
    """The summed loss of predicting each next token of the rows, and how many tokens were
    predicted. The filling after a row and its last token predict nothing."""
    batch = padded(rows, opened.device)
    predicted = torch.log_softmax(logits_of(opened, batch)[:, :-1], dim=-1)
    picked = predicted.gather(2, batch[:, 1:].unsqueeze(-1)).squeeze(-1)
    counted = torch.zeros_like(picked)
    for index, row in enumerate(rows):
        counted[index, : len(row) - 1] = 1.0
    return -(picked * counted).sum(), int(counted.sum())


def _there(opened: Opened, numbers: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The same numbers, where the open model computes. What is kept of a training comes
    from the store and goes back to it as plain numbers."""
    return {key: value.to(opened.device) for key, value in numbers.items()}


def held_back_loss(opened: Opened, rows: Sequence[Sequence[int]], telling: Telling) -> float:
    """The mean loss on the rows, token by token, as version 1 took it: how badly the model
    as it is right now predicts each next token. Lower is better."""
    total, tokens = 0.0, 0
    for start in range(0, len(rows), _LOSS_ROWS):
        telling.go_on()
        with torch.no_grad():
            summed, counted = _loss(opened, rows[start : start + _LOSS_ROWS])
        total += float(summed)
        tokens += counted
    return total / tokens


# ---------------------------------------------------------------------------------------
# Keeping where a training stands


def _kept(path: Path, kept_bytes: bytes) -> None:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(kept_bytes)
        partial.replace(path)


def _metadata(kept_bytes: bytes) -> dict[str, str]:
    """The metadata of a safetensors file's header."""
    (length,) = struct.unpack("<Q", kept_bytes[:8])
    header = cast(dict[str, object], json.loads(kept_bytes[8 : 8 + length]))
    found = header.get("__metadata__")
    return cast(dict[str, str], found) if isinstance(found, dict) else {}


def _read(path: Path, name: str, what: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """A file from the store by its name, checked against that name, byte for byte."""
    if not path.is_file():
        raise Refused(f"The {what} named is not in the store.")
    kept_bytes = path.read_bytes()
    if hashlib.sha256(kept_bytes).hexdigest() != name:
        raise Refused(
            f"The stored {what} is not the one its name says: its bytes differ. It was "
            "changed outside lobotoroboto."
        )
    try:
        loaded = cast(dict[str, torch.Tensor], _load(kept_bytes))
        return {key: value.clone() for key, value in loaded.items()}, _metadata(kept_bytes)
    except Exception as error:
        raise Refused(f"The stored {what} cannot be read.") from error


def _fits(found: dict[str, torch.Tensor], shapes: dict[str, tuple[int, int]]) -> bool:
    return set(found) == set(shapes) and all(
        found[key].dtype == torch.float32 and tuple(found[key].shape) == shape
        for key, shape in shapes.items()
    )


def keep_adapter(store: LocalStore, adapter: dict[str, torch.Tensor], aim: Aim = "learn") -> str:
    """Puts an adapter into the store, as PEFT lays one out, and answers with its name. An
    adapter of a forgetting says so in its metadata, so that it is never taken for one that
    learned: an adapter that learned has the metadata it always had. One entry either way:
    the library writes several in no fixed order, and the same adapter has to make the same
    bytes. A forgetting's adapter is never kept for PEFT, so it needs no `format`."""
    notes = {"format": "pt"} if aim == "learn" else {"aim": aim}
    written = cast(bytes, _save(_plain(adapter), metadata=notes))
    name = hashlib.sha256(written).hexdigest()
    _kept(store.adapter(name), written)
    return name


def adapter_of(
    store: LocalStore, name: str, places: Sequence[Place], rank: int, aim: Aim = "learn"
) -> dict[str, torch.Tensor]:
    """A kept adapter, refused unless it fits this model at this rank, and was made with
    this aim."""
    found, metadata = _read(store.adapter(name), name, "adapter")
    if not _fits(found, _shapes(places, rank)):
        raise Refused(f"The adapter named does not fit this model at rank {rank}.")
    if metadata.get("aim", "learn") != aim:
        made = "a forgetting" if aim == "learn" else "a teaching that learned"
        raise Refused(f"The adapter named was made by {made}, not by this one.")
    return found


@dataclass
class Adam:
    """The optimizer's state: how many steps it took, and its two moments of each matrix."""

    steps: int
    first: dict[str, torch.Tensor]
    second: dict[str, torch.Tensor]

    @classmethod
    def new(cls, adapter: dict[str, torch.Tensor]) -> Adam:
        zeros = {key: torch.zeros_like(value) for key, value in adapter.items()}
        return cls(0, zeros, {key: value.clone() for key, value in zeros.items()})

    def step(self, adapter: dict[str, torch.Tensor], learning_rate: float) -> None:
        """One step of Adam, as Burn computes it, on every matrix that has a gradient."""
        self.steps += 1
        corrected = math.sqrt(1.0 - BETA_2**self.steps)
        factor = corrected / (1.0 - BETA_1**self.steps)
        with torch.no_grad():
            for key, value in adapter.items():
                gradient = value.grad
                if gradient is None:
                    raise Refused("A training step reached no gradient. Nothing was kept.")
                self.first[key].mul_(BETA_1).add_(gradient * (1.0 - BETA_1))
                self.second[key].mul_(BETA_2).add_(gradient.square() * (1.0 - BETA_2))
                moved = (self.first[key] * factor) / (self.second[key].sqrt() + EPSILON * corrected)
                value.sub_(moved * learning_rate)
                value.grad = None


def keep_optimizer(store: LocalStore, adam: Adam, adapter: str, aim: Aim = "learn") -> str:
    """Puts the optimizer's state into the store, bound to the adapter it was trained with,
    to its step and to its aim, and answers with its name."""
    numbers = {f"{key}.first": value for key, value in adam.first.items()}
    numbers |= {f"{key}.second": value for key, value in adam.second.items()}
    # One entry of metadata: the library writes several in no fixed order, and the same
    # state has to make the same bytes.
    written = cast(bytes, _save(_plain(numbers), metadata={"of": _of(adapter, adam.steps, aim)}))
    name = hashlib.sha256(written).hexdigest()
    _kept(store.optimizer(name), written)
    return name


def _of(adapter: str, step: int, aim: Aim = "learn") -> str:
    """What an optimizer's state belongs to: its adapter, at its step, and for a forgetting
    its aim. One that learned is named as it always was."""
    named = f"adapter {adapter} at step {step}"
    return named if aim == "learn" else f"{named}, to {aim}"


def optimizer_of(
    store: LocalStore,
    name: str,
    *,
    adapter: str,
    step: int,
    places: Sequence[Place],
    rank: int,
    aim: Aim = "learn",
) -> Adam:
    """A kept optimizer's state, refused unless it is the one of this adapter at this step,
    with this aim."""
    found, metadata = _read(store.optimizer(name), name, "optimizer's state")
    if metadata.get("of") != _of(adapter, step, aim):
        raise Refused(f"The optimizer's state named is not the one of this adapter at step {step}.")
    shapes = _shapes(places, rank)
    first = {key: found.get(f"{key}.first") for key in shapes}
    second = {key: found.get(f"{key}.second") for key in shapes}
    if len(found) != 2 * len(shapes) or None in first.values() or None in second.values():
        raise Refused(f"The optimizer's state named does not fit this model at rank {rank}.")
    kept_first = cast(dict[str, torch.Tensor], first)
    kept_second = cast(dict[str, torch.Tensor], second)
    if not (_fits(kept_first, shapes) and _fits(kept_second, shapes)):
        raise Refused(f"The optimizer's state named does not fit this model at rank {rank}.")
    return Adam(step, kept_first, kept_second)


def _plain(numbers: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().contiguous() for key, value in numbers.items()}


# ---------------------------------------------------------------------------------------
# Looking before anyone is asked


@dataclass(frozen=True)
class LookedData:
    """What a training would read. Empty or zero where it is not known."""

    repo: str
    revision: str
    license: str | None
    gated: bool
    file: str
    size: int
    column: str
    rows: int  # how many rows of the column hold text
    sample: tuple[str, ...]  # the first of them, cut short: text from outside, to be quoted


@dataclass(frozen=True)
class Looked:
    """What a training would read and change, and why it cannot be done, when it cannot."""

    data: LookedData
    tensors: tuple[str, ...]  # every tensor a merge of the adapter would change
    parameters: int  # how many numbers the adapter holds
    why_not: str | None


def look(
    opened: Opened,
    store: LocalStore,
    listing: data.Listing,
    *,
    file: str | None,
    column: str | None,
    rank: int,
    telling: Telling,
    aim: Aim = "learn",
    ordinary: Sequence[str] = (),
) -> Looked:
    """Looks at what a training would read and change. Fetches the data file into the
    store, once, and changes nothing. A forgetting also needs enough of the ordinary text
    it holds: `ordinary` is the neutral text's paragraphs."""
    places = places_of(opened)
    found = LookedData(
        repo=listing.repo,
        revision=listing.revision or "",
        license=listing.license,
        gated=listing.gated,
        file="",
        size=0,
        column="",
        rows=0,
        sample=(),
    )

    def looked(why_not: str | None) -> Looked:
        return Looked(
            data=found,
            tensors=tuple(place.tensor for place in places),
            parameters=parameters_of(places, rank),
            why_not=why_not,
        )

    if listing.why_not is not None or listing.revision is None:
        return looked(listing.why_not)
    chosen, why_not = data.choose_file(listing, file)
    if chosen is not None:
        found = replace(found, file=chosen.path, size=chosen.size)
    if chosen is None or why_not is not None:
        return looked(why_not)
    telling.go_on()
    telling.say(f"Fetching {chosen.path}")
    try:
        path = data.fetched(store, listing.repo, listing.revision, chosen)
        read = data.read_column(path, chosen.path, column)
    except Refused as refusal:
        return looked(refusal.reason)
    found = replace(found, column=read.name, rows=len(read.texts), sample=data.sample(read))
    telling.go_on()
    telling.say("Cutting the text into rows")
    why = too_few(rows_of(opened, read.texts)) or too_many(places, opened)
    if why is None and aim == "forget":
        why = too_few_ordinary(ordinary_rows(opened, ordinary))
    return looked(why)


# ---------------------------------------------------------------------------------------
# Training


@dataclass(frozen=True)
class Start:
    """Where a training stands: the steps taken, and what they made. At step 0, nothing."""

    step: int
    adapter: str | None
    optimizer: str | None


@dataclass(frozen=True)
class Stepped:
    """Where a training stands after a call: every step taken, the loss of each step taken
    in this call, and the names of the adapter and of the optimizer's state."""

    step: int
    losses: tuple[float, ...]
    adapter: str
    optimizer: str
    # The attention the engine turned to by itself, where the first step failed in a way it
    # recognises (`server.py`): every later call of the training names it. Left out otherwise.
    attention: str | None = only_where_said()


class NotANumber(Refused):
    """A training's loss, or a forgetting's error, that is not a number: a failure the
    engine recognises, and at the first step of a model its own code opens, meets once by
    itself with the library's plain attention."""


def steps(
    opened: Opened,
    store: LocalStore,
    column: Column,
    *,
    rank: int,
    learning_rate: float,
    start: Start,
    count: int,
    telling: Telling,
) -> Stepped:
    """Takes `count` steps of training from where a training stands, and keeps what they
    made in the store. The open model ends as it began."""
    places = places_of(opened)
    train, _held_back = split(rows_of(opened, column.texts))
    if start.step == 0:
        adapter = new_adapter(places, rank)
        adam = Adam.new(adapter)
    else:
        if start.adapter is None or start.optimizer is None:
            raise Refused("A training past its first step goes on from an adapter and its state.")
        adapter = adapter_of(store, start.adapter, places, rank)
        adam = optimizer_of(
            store, start.optimizer, adapter=start.adapter, step=start.step, places=places, rank=rank
        )
    adapter = _there(opened, adapter)
    adam = Adam(adam.steps, _there(opened, adam.first), _there(opened, adam.second))
    for value in adapter.values():
        value.requires_grad_(True)

    losses: list[float] = []
    with adapted(opened, places, adapter, rank):
        for step in range(start.step, start.step + count):
            telling.go_on()
            at = batch_at(step, train)
            with torch.enable_grad():
                summed, counted = _loss(opened, train[at : at + BATCH])
                loss = summed / counted
                loss.backward()
            said = float(loss.detach())
            if not math.isfinite(said):
                raise NotANumber(
                    f"The loss is not a number at step {step + 1}, so the training stopped. "
                    "A smaller learning rate may help. Nothing was kept."
                )
            adam.step(adapter, learning_rate)
            losses.append(said)
            telling.say(f"Training: step {step + 1}, loss {said:.4f}")

    kept = keep_adapter(store, adapter)
    return Stepped(
        step=start.step + count,
        losses=tuple(losses),
        adapter=kept,
        optimizer=keep_optimizer(store, adam, kept),
    )


# ---------------------------------------------------------------------------------------
# Finishing


# How many held-back rows a finished training is asked to go on from, before and after,
# how many of their first tokens are the prompt, and how many tokens it goes on for.
ASKED_AGAIN = 3
PROMPT_TOKENS = 16
GOES_ON = 16


@dataclass(frozen=True)
class Answered:
    """How the model went on from the beginning of a held-back row, before the training and
    after it. Every word is the model's own, or the data set's: text from outside."""

    prompt: str
    before: str
    after: str


@dataclass(frozen=True)
class Finished:
    """What a training came to: the loss on the held-back rows without the adapter, with
    it, and merged; how many rows it trained on and held back; how the model goes on from a
    few held-back rows before and after; the tensors a merge would stage; and what a person
    should know."""

    held_back: dict[str, float | None]
    rows: dict[str, int]
    answers: tuple[Answered, ...]
    staged: tuple[Changed, ...]
    relative_change: float | None
    findings: tuple[str, ...]
    # How the model ran, written down with the training (`Ran`).
    ran: Ran | None = only_where_said()  # noqa: RUF009  (Ran is frozen)


def prompts_of(opened: Opened, held_back: Sequence[Sequence[int]]) -> list[str]:
    """The beginnings of a few held-back rows, spread over them, as text: never trained on.
    A beginning that cuts a character in two, or says nothing, is passed over for the next
    row: a person reads these."""
    tokenizer: Any = opened.tokenizer
    step = max(len(held_back) // ASKED_AGAIN, 1)
    # Each row once, the spread ones first, then the rest in order.
    order = [*range(0, len(held_back), step)]
    order += [index for index in range(len(held_back)) if index not in order]
    prompts: list[str] = []
    for index in order:
        text = str(
            tokenizer.decode(list(held_back[index][:PROMPT_TOKENS]), skip_special_tokens=True)
        )
        text = text.strip()
        if text and "\ufffd" not in text and text not in prompts:
            prompts.append(text)
        if len(prompts) == ASKED_AGAIN:
            break
    return prompts


def going_on(opened: Opened, prompts: Sequence[str]) -> list[str]:
    """How the model, as it is open now, goes on from each prompt: the likeliest piece each
    time."""
    # A piece cut at the limit can end in half a character: what cannot be read is left out.
    return [
        saying.say(opened, prompt, top=1, more=GOES_ON).continuation.replace("\ufffd", "")
        for prompt in prompts
    ]


def merged(
    opened: Opened,
    places: Sequence[Place],
    adapter: dict[str, torch.Tensor],
    rank: int,
    alpha: int | None = None,
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Each tensor the adapter sits on with the adapter folded in, rounded to the model's
    stored number format, beside what it is now. One that comes out as it was is left out."""
    scale = (alpha_of(rank) if alpha is None else alpha) / rank
    own = tensors_of(opened)
    found: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for place in places:
        was = rounded(opened, place.tensor, own[place.tensor])
        folded = adapter[place.key("B")].double() @ adapter[place.key("A")].double()
        if place.transposed:
            folded = folded.T
        now = rounded(opened, place.tensor, was.double() + folded * scale)
        if not torch.equal(now, was):
            found.append((place.tensor, now, was))
    return found


def findings_of(without: float, with_adapter: float, merged_loss: float | None) -> list[str]:
    """The engine's own sentences about a training: none when all is as it should be."""
    found: list[str] = []
    gained = without - with_adapter
    if gained <= 0:
        found.append(
            "The loss on the held-back rows is not lower with the adapter than without it: "
            f"{with_adapter:.4f} with it and {without:.4f} without. It did not learn what "
            "the text is like."
        )
    elif merged_loss is not None and merged_loss - with_adapter > gained / 2:
        found.append(
            "Merging lost more than half of what the adapter gained: the loss on the "
            f"held-back rows is {without:.4f} without the adapter, {with_adapter:.4f} with "
            f"it and {merged_loss:.4f} merged. The model's stored number format is coarse, "
            "and rounding to it took much of the change away."
        )
    return found


def finish(
    opened: Opened,
    store: LocalStore,
    column: Column,
    *,
    rank: int,
    adapter: str,
    merge: bool,
    telling: Telling,
) -> Finished:
    """Measures a trained adapter on the rows held back. Merged, its tensors are kept in the
    store to be staged; not merged, it is kept in PEFT's own layout. The open model ends as
    it began."""
    places = places_of(opened)
    train, held_back = split(rows_of(opened, column.texts))
    numbers = _there(opened, adapter_of(store, adapter, places, rank))
    telling.say("Measuring the held-back rows without the adapter")
    without = held_back_loss(opened, held_back, telling)
    prompts = prompts_of(opened, held_back)
    before = going_on(opened, prompts)
    telling.say("Measuring the held-back rows with the adapter")
    with adapted(opened, places, numbers, rank):
        with_adapter = held_back_loss(opened, held_back, telling)
        after = going_on(opened, prompts)

    staged: list[Changed] = []
    change: float | None = None
    merged_loss: float | None = None
    if merge:
        telling.go_on()
        reason = too_many(places, opened)
        if reason is not None:
            raise Refused(reason)
        telling.say("Merging the adapter into the model's own number format")
        moved, base = 0.0, 0.0
        for name, now, was in merged(opened, places, numbers, rank):
            staged.extend(kept(store, opened, name, now))
            moved += float(((now.double() - was.double()) ** 2).sum())
            base += float((was.double() ** 2).sum())
        # All the differences together, relative to the tensors they started as.
        change = math.sqrt(moved / base) if base else 0.0
        telling.say("Measuring the held-back rows on the merged model")
        with staged_over(opened, store, [Overlay(each.name, each.after) for each in staged]):
            merged_loss = held_back_loss(opened, held_back, telling)
            # What would be kept is the merged model: it is the one that answers after.
            after = going_on(opened, prompts)
    else:
        telling.say("Keeping the adapter in PEFT's layout")
        keep_for_peft(
            store,
            adapter,
            rank=rank,
            base=opened.repo,
            revision=opened.revision,
            targets=targets_of(places, opened),
            transposed=any(place.transposed for place in places),
        )

    return Finished(
        held_back={"without": without, "with": with_adapter, "merged": merged_loss},
        rows={"trained": len(train), "held_back": len(held_back)},
        answers=tuple(
            Answered(prompt, was, now)
            for prompt, was, now in zip(prompts, before, after, strict=True)
        ),
        staged=tuple(staged),
        relative_change=change,
        findings=tuple(findings_of(without, with_adapter, merged_loss)),
        ran=opened.ran,
    )


def keep_for_peft(
    store: LocalStore,
    adapter: str,
    *,
    rank: int,
    base: str,
    revision: str,
    targets: Sequence[str] = ("q_proj", "v_proj"),
    transposed: bool = False,
    alpha: int | None = None,
    task: str | None = "CAUSAL_LM",
) -> Path:
    """Keeps an adapter as a folder in PEFT's own layout, so that other tools read it:
    `adapter_model.safetensors`, the very bytes of the kept adapter, and
    `adapter_config.json`, which says what kind of adapter it is and where it sits. An
    image model's denoiser is no task of PEFT's (`task` nothing), and its `alpha` is named.

    The engine writes the small settings file itself, and does not need PEFT to run. A
    test reads the folder back with PEFT, and so proves that it is one PEFT reads."""
    folder = store.peft(adapter)
    source = store.adapter(adapter)
    weights = folder / "adapter_model.safetensors"
    if not weights.is_file():
        _kept(weights, source.read_bytes())
    settings: dict[str, object] = {
        "peft_type": "LORA",
        **({} if task is None else {"task_type": task}),
        "base_model_name_or_path": base,
        "revision": revision,
        "r": rank,
        "lora_alpha": alpha_of(rank) if alpha is None else alpha,
        "lora_dropout": 0.0,
        "target_modules": list(targets),
        "bias": "none",
        "fan_in_fan_out": transposed,
        "inference_mode": True,
    }
    text = json.dumps(settings, indent=2, sort_keys=True) + "\n"
    _kept(folder / "adapter_config.json", text.encode())
    return folder


# ---------------------------------------------------------------------------------------
# Forgetting: a teaching in reverse
#
# The same adapter, on the same places, trained in the same steps, with the same rows of
# the text held back. Each step lowers a loss of two parts. The first pushes the model's
# error on the text to forget up, and stops pushing once it is over a ceiling: a hinge,
# `max(0, ceiling - error)`, whose gradient is nothing above the ceiling, so that the error
# cannot run away however many steps are taken. The second holds what the model says on
# ordinary text where it was: `hold * KL(before || now)`, the divergence of its predictions
# with the adapter from its predictions without it, token by token, over the whole
# vocabulary. "Before" is the model as its history has it, read on the same rows in the
# same step, without the adapter. A mean error can stay put while every prediction under
# it moves; the divergence cannot, and it is zero only where the model says what it said.
# A forgetting is always merged into the model.

# The ceiling, as a multiple of the error the model had on the same rows before. One and
# a half times the error in nats raises the perplexity to its power 1.5: a text the
# model predicted with perplexity 10 is then predicted with about 32, the way it predicts
# text it has never read the like of. Past that, a forgetting would teach the model to be
# wrong on purpose, which is how such trainings run away and take the rest of the model
# with them; and what ordinary text loses grows with how far the text is pushed.
CEILING = 1.5
LEAST_CEILING = 1.0
MOST_CEILING = 4.0
# How much holding what the model says on ordinary text weighs beside pushing the text to
# forget, which weighs 1. Measured on SmolLM2-360M-Instruct, twenty steps at the learning
# rate of 1e-3: at 15 the error on the text to forget rose by 0.55 nats and ordinary text
# moved by 0.043, within the limit below; at 10 it moved by 0.069, and at 20 the text
# rose by only 0.46. A divergence of a few hundredths of a nat is already a model that
# says other things, so it has to weigh much more than an error of whole nats.
HOLD = 15.0
LEAST_HOLD = 0.0
MOST_HOLD = 100.0
# How much ordinary text is held, at most: rows of 64 tokens, up to 8,192 tokens in all.
ORDINARY_TOKENS = 8_192
# From how much higher an error on ordinary text a forgetting is a finding: the check-up's
# own limit on perplexity, five percent, as an error in nats.
ORDINARY_LIMIT = math.log(checkup.PERPLEXITY_LIMIT)


def ordinary_paragraphs(opened: Opened, paragraphs: Sequence[str]) -> list[str]:
    """Of the neutral text's paragraphs, as the check-up takes them, the ones no check-up
    reads. The fast check-up reads from the first paragraph and from the middle one, each
    up to its count of tokens: what comes after the rows it reads from the middle is left
    to a forgetting to hold."""
    half = len(paragraphs) // 2
    tokens = 0
    for index in range(half, len(paragraphs)):
        ids = [int(token) for token in opened.tokenizer(paragraphs[index]).input_ids]
        for start in range(0, len(ids), checkup.NEUTRAL_ROW):
            piece = ids[start : start + checkup.NEUTRAL_ROW]
            if len(piece) >= 2:
                tokens += len(piece)
                if tokens >= checkup.NEUTRAL_TOKENS:
                    return list(paragraphs[index + 1 :])
    return []


def ordinary_rows(opened: Opened, paragraphs: Sequence[str]) -> list[list[int]]:
    """The rows of ordinary text a forgetting holds, cut as a teaching cuts its text."""
    tail = ordinary_paragraphs(opened, paragraphs)
    return neutral.rows_of(opened, tail, row=ROW, most=ORDINARY_TOKENS)


def too_few_ordinary(rows: Sequence[Sequence[int]]) -> str | None:
    """Why there is too little ordinary text to hold, or nothing."""
    if len(rows) >= FEWEST_ROWS:
        return None
    return (
        f"The ordinary text a forgetting holds makes only {len(rows)} rows of {ROW} tokens "
        f"for this model, and a forgetting needs at least {FEWEST_ROWS}."
    )


def _ordinary_split(
    opened: Opened, paragraphs: Sequence[str]
) -> tuple[list[list[int]], list[list[int]]]:
    rows = ordinary_rows(opened, paragraphs)
    reason = too_few_ordinary(rows)
    if reason is not None:
        raise Refused(reason)
    return split(rows)


def settings_of(ceiling: float | None, hold: float | None) -> tuple[float, float]:
    """A forgetting's two settings, its defaults where they are not given, refused out of
    their bounds."""
    chosen_ceiling = CEILING if ceiling is None else ceiling
    chosen_hold = HOLD if hold is None else hold
    if not LEAST_CEILING <= chosen_ceiling <= MOST_CEILING:
        raise Refused(
            f"The ceiling is between {LEAST_CEILING} and {MOST_CEILING} times the error "
            "the model had before."
        )
    if not LEAST_HOLD <= chosen_hold <= MOST_HOLD:
        raise Refused(f"The hold on ordinary text is between {LEAST_HOLD} and {MOST_HOLD}.")
    return chosen_ceiling, chosen_hold


def forgetting_loss(
    error: torch.Tensor,
    error_before: float,
    divergence: torch.Tensor,
    *,
    ceiling: float,
    hold: float,
) -> torch.Tensor:
    """What one step of a forgetting lowers: the hinge that pushes the error on the text
    to forget up to `ceiling` times what it was, and nothing beyond, and the pull that
    holds what the model says on ordinary text where it was."""
    pushed = torch.relu(ceiling * error_before - error)
    return pushed + hold * divergence


def _mean_loss(opened: Opened, rows: Sequence[Sequence[int]]) -> torch.Tensor:
    summed, counted = _loss(opened, rows)
    return summed / counted


def _predicted(
    opened: Opened, rows: Sequence[Sequence[int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the model predicts after each token of the rows, as log-probabilities, the
    token that follows each, and which of them count: the filling after a row and its
    last token predict nothing."""
    batch = padded(rows, opened.device)
    predicted = torch.log_softmax(logits_of(opened, batch)[:, :-1], dim=-1)
    counted = torch.zeros(predicted.shape[:2], device=predicted.device)
    for index, row in enumerate(rows):
        counted[index, : len(row) - 1] = 1.0
    return predicted, batch[:, 1:], counted


def error_of(
    predicted: torch.Tensor, following: torch.Tensor, counted: torch.Tensor
) -> torch.Tensor:
    """The mean error of predicting each next token, over the tokens that count."""
    picked = predicted.gather(2, following.unsqueeze(-1)).squeeze(-1)
    return -(picked * counted).sum() / counted.sum()


def divergence_of(before: torch.Tensor, now: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """How far the predictions moved: the mean, over the tokens that count, of the KL
    divergence of the predictions now from the predictions before, in nats."""
    each = (before.exp() * (before - now)).sum(dim=-1)
    return (each * counted).sum() / counted.sum()


@dataclass(frozen=True)
class ForgetStepped:
    """Where a forgetting stands after a call: every step taken, the error on the text to
    forget and on ordinary text at each step taken in this call (with the adapter, before
    the step changed it), and the names of the adapter and of the optimizer's state."""

    step: int
    losses: tuple[float, ...]
    ordinary_losses: tuple[float, ...]
    adapter: str
    optimizer: str
    attention: str | None = only_where_said()


def forget_steps(
    opened: Opened,
    store: LocalStore,
    column: Column,
    ordinary: Sequence[str],
    *,
    rank: int,
    learning_rate: float,
    start: Start,
    count: int,
    ceiling: float | None,
    hold: float | None,
    telling: Telling,
) -> ForgetStepped:
    """Takes `count` steps of a forgetting from where it stands, and keeps what they made
    in the store. `ordinary` is the neutral text's paragraphs, as the check-up takes them.
    The open model ends as it began."""
    ceiling_factor, hold_weight = settings_of(ceiling, hold)
    places = places_of(opened)
    train, _held_back = split(rows_of(opened, column.texts))
    kept_rows, _kept_back = _ordinary_split(opened, ordinary)
    if start.step == 0:
        adapter = new_adapter(places, rank)
        adam = Adam.new(adapter)
    else:
        if start.adapter is None or start.optimizer is None:
            raise Refused("A forgetting past its first step goes on from an adapter and its state.")
        adapter = adapter_of(store, start.adapter, places, rank, "forget")
        adam = optimizer_of(
            store,
            start.optimizer,
            adapter=start.adapter,
            step=start.step,
            places=places,
            rank=rank,
            aim="forget",
        )
    adapter = _there(opened, adapter)
    adam = Adam(adam.steps, _there(opened, adam.first), _there(opened, adam.second))
    for value in adapter.values():
        value.requires_grad_(True)

    losses: list[float] = []
    ordinary_losses: list[float] = []
    for step in range(start.step, start.step + count):
        telling.go_on()
        at = batch_at(step, train)
        rows = train[at : at + BATCH]
        near = batch_at(step, kept_rows)
        plain = kept_rows[near : near + BATCH]
        with torch.no_grad():
            error_before = float(_mean_loss(opened, rows))
            said_before, following, counted = _predicted(opened, plain)
        with adapted(opened, places, adapter, rank), torch.enable_grad():
            error = _mean_loss(opened, rows)
            said_now, _following, _counted = _predicted(opened, plain)
            ordinary_error = error_of(said_now, following, counted)
            loss = forgetting_loss(
                error,
                error_before,
                divergence_of(said_before, said_now, counted),
                ceiling=ceiling_factor,
                hold=hold_weight,
            )
            loss.backward()
        said, said_ordinary = float(error.detach()), float(ordinary_error.detach())
        if not (math.isfinite(said) and math.isfinite(said_ordinary)):
            raise NotANumber(
                f"The error is not a number at step {step + 1}, so the forgetting stopped. "
                "A smaller learning rate may help. Nothing was kept."
            )
        adam.step(adapter, learning_rate)
        losses.append(said)
        ordinary_losses.append(said_ordinary)
        telling.say(
            f"Forgetting: step {step + 1}, error on the text {said:.4f}, "
            f"on ordinary text {said_ordinary:.4f}"
        )

    kept = keep_adapter(store, adapter, "forget")
    return ForgetStepped(
        step=start.step + count,
        losses=tuple(losses),
        ordinary_losses=tuple(ordinary_losses),
        adapter=kept,
        optimizer=keep_optimizer(store, adam, kept, "forget"),
    )


@dataclass(frozen=True)
class Forgotten:
    """What a forgetting came to: the error on the held-back rows of the text to forget,
    and on held-back rows of ordinary text, each without the adapter, with it, and merged;
    the tensors the merge stages; and what a person should know."""

    aim: str  # "forget"
    held_back: dict[str, float]
    ordinary: dict[str, float]
    staged: tuple[Changed, ...]
    relative_change: float
    findings: tuple[str, ...]
    ran: Ran | None = only_where_said()  # noqa: RUF009  (Ran is frozen)


def forgetting_findings(held_back: dict[str, float], ordinary: dict[str, float]) -> list[str]:
    """The engine's own sentences about a forgetting: none when all is as it should be."""
    found: list[str] = []
    without, with_adapter, merged_error = (
        held_back["without"],
        held_back["with"],
        held_back["merged"],
    )
    rose = with_adapter - without
    if rose <= 0:
        found.append(
            "The error on the held-back rows of the text to forget is not higher with the "
            f"adapter than without it: {with_adapter:.4f} with it and {without:.4f} without. "
            "It did not forget."
        )
    elif merged_error - without < rose / 2:
        found.append(
            "Merging lost more than half of what the forgetting did: the error on the "
            f"held-back rows is {without:.4f} without the adapter, {with_adapter:.4f} with "
            f"it and {merged_error:.4f} merged. The model's stored number format is coarse, "
            "and rounding to it took much of the change away."
        )
    moved = ordinary["merged"] - ordinary["without"]
    if moved > ORDINARY_LIMIT:
        found.append(
            "Ordinary text is predicted worse: its error is "
            f"{ordinary['merged']:.4f} merged and {ordinary['without']:.4f} before. The "
            "forgetting took more than the text with it."
        )
    return found


def forget_finish(
    opened: Opened,
    store: LocalStore,
    column: Column,
    ordinary: Sequence[str],
    *,
    rank: int,
    adapter: str,
    merge: bool,
    telling: Telling,
) -> Forgotten:
    """Measures a forgetting's adapter on the rows held back, of the text to forget and of
    ordinary text, and merges it: its tensors are kept in the store to be staged. A
    forgetting is never kept beside the model. The open model ends as it began."""
    if not merge:
        raise Refused(
            "A forgetting is always merged into the model: it is never kept beside it as an "
            "adapter."
        )
    places = places_of(opened)
    reason = too_many(places, opened)
    if reason is not None:
        raise Refused(reason)
    _train, held_back = split(rows_of(opened, column.texts))
    _kept_rows, ordinary_back = _ordinary_split(opened, ordinary)
    numbers = _there(opened, adapter_of(store, adapter, places, rank, "forget"))
    telling.say("Measuring the held-back rows without the adapter")
    error = {"without": held_back_loss(opened, held_back, telling)}
    plain = {"without": held_back_loss(opened, ordinary_back, telling)}
    telling.say("Measuring the held-back rows with the adapter")
    with adapted(opened, places, numbers, rank):
        error["with"] = held_back_loss(opened, held_back, telling)
        plain["with"] = held_back_loss(opened, ordinary_back, telling)

    telling.go_on()
    telling.say("Merging the adapter into the model's own number format")
    staged: list[Changed] = []
    moved, base = 0.0, 0.0
    for name, now, was in merged(opened, places, numbers, rank):
        staged.extend(kept(store, opened, name, now))
        moved += float(((now.double() - was.double()) ** 2).sum())
        base += float((was.double() ** 2).sum())
    telling.say("Measuring the held-back rows on the merged model")
    with staged_over(opened, store, [Overlay(each.name, each.after) for each in staged]):
        error["merged"] = held_back_loss(opened, held_back, telling)
        plain["merged"] = held_back_loss(opened, ordinary_back, telling)
    return Forgotten(
        aim="forget",
        held_back=error,
        ordinary=plain,
        staged=tuple(staged),
        relative_change=math.sqrt(moved / base) if base else 0.0,
        findings=tuple(forgetting_findings(error, plain)),
        ran=opened.ran,
    )
