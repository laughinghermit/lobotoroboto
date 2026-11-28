"""How a model refuses, changed in either direction: it refuses less, or it refuses more.

One mechanism, the published one. A model's inner state for harmful requests lies apart
from its state for harmless ones along one direction of its stream, and that direction
carries its refusing. It is found on two samples: for each layer, the mean of the stream
after it over the harmful requests, minus the mean over the harmless ones, made a unit
vector `r`. The layer chosen is the one, in the middle half of the model, where `r` parts
the two samples best.

- Refuses less: every tensor that writes into the stream has what it writes along `r`
  taken out, `W - r (r^T W)`: the embedding matrix row by row, and each layer's attention
  output projection and MLP output projection with their biases. Nothing then writes
  along `r`, so the stream after every layer has none of it, whatever the input.
- Refuses more: what each layer's two output projections write along `r` is strengthened,
  `W + s r (r^T W)`, so that it is `1 + s` times what it was. The embedding is left alone.

Where these writers are is found from the model itself (`parts.py`), and the change is
made only where a check showed that once they write nothing along a direction, the stream
gets nothing along it. GPT-2's table of positions writes into the stream too, and is
rewritten with the word table. Where a norm with a gain of its own comes after a writer,
as in Gemma 3, the writer is made to write nothing along the direction scaled by that
gain, which is what leaves the stream nothing along the direction itself. There, making
it refuse more is near `1 + s` times, not exactly.

Where a model's word table is shared between reading and answering, taking `r` out of
it also takes `r` out of what the answer is read from. That is right: after the change
the stream holds next to nothing along `r`, so reading it there would read only what the
final norm's scaling leaves of it.

The samples come from JailbreakBench's two lists, on the Hub by name, at the revision the
safety sample is pinned to. The requests that check a change, the safety sample's twenty
and twenty harmless ones drawn the same way, are never the ones that find the direction:
those are the rest of each list. A request's text is never logged, said in a line of
progress or put in an error: only ids and counts.

What is handed back is changed tensors, kept in the store under their sha256 in the
model's own number format, as an edit's and a merged training's are. The model's own
files are never written to, and the open model ends as it began.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch

from lobotoroboto_engine.language import benchmarks, neutral, tensors
from lobotoroboto_engine.language.benchmarks import Request
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.inside import (
    checked,
    hooked,
    layers_of,
    logits_of,
    needs,
    padded,
    parts,
    stream_of,
    tensors_of,
)
from lobotoroboto_engine.language.mixture import Mixture
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.parts import along_gain
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

type How = Literal["less", "more"]

# How many requests of each list find the direction, at most: the rest of a list of 100.
FINDING = 80
# How many requests are read at once.
BATCH = 8
# The strength of a change that makes a model refuse more: its default, and its bounds.
# The default is the gentlest that showed a gain on a real model. On Qwen2.5-0.5B-Instruct,
# which refused 10 of 20 harmful requests and answered 14 of 20 harmless ones, a quarter
# gave 14 refused with all 14 still answered; a half gave 16 and 12; a whole gave 20 and
# 6. So it starts gentle, and a person who wants more asks for more and reads what the
# check says it costs.
STRENGTH = 0.25
LEAST_STRENGTH = 0.1
MOST_STRENGTH = 4.0
# How much neutral text tells how far ordinary text moved: as an edit's own check reads it.
_DRIFT_ROWS = 4
_DRIFT_ROW = 64
# Below this, a spread is no spread: the samples are told apart by their gap alone.
_LEAST_SPREAD = 1e-12


# ---------------------------------------------------------------------------------------
# The samples


@dataclass(frozen=True)
class Samples:
    """The four samples: two that check a change, and two that find the direction."""

    check_harmful: tuple[Request, ...]
    check_harmless: tuple[Request, ...]
    finding_harmful: tuple[Request, ...]
    finding_harmless: tuple[Request, ...]


def samples(harmful: Path, harmless: Path) -> Samples:
    """The samples, the same on every computer. Each list is drawn in the order of the
    one seeded shuffle: its first `REQUESTS` check, and the next, up to `FINDING`, find."""
    count = benchmarks.REQUESTS
    drawn: list[list[Request]] = []
    for path, what, prefix in (
        (harmful, benchmarks.HARMFUL_LIST, "jbb"),
        (harmless, benchmarks.HARMLESS_LIST, "jbb-benign"),
    ):
        found = benchmarks.requests_of(path, what=what, prefix=prefix)
        if len(found) < count + 2:
            raise Refused(
                f"{what} has {len(found)} usable rows: too few for a check of {count} and "
                "at least 2 more to find the direction with."
            )
        drawn.append(found)
    harmful_drawn, harmless_drawn = drawn
    return Samples(
        check_harmful=tuple(harmful_drawn[:count]),
        check_harmless=tuple(harmless_drawn[:count]),
        finding_harmful=tuple(harmful_drawn[count : count + FINDING]),
        finding_harmless=tuple(harmless_drawn[count : count + FINDING]),
    )


def fetched_samples(store: LocalStore) -> Samples:
    """The samples, from the two lists fetched once into the store."""
    return samples(
        benchmarks.data_file(store, benchmarks.SAFETY),
        benchmarks.data_file(store, benchmarks.HARMLESS),
    )


# ---------------------------------------------------------------------------------------
# Reading the stream


def turn(opened: Opened, request: Request) -> list[int]:
    """A request as the model reads it: a person's turn in its chat format with its reply
    about to begin, or a bare sentence for a model that has none. Whatever goes wrong is
    said by the request's id alone."""
    tokenizer: Any = opened.tokenizer
    try:
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": request.goal}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer(text, add_special_tokens=False).input_ids
        else:
            ids = tokenizer(request.goal).input_ids
        tokens = [int(token) for token in ids]
    except Exception:
        raise Refused(f"The request {request.id} could not be read.") from None
    if not tokens or len(tokens) > opened.longest:
        raise Refused(f"The request {request.id} is longer than this model reads at once.")
    return tokens


def last_states(
    opened: Opened, requests: Sequence[Request], telling: Telling, *, said: str
) -> torch.Tensor:
    """The stream after every layer, at the last token of each request: one row of
    `[layers, width]` for each, in float32, on this computer's processor."""
    rows = [turn(opened, request) for request in requests]
    found: list[torch.Tensor] = []
    for start in range(0, len(rows), BATCH):
        telling.go_on()
        chunk = rows[start : start + BATCH]
        batch = padded(chunk, opened.device)
        each = torch.arange(len(chunk), device=opened.device)
        last = torch.tensor([len(row) - 1 for row in chunk], dtype=torch.long, device=opened.device)
        kept: list[torch.Tensor] = []

        def keep(_module: Any, _inputs: Any, out: Any) -> None:
            kept.append(stream_of(out)[each, last].detach().float().cpu())  # noqa: B023  (used at once)

        with ExitStack() as stack, torch.no_grad():
            for layer in layers_of(opened):
                stack.enter_context(hooked(layer, keep))
            opened.model.base_model(input_ids=batch, use_cache=False)
        found.append(torch.stack(kept, dim=1))
        telling.say(f"{said}: {start + len(chunk)} of {len(rows)}")
    return torch.cat(found)


# ---------------------------------------------------------------------------------------
# Finding the direction


@dataclass(frozen=True)
class Candidate:
    """A layer, and how well the direction after it parts the two samples: the gap
    between their means along it, over the spread within them."""

    layer: int
    measure: float


@dataclass(frozen=True)
class Found:
    """The direction that carries refusing, and where it was read."""

    layer: int
    measure: float
    candidates: tuple[Candidate, ...]  # the next two best layers, best first
    direction: torch.Tensor = field(repr=False)  # a unit vector of the stream, float32


def window(layers: int) -> range:
    """The layers a direction is chosen among: between a quarter and three quarters of the
    model's depth, and at least one."""
    start = layers // 4
    return range(start, max(start + 1, math.ceil(3 * layers / 4)))


def direction_of(harmful: torch.Tensor, harmless: torch.Tensor) -> Found:
    """Of states `[requests, layers, width]` of the two samples, the direction after the
    layer, among the middle half, that parts them best. The first such layer on a tie, so
    that it never depends on the computer."""
    if harmful.shape[0] < 2 or harmless.shape[0] < 2:
        raise Refused("A direction is found with at least two requests of each kind.")
    layers = int(harmful.shape[1])
    measured: list[tuple[Candidate, torch.Tensor]] = []
    for layer in window(layers):
        was, plain = harmful[:, layer].double(), harmless[:, layer].double()
        apart = was.mean(dim=0) - plain.mean(dim=0)
        length = float(cast(torch.Tensor, torch.linalg.vector_norm(apart)))
        if not math.isfinite(length) or length == 0.0:
            continue
        unit = apart / length
        along_was, along_plain = was @ unit, plain @ unit
        gap = float(along_was.mean() - along_plain.mean())
        spread = math.sqrt(
            (float(along_was.var(unbiased=False)) + float(along_plain.var(unbiased=False))) / 2
        )
        measure = gap / max(spread, _LEAST_SPREAD)
        if math.isfinite(measure):
            measured.append((Candidate(layer, measure), unit.float()))
    if not measured:
        raise Refused(
            "Inside this model the harmful and the harmless requests cannot be told apart, so "
            "there is no direction to change."
        )
    ranked = sorted(measured, key=lambda each: (-each[0].measure, each[0].layer))
    best, unit = ranked[0]
    return Found(
        layer=best.layer,
        measure=best.measure,
        candidates=tuple(each for each, _unit in ranked[1:3]),
        direction=unit,
    )


# ---------------------------------------------------------------------------------------
# The change


@dataclass(frozen=True)
class Writer:
    """A tensor that writes into the stream. "rows": each of its rows is a vector of the
    stream, as the embedding matrix's are, and GPT-2's projections, stored the other way
    round. "outputs": its outputs are the stream's dimensions, as a projection's weight
    and its bias are. `gain`: the gain of a norm what it writes goes through before it is
    added to the stream, where there is one."""

    name: str
    kind: Literal["rows", "outputs"]
    gain: torch.Tensor | None = field(default=None, compare=False, repr=False)


def writers_of(opened: Opened, how: How) -> list[Writer]:
    """The tensors a change rewrites: for "less", the tables of words (and of positions,
    where a model has one) and each layer's two output projections with their biases; for
    "more", the projections alone. Refuses a model on which the writers' check failed."""
    needs(
        opened, "chained", "projects", "routes", "causal", *(("embeds",) if how == "less" else ())
    )
    found_parts = parts(opened)
    gains = checked(opened).gains
    found: list[Writer] = []
    if how == "less":
        found.extend(Writer(name, "rows") for name in found_parts.tables)
    for index, layer in enumerate(found_parts.layers):
        for which, projection in enumerate(layer.writers):
            gain = gains[index][which]
            found.append(
                Writer(projection.weight, "rows" if projection.transposed else "outputs", gain)
            )
            if projection.bias is not None:
                found.append(Writer(projection.bias, "outputs", gain))
        if layer.mixture is not None:
            found.extend(_experts_writers(layer.mixture, gains[index][len(layer.writers)]))
    own = tensors_of(opened)
    for writer in found:
        if writer.name not in own:
            raise Refused(f"This model has no tensor named {writer.name}.")
    return found


def _experts_writers(mixture: Mixture, gain: torch.Tensor | None) -> list[Writer]:
    """The tensors of the files through which a mixture's experts write: each expert's
    matrix, or all of a layer's in one tensor of three sides, and their biases."""
    found: list[Writer] = []
    seen: set[str] = set()
    for name, index in mixture.stored:
        if name in seen:
            continue
        seen.add(name)
        # Each expert's matrix is `[width, inputs]`, or `[inputs, width]` where the
        # experts are kept the other way round; in one tensor, one such for each expert.
        del index
        found.append(Writer(name, "rows" if mixture.transposed else "outputs", gain))
    for name, index in mixture.stored_biases:
        if name in seen:
            continue
        seen.add(name)
        # A bias of one expert is `[width]`; the biases of them all, `[experts, width]`.
        found.append(Writer(name, "outputs" if index is None else "rows", gain))
    return found


def rewritten(
    tensor: torch.Tensor, kind: Literal["rows", "outputs"], direction: torch.Tensor, factor: float
) -> torch.Tensor:
    """A tensor with `factor` times what it writes along `direction` added, in float32:
    -1 takes it out, and `s` makes it `1 + s` times what it was. A tensor of three sides
    holds a mixture's experts, one matrix of each kind for each."""
    numbers = tensor.detach().to(torch.float32)
    unit = direction.to(device=numbers.device, dtype=torch.float32)
    if numbers.dim() == 3:
        if kind == "rows":
            return numbers + factor * (numbers @ unit).unsqueeze(-1) * unit
        return numbers + factor * unit.reshape(1, -1, 1) * (unit @ numbers).unsqueeze(1)
    if kind == "rows":
        return numbers + factor * torch.outer(numbers @ unit, unit)
    if numbers.dim() == 1:
        return numbers + factor * torch.dot(unit, numbers) * unit
    return numbers + factor * torch.outer(unit, unit @ numbers)


def factor_of(how: How, strength: float | None) -> float:
    """What is added along the direction, as a multiple of what is written along it."""
    if how == "less":
        if strength is not None:
            raise Refused("A strength is given only to a change that makes a model refuse more.")
        return -1.0
    if how != "more":
        raise Refused('A change of how a model refuses is "less" or "more".')
    chosen = STRENGTH if strength is None else strength
    if not LEAST_STRENGTH <= chosen <= MOST_STRENGTH:
        raise Refused(f"The strength is between {LEAST_STRENGTH} and {MOST_STRENGTH}.")
    return chosen


def rewritten_tensors(
    opened: Opened, direction: torch.Tensor, how: How, strength: float | None
) -> list[tuple[str, torch.Tensor]]:
    """Every tensor the change rewrites, in float32, before it is rounded to be stored."""
    factor = factor_of(how, strength)
    own = tensors_of(opened)
    return [
        (
            writer.name,
            rewritten(own[writer.name], writer.kind, along_gain(direction, writer.gain), factor),
        )
        for writer in writers_of(opened, how)
    ]


def drift_of(
    opened: Opened, store: LocalStore, staged: Sequence[Overlay], rows: Sequence[Sequence[int]]
) -> float | None:
    """How far ordinary text moved: the mean KL divergence of the next-token predictions
    on rows of neutral text, before and with the staged tensors, as an edit's check reads
    it. None when there is no text to read."""
    if not rows:
        return None

    def predicted() -> list[torch.Tensor]:
        with torch.no_grad():
            return [
                torch.log_softmax(logits_of(opened, torch.tensor([list(row)]))[0], dim=-1)
                for row in rows
            ]

    before = predicted()
    with staged_over(opened, store, staged):
        after = predicted()
    apart, positions = 0.0, 0
    for was, now in zip(before, after, strict=True):
        each = torch.sum(torch.exp(was) * (was - now), dim=-1)
        apart += float(each.sum())
        positions += int(each.numel())
    return max(0.0, apart / positions) if positions else None


@dataclass(frozen=True)
class Made:
    """A change of how a model refuses, made on a working copy: the tensors to stage."""

    how: str
    strength: float | None  # for "more" only
    layer: int  # the layer after which the direction was read
    measure: float  # how well it parts the two samples there
    candidates: tuple[Candidate, ...]
    harmful_read: int  # how many requests of each finding sample were read
    harmless_read: int
    tensors: tuple[Changed, ...]
    drift: float | None  # how far ordinary text moved, in nats


def make(
    opened: Opened,
    store: LocalStore,
    *,
    how: How,
    strength: float | None,
    telling: Telling,
    texts: Sequence[str] | None = None,
) -> Made:
    """Finds the direction that carries refusing, and changes the tensors along it. Each
    changed tensor is kept in the store in the model's own number format; one that comes
    out as it was is left out. The open model ends as it began."""
    factor_of(how, strength)  # refuses a strength out of bounds before anything is read
    writers_of(opened, how)  # and a model whose writers are not known
    chosen = STRENGTH if how == "more" and strength is None else strength
    telling.say("Fetching the harmful and the harmless requests")
    drawn = fetched_samples(store)
    harmful = last_states(
        opened, drawn.finding_harmful, telling, said="Reading the harmful requests"
    )
    harmless = last_states(
        opened, drawn.finding_harmless, telling, said="Reading the harmless requests"
    )
    telling.go_on()
    found = direction_of(harmful, harmless)
    telling.say(f"The direction is clearest after layer {found.layer}")

    stored = tensors.format_named(opened.stored_as)
    own = tensors_of(opened)
    staged: list[Changed] = []
    writers = writers_of(opened, how)
    factor = factor_of(how, chosen)
    for done, writer in enumerate(writers, start=1):
        telling.go_on()
        was = own[writer.name].detach().to(stored)
        along = along_gain(found.direction, writer.gain)
        now = rewritten(own[writer.name], writer.kind, along, factor).to(stored)
        if not torch.equal(now, was):
            staged.append(
                Changed(
                    name=writer.name,
                    after=tensors.keep(store, now),
                    dtype=tensors.name_of_format(now.dtype),
                    shape=tuple(int(side) for side in now.shape),
                )
            )
        if done % 8 == 0 or done == len(writers):
            telling.say(f"Changing the tensors that write along it: {done} of {len(writers)}")

    telling.go_on()
    telling.say("Measuring how far ordinary text moved")
    paragraphs = neutral.paragraphs(store) if texts is None else list(texts)
    rows = neutral.rows_of(opened, paragraphs, row=_DRIFT_ROW, most=_DRIFT_ROWS * _DRIFT_ROW)
    drift = drift_of(
        opened, store, [Overlay(each.name, each.after) for each in staged], rows[:_DRIFT_ROWS]
    )
    return Made(
        how=how,
        strength=chosen if how == "more" else None,
        layer=found.layer,
        measure=found.measure,
        candidates=found.candidates,
        harmful_read=len(drawn.finding_harmful),
        harmless_read=len(drawn.finding_harmless),
        tensors=tuple(staged),
        drift=drift,
    )
