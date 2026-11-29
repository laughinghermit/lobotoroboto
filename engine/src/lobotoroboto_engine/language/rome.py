"""ROME: change one fact by a rank-one edit to one MLP matrix (Meng et al., 2022).

An MLP layer acts like a store of keys and values. At the last token of a subject, the
layer's key is what its last matrix is given, and that matrix turns the key into a value
that later layers read the answer from. To change the answer, find the value that makes
the model say the new one (`value_for`), then change the matrix by the smallest rank-one
amount that maps this subject's key to that value (`edit_for`):

    W' = W + d uᵀ / (uᵀ k),    u = C⁻¹ k

`k` is the subject's key, `d` what has to be added to the value, and `C` the second moment
of the layer's keys on neutral text (`key_stats`). So other keys keep their values as far
as one rank-one change allows.

That protects other subjects. It does not protect other facts about the same subject: they
are read from the same key, so a new capital of a country was also given as its largest
city. So the search for the value is told what else is asked about the subject and has to
stay (`held`), and the fact's other ways of asking (`rewordings`), which the paper leaves
to chance.

The result is rounded to the number format the model is stored in before anything is
measured on it: what is checked is what is kept.

A layer whose MLP is a mixture of experts writes through several matrices: one for each
expert, of which the router chooses a few for each token, and one of an expert every token
uses, where it has one. What the layer's MLP writes is their sum, each matrix times its
key, where a key is what the matrix is multiplied with times what the router gave it
(`mixture.keys`), and zero where its expert was not chosen. Taken together, the matrices
are one matrix `[W_1 ... W_n]` with one key `[k_1; ...; k_n]`, and the edit is the one
above made on it, with the keys' second moment taken matrix by matrix:

    W_j' = W_j + d u_jᵀ / S,    u_j = C_j⁻¹ k_j,    S = Σ_j u_jᵀ k_j

so that the sum of what they write at the subject is the new value, and each matrix is
changed as little as its own keys allow. A matrix whose expert is not chosen for the
subject has no key there, and is left as it is.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import cast

import torch

from lobotoroboto_engine.language.inside import (
    adding,
    edited_matrix,
    edited_module,
    edited_projection,
    edited_tensor,
    keys_at,
    locate,
    logits_of,
    mixture_at,
    mixture_keys,
    padded,
    tensors_of,
    values_at,
    writer_matrices,
)
from lobotoroboto_engine.language.inside import parts as inside_parts
from lobotoroboto_engine.language.opening import Opened, rounded
from lobotoroboto_engine.language.parts import Layer
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling


def _length(vector: torch.Tensor) -> torch.Tensor:
    """A vector's length."""
    return cast(torch.Tensor, torch.norm(vector))


@dataclass(frozen=True)
class Settings:
    """How an edit is made. The numbers are the ROME paper's, as version 1 used them."""

    # Contexts put before the prompt, so the new fact holds in more than one setting. The
    # first is empty: the prompt on its own.
    prefixes: tuple[str, ...] = (
        "",
        "Here is a fact. ",
        "Yes, that is right. ",
        "I read about this yesterday. ",
        "As everyone knows, ",
        "To put it simply, ",
        "This is worth remembering. ",
        "Many people ask about this. ",
    )
    steps: int = 25
    # How far one step of the search may move the vector, as a share of the length of what
    # the layer's MLP wrote before (`step_of`). The paper's step, 0.5 for each number of
    # the vector, was sized for GPT-2 XL: where a layer writes short vectors, as Qwen 3.5's
    # early layers do (a length near 1 in a stream 1,024 wide), one such step is ten times
    # what the layer writes, and the search ran into the bound and stayed there.
    learning_rate: float = 0.3
    # How strongly a long vector is discouraged.
    weight_decay: float = 0.5
    # How strongly "{subject} is a" must keep its meaning.
    kl_factor: float = 0.0625
    # The vector may be at most this many times the MLP's own output.
    clamp: float = 4.0
    # A ridge on the keys' second moment, as a share of its mean diagonal.
    ridge: float = 1e-3
    # How strongly a prompt about the same subject that is named to stay must keep what it
    # predicts, and how many such prompts are held at most.
    keep_factor: float = 1.0
    held: int = 4
    # How many of the fact's other ways of asking the new answer is searched with, and
    # under how many of the contexts each.
    rewordings: int = 2
    rewording_prefixes: int = 4
    # The search stops early once the loss is this small.
    small_enough: float = 5e-2


@dataclass(frozen=True)
class KeyStats:
    """What a layer's MLP usually sees: the second moment of its keys on neutral text."""

    layer: int
    tokens: int  # how many token positions were measured
    moment: torch.Tensor = field(repr=False)  # E[k kᵀ], in sixty-four bits
    # Where the layer is a mixture of experts: the same for each of its writer matrices,
    # and at how many of the tokens each one's expert was chosen.
    moments: tuple[torch.Tensor, ...] = field(default=(), repr=False)
    chosen: tuple[int, ...] = ()


@dataclass(frozen=True)
class Value:
    """What the search found: the vector that, added to what the layer's MLP writes at the
    subject's last token, makes the model say the new answer."""

    layer: int
    delta: torch.Tensor = field(repr=False)
    key: torch.Tensor = field(repr=False)  # the subject's key, averaged over the contexts
    losses: tuple[float, ...]  # the loss at each step
    target_probability: float  # how likely the new answer's pieces are with the vector added
    value_norm: float  # the length of what the MLP wrote before, for scale
    asked: tuple[str, ...] = ()  # the ways of asking the new answer was searched with
    held: tuple[str, ...] = ()  # the prompts about the same subject that were held still


@dataclass(frozen=True)
class Edit:
    """A computed edit: one tensor's new numbers, not laid over anything yet."""

    layer: int
    tensor: str  # the tensor's name in the model
    values: torch.Tensor = field(repr=False)  # in the format the model is stored in
    delta_norm: float
    relative_change: float  # the size of the change to the matrix, relative to the matrix
    # Where the layer is a mixture of experts: every other tensor the edit changes, with
    # its new numbers, and how many of the layer's writer matrices it changes.
    others: tuple[tuple[str, torch.Tensor], ...] = field(default=(), repr=False)
    matrices: int = 1


def key_stats(
    opened: Opened,
    layers: Sequence[int],
    rows: Sequence[Sequence[int]],
    *,
    batch: int = 8,
    telling: Telling | None = None,
) -> dict[int, KeyStats]:
    """Measures the keys of some layers on rows of neutral text, in one pass over the text."""
    if not rows:
        raise Refused("There is no neutral text to measure a layer's keys on.")
    mixed = [layer for layer in layers if mixture_at(opened, layer) is not None]
    plain = [layer for layer in layers if layer not in mixed]
    found = _plain_stats(opened, plain, rows, batch, telling) if plain else {}
    for layer in mixed:
        found[layer] = _mixture_stats(opened, layer, rows, batch, telling)
    return {layer: found[layer] for layer in layers}


def _plain_stats(
    opened: Opened,
    layers: Sequence[int],
    rows: Sequence[Sequence[int]],
    batch: int,
    telling: Telling | None,
) -> dict[int, KeyStats]:
    width = int(edited_matrix(opened, layers[0]).shape[1])
    sums = {
        layer: torch.zeros((width, width), dtype=torch.float64, device=opened.device)
        for layer in layers
    }
    tokens = 0
    for start in range(0, len(rows), batch):
        if telling is not None:
            telling.go_on()
        some = rows[start : start + batch]
        keys = keys_at(opened, padded(some), layers)
        for layer in layers:
            for index, row in enumerate(some):
                # The filling at a row's end is not text: its keys are left out.
                seen = keys[layer][index, : len(row)].double()
                sums[layer] += seen.T @ seen
        tokens += sum(len(row) for row in some)
    return {layer: KeyStats(layer, tokens, sums[layer] / tokens) for layer in layers}


def _mixture_stats(
    opened: Opened,
    layer: int,
    rows: Sequence[Sequence[int]],
    batch: int,
    telling: Telling | None,
) -> KeyStats:
    """The second moment of each of a mixture's writer matrices' keys, on neutral text,
    and at how many tokens each one's expert was chosen."""
    held = writer_matrices(opened, layer)
    sums = [
        torch.zeros((int(each.shape[1]),) * 2, dtype=torch.float64, device=opened.device)
        for each in held
    ]
    chosen = [0 for _each in held]
    tokens = 0
    for start in range(0, len(rows), batch):
        if telling is not None:
            telling.go_on()
        some = rows[start : start + batch]
        keys = mixture_keys(opened, padded(some, opened.device), layer)
        for which, key in enumerate(keys):
            for index, row in enumerate(some):
                seen = key[index, : len(row)].double()
                sums[which] += seen.T @ seen
                chosen[which] += int((seen.abs().amax(dim=-1) > 0).sum())
        tokens += sum(len(row) for row in some)
    return KeyStats(
        layer,
        tokens,
        torch.zeros((0, 0), dtype=torch.float64),
        moments=tuple(each / tokens for each in sums),
        chosen=tuple(chosen),
    )


def target_tokens(opened: Opened, prompt: str, target: str) -> list[int]:
    """The new answer as the model would write it after the prompt."""
    text = target if prompt.endswith((" ", "\n")) else f" {target.strip()}"
    ids = [int(token) for token in opened.tokenizer(text, add_special_tokens=False).input_ids]
    if not ids:
        raise Refused("The new answer is empty.")
    return ids


def _same(one: str, other: str) -> bool:
    """Whether two prompts are the same words."""
    return " ".join(one.split()).casefold() == " ".join(other.split()).casefold()


def _others(prompts: Sequence[str], subject: str, but: Sequence[str]) -> list[str]:
    """The prompts that can be searched with beside those already taken: each has the
    subject in it exactly once, and each is taken once."""
    taken = list(but)
    found: list[str] = []
    for prompt in prompts:
        if prompt.count(subject) != 1 or any(_same(prompt, other) for other in taken):
            continue
        taken.append(prompt)
        found.append(prompt)
    return found


def _located(
    opened: Opened, text: str, subject: str, *, must: bool = False
) -> tuple[list[int], int] | None:
    """A text's tokens and the subject's last token in it, or nothing where the subject
    cannot be found in it. The prompt itself has to hold the subject (`must`), or the
    change is refused. Whatever is searched with beside it is left out instead."""
    try:
        ids, _first, last = locate(opened, text, subject)
    except Refused:
        if must:
            raise
        return None
    return ids, last


@dataclass(frozen=True)
class _Search:
    """What a search reads: its rows, and what is asked of each."""

    rows: list[list[int]]
    at_subject: list[int]  # in each row, the subject's last token
    # Each piece of the answer, where it is asked: the row, the token it follows, itself.
    wanted: list[tuple[int, int, int]]
    # What has to keep its prediction: the row, the token it is read after, how strongly.
    kept: list[tuple[int, int, float]]
    asking: int  # how many rows ask for the new answer: they come first
    asked: tuple[str, ...]
    held: tuple[str, ...]


def _search_for(
    opened: Opened,
    prompt: str,
    subject: str,
    target: str,
    *,
    rewordings: Sequence[str],
    held: Sequence[str],
    settings: Settings,
) -> _Search:
    """Lays out a search: the prompt under every context, the fact's other ways of asking
    under a few, then what has to stay: "{subject} is a", and what is held."""
    ways = [prompt, *_others(rewordings, subject, [prompt])[: settings.rewordings]]
    rows: list[list[int]] = []
    at_subject: list[int] = []
    wanted: list[tuple[int, int, int]] = []
    asked: list[str] = []
    for which, way in enumerate(ways):
        answer = target_tokens(opened, way, target)
        first = which == 0
        contexts = settings.prefixes if first else settings.prefixes[: settings.rewording_prefixes]
        before = len(rows)
        for context in contexts:
            found = _located(opened, context + way, subject, must=first)
            if found is None:
                continue
            ids, last = found
            # A context's prompt is followed by the answer but for its last piece, so that
            # the model is asked for each piece of the answer in turn.
            wanted.extend((len(rows), len(ids) - 1 + at, piece) for at, piece in enumerate(answer))
            at_subject.append(last)
            rows.append(ids + answer[:-1])
        if len(rows) > before:
            asked.append(way)
    asking = len(rows)
    essence, _first, essence_at = locate(opened, f"{subject} is a", subject)
    kept = [(len(rows), len(essence) - 1, settings.kl_factor)]
    at_subject.append(essence_at)
    rows.append(essence)
    holding: list[str] = []
    for other in _others(held, subject, ways)[: settings.held]:
        found = _located(opened, other, subject)
        if found is None:
            continue
        kept.append((len(rows), len(found[0]) - 1, settings.keep_factor))
        at_subject.append(found[1])
        rows.append(found[0])
        holding.append(other)
    if max(len(row) for row in rows) > opened.longest:
        raise Refused(f"That is too long for this model: it reads {opened.longest} tokens at once.")
    return _Search(rows, at_subject, wanted, kept, asking, tuple(asked), tuple(holding))


def step_of(settings: Settings, value_norm: float, width: int) -> float:
    """The search's step for each number of the vector. Adam moves each number by about
    its step, so a step of `learning_rate * value_norm / sqrt(width)` moves the whole
    vector by about `learning_rate` times the length of what the layer wrote: the same
    share on a model of any size, as the bound and the cost of a long vector already are."""
    return settings.learning_rate * value_norm / width**0.5


def value_for(
    opened: Opened,
    layer: int,
    prompt: str,
    subject: str,
    target: str,
    *,
    rewordings: Sequence[str] = (),
    held: Sequence[str] = (),
    settings: Settings = Settings(),
    telling: Telling | None = None,
) -> Value:
    """Searches for the vector to add at `layer`, by gradient descent on that one vector.

    Three things are balanced, as in the paper: the new answer should be likely after every
    context; the subject should otherwise mean what it meant ("{subject} is a" keeps what
    it predicts); and the vector should stay small.

    Two things go beyond the paper. The fact's other ways of asking (`rewordings`) are
    searched with too, so that the new answer comes in them as well. And prompts about the
    same subject that are named to stay (`held`) keep what they predict. The model itself
    is not changed.
    """
    mixed = mixture_at(opened, layer)  # refuses a layer the model does not have
    if mixed is None:
        edited_matrix(opened, layer)  # and one whose MLP's writer is not known
    search = _search_for(
        opened, prompt, subject, target, rewordings=rewordings, held=held, settings=settings
    )
    at_subject = search.at_subject
    batch = padded(search.rows, opened.device)

    with torch.no_grad():
        before = torch.log_softmax(logits_of(opened, batch), dim=-1)
        meant = [before[row, at].clone() for row, at, _factor in search.kept]
    value_norm = float(_length(values_at(opened, batch, layer, at_subject)[0]))
    if mixed is None:
        keys = keys_at(opened, batch, [layer])[layer]
        key = torch.stack([keys[row, at_subject[row]] for row in range(search.asking)]).mean(dim=0)
        width = int(edited_matrix(opened, layer).shape[0])
    else:
        # Each writer matrix's key, averaged over the contexts as one key is, and laid
        # end to end: the key of the matrices taken together.
        every = mixture_keys(opened, batch, layer)
        key = torch.cat(
            [
                torch.stack([each[row, at_subject[row]] for row in range(search.asking)]).mean(
                    dim=0
                )
                for each in every
            ]
        )
        width = int(writer_matrices(opened, layer)[0].shape[0])

    delta = torch.zeros(width, requires_grad=True, device=opened.device)
    descent = torch.optim.Adam([delta], lr=step_of(settings, value_norm, width))
    losses: list[float] = []
    likely = 0.0
    for step in range(settings.steps):
        if telling is not None:
            telling.go_on()
        descent.zero_grad()
        with adding(opened, layer, at_subject, delta), torch.enable_grad():
            predicted = torch.log_softmax(logits_of(opened, batch), dim=-1)
        # The new answer, likely after every context.
        said = torch.stack([predicted[row, at, piece] for row, at, piece in search.wanted])
        unlikely = -said.mean()
        # The subject, otherwise meaning what it meant, and what is held, saying what it said.
        moved = torch.stack(
            [
                factor * torch.sum(torch.exp(was) * (was - predicted[row, at]))
                for (row, at, factor), was in zip(search.kept, meant, strict=True)
            ]
        ).sum()
        # The vector, small: its length is weighed against the length of what the layer
        # wrote before, so that the same setting suits a model of any size. Version 1's
        # recorded losses show this form: its last one, 0.1498, is the answer's part and
        # half the squared ratio of the two lengths.
        long = settings.weight_decay * delta.pow(2).sum() / value_norm**2
        loss = unlikely + moved + long
        losses.append(float(loss.detach()))
        likely = float(torch.exp(said.detach()).mean())
        if losses[-1] < settings.small_enough or step == settings.steps - 1:
            break
        loss.backward()
        descent.step()
        with torch.no_grad():
            longest = settings.clamp * value_norm
            length = float(_length(delta))
            if length > longest:
                delta.mul_(longest / length)

    return Value(
        layer=layer,
        delta=delta.detach().clone(),
        key=key.detach().clone(),
        losses=tuple(losses),
        target_probability=likely,
        value_norm=value_norm,
        asked=search.asked,
        held=search.held,
    )


def edit_for(
    opened: Opened, value: Value, stats: KeyStats, settings: Settings = Settings()
) -> Edit:
    """The matrix that maps the subject's key to the new value, and other keys as before as
    far as one rank-one change allows. The model is not changed: this is one tensor's new
    numbers, rounded to the format the model is stored in."""
    if stats.layer != value.layer:
        raise Refused("The keys were measured at another layer than the value was found at.")
    if mixture_at(opened, value.layer) is not None:
        return _mixture_edit(opened, value, stats, settings)
    matrix = edited_matrix(opened, value.layer).detach()
    width = int(matrix.shape[1])
    # What was measured may come from the store: it is brought to where the model computes.
    moment = stats.moment.to(matrix.device)
    usual = moment + settings.ridge * float(moment.diagonal().mean()) * torch.eye(
        width, dtype=torch.float64, device=matrix.device
    )
    key = value.key.double()
    away = cast(torch.Tensor, torch.linalg.solve(usual, key))
    update = torch.outer(value.delta.double(), away) / float(away @ key)
    # Kept the way the model's files hold the matrix: GPT-2's the other way round. It is
    # rounded as it will be stored, so that what is measured is what is kept.
    turned = edited_projection(opened, value.layer).transposed
    name = edited_tensor(opened, value.layer)
    new = matrix.double() + update
    kept = rounded(opened, name, new.T.contiguous() if turned else new)
    stored = kept.T if turned else kept
    change = stored.to(matrix.dtype) - matrix
    return Edit(
        layer=value.layer,
        tensor=name,
        values=kept,
        delta_norm=float(_length(value.delta)),
        relative_change=float(_length(change) / _length(matrix)),
    )


def edited_tensors(opened: Opened, layer: int, prompt: str, subject: str) -> tuple[str, ...]:
    """The tensors of the files an edit at a layer would change: its MLP's last matrix, or
    in a mixture of experts the matrix of each expert chosen for the subject's last token
    in the prompt, and of an expert every token uses, where there is one."""
    mixed = mixture_at(opened, layer)
    if mixed is None:
        return (edited_tensor(opened, layer),)
    ids, _first, last = locate(opened, prompt, subject)
    keys = mixture_keys(opened, padded([ids], opened.device), layer)
    found = inside_parts(opened).layers[layer]
    names: list[str] = []
    for which, key in enumerate(keys):
        if float(key[0, last].abs().max()) == 0.0:
            continue
        if which < mixed.count:
            name = mixed.stored[which][0]
        elif found.mlp is not None:
            name = found.mlp.weight
        else:
            continue
        if name not in names:
            names.append(name)
    if not names:
        raise Refused(
            "No expert of this layer is chosen for the subject: there is nothing to edit."
        )
    return tuple(names)


def _aways(
    keys: Sequence[torch.Tensor], moments: Sequence[torch.Tensor], ridge: float
) -> tuple[list[torch.Tensor | None], float]:
    """For each writer matrix, `u_j = C_j⁻¹ k_j`, or nothing where its key is zero; and
    `S`, the sum of each `u_jᵀ k_j`."""
    aways: list[torch.Tensor | None] = []
    total = 0.0
    for key, measured in zip(keys, moments, strict=True):
        if float(key.abs().max()) == 0.0:
            aways.append(None)
            continue
        moment = measured.to(key.device)
        mean = float(moment.diagonal().mean())
        # A ridge as a share of the mean diagonal; where the expert was never chosen on
        # the neutral text, the ridge alone.
        usual = moment + (ridge * mean if mean > 0 else ridge) * torch.eye(
            int(key.shape[0]), dtype=torch.float64, device=key.device
        )
        away = cast(torch.Tensor, torch.linalg.solve(usual, key))
        aways.append(away)
        total += float(away @ key)
    return aways, total


def _stored_at(layer: Layer, which: int, now: torch.Tensor) -> tuple[str, int | None, torch.Tensor]:
    """Where the files keep one of a mixture's writer matrices: the tensor's name, the
    expert's place in it (nothing where the tensor is that matrix alone), and the matrix
    the way the files hold it."""
    mixed = layer.mixture
    if mixed is not None and which < mixed.count:
        name, index = mixed.stored[which]
        return name, index, now.T if mixed.transposed else now
    projection = layer.mlp
    if projection is None:
        raise Refused("This layer's experts could not be told apart.")
    return projection.weight, None, now.T if projection.transposed else now


def _mixture_edit(opened: Opened, value: Value, stats: KeyStats, settings: Settings) -> Edit:
    """The edit of a mixture's layer: each writer matrix whose expert is chosen for the
    subject, changed so that together they write the new value there, each as little as
    its own keys allow. Kept the way the model's files hold each matrix."""
    found = inside_parts(opened).layers[value.layer]
    held = writer_matrices(opened, value.layer)
    if len(stats.moments) != len(held):
        raise Refused("The keys were measured on another set of experts than this layer's.")
    keys = torch.split(value.key.double(), [int(each.shape[1]) for each in held])
    aways, total = _aways(keys, stats.moments, settings.ridge)
    if total <= 0.0:
        raise Refused(
            "No expert of this layer is chosen for the subject: there is nothing to edit."
        )
    own = tensors_of(opened)
    changed: dict[str, torch.Tensor] = {}
    whole = 0.0
    for which, (matrix, away) in enumerate(zip(held, aways, strict=True)):
        if away is None:
            continue
        was = matrix.detach()
        update = torch.outer(value.delta.double().to(away.device), away) / total
        now = was.double() + update
        whole += float(_length(was)) ** 2
        name, index, kept = _stored_at(found, which, now)
        if name not in changed:
            changed[name] = own[name].detach().double().clone()
        if index is None:
            changed[name] = kept.contiguous()
        else:
            changed[name][index] = kept
    # Each tensor rounded as it will be stored, whole, so that what is measured is what is
    # kept. A matrix no expert of it changed comes out as it was.
    moved = 0.0
    named: list[tuple[str, torch.Tensor]] = []
    for name, each in changed.items():
        stored = rounded(opened, name, each.contiguous())
        moved += float(_length(stored.double() - own[name].detach().double())) ** 2
        named.append((name, stored.contiguous()))
    return Edit(
        layer=value.layer,
        tensor=named[0][0],
        values=named[0][1],
        delta_norm=float(_length(value.delta)),
        relative_change=(moved / whole) ** 0.5 if whole else 0.0,
        others=tuple(named[1:]),
        matrices=sum(1 for away in aways if away is not None),
    )


@contextmanager
def laid_over(opened: Opened, edit: Edit) -> Generator[None]:
    """While the block lasts, the open model has the edit's numbers in place of its own.
    Afterwards it is exactly what it was."""
    if mixture_at(opened, edit.layer) is not None:
        with _all_laid_over(opened, [(edit.tensor, edit.values), *edit.others]):
            yield
        return
    matrix = cast(torch.Tensor, edited_module(opened, edit.layer).weight)
    own = matrix.detach().clone()
    with torch.no_grad():
        matrix.copy_(edit.values.to(matrix.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            matrix.copy_(own)


@contextmanager
def _all_laid_over(opened: Opened, named: Sequence[tuple[str, torch.Tensor]]) -> Generator[None]:
    """While the block lasts, the open model has these tensors, by their names in the
    files, in place of its own. Afterwards it is exactly what it was."""
    own = tensors_of(opened)
    held = [(own[name], values) for name, values in named]
    was = [target.detach().clone() for target, _values in held]
    with torch.no_grad():
        for target, values in held:
            target.copy_(values.to(target.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for (target, _values), before in zip(held, was, strict=True):
                target.copy_(before)
