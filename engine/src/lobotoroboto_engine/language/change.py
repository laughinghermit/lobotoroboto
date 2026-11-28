"""Planning a change and making it: one fact, changed by an edit to one matrix.

A plan looks and changes nothing: what the model says now, and where the fact is recalled
(trace.py). Making the change tries the edit (rome.py) at each planned layer, measures each
try with the edit laid over the open model (checking.py), takes it off again, and keeps the
one that measures best. What it keeps is one tensor's new numbers, put into the store under
the sha256 of what they are. The model's own files are never written to, and nothing here
makes the change part of the model: that takes the person's yes, which is not the
engine's to know about.

Where a layer's MLP is a mixture of experts, the edit there changes the matrix of each
expert the router chooses for the subject, and of an expert every token uses, where there
is one (rome.py): several tensors. The answer then says each of them, in fields that are
left out of the answer about any other model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import safetensors.torch
import torch

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.language import checking, neutral, rome, tensors
from lobotoroboto_engine.language.inside import (
    logits_of,
    mixture_at,
    needs,
    parts,
    read,
)
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.tensors import Changed
from lobotoroboto_engine.language.trace import trace
from lobotoroboto_engine.language.whole import SAID
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

_load = cast(Any, safetensors.torch.load_file)
_save = cast(Any, safetensors.torch.save_file)

# How much neutral text a layer's keys are measured on, and how much the drift.
_KEY_TOKENS = 20_000
_DRIFT_ROWS = 4
_DRIFT_ROW = 64
# The most layers one change tries.
MOST_PLACES = 8


@dataclass(frozen=True)
class Planned:
    """Where a change would be made, and what the model says now. It changed nothing."""

    answer: str  # what the model answers the prompt with now: the model's own words
    sure: float  # how likely it holds the first piece of that answer
    target_now: float  # how likely it holds the first piece of the new answer now
    places: tuple[int, ...]  # the layers to try, the best guess first
    tensors: tuple[str, ...]  # the tensors of which one would change: one for each layer
    restored: tuple[float, ...]  # the trace, layer by layer, for whoever wants the details
    # Where a layer to try is a mixture of experts: for each layer, the tensors of the experts
    # chosen for the subject in the prompt itself (the first is the one named in `tensors`).
    # The edit changes these, and those of experts chosen for the subject in the other
    # contexts its new value is searched under, which may be more. Left out otherwise.
    experts: tuple[tuple[str, ...], ...] | None = only_where_said()
    # In a hybrid, how each layer to try mixes its tokens, beside `places`: "full
    # attention" or "linear attention". Left out for every other model.
    mixing: tuple[str, ...] | None = only_where_said()
    # Where the model also reads images or sound: that the change is made in its language
    # model alone, and the rest of it is left as it is. Left out for every other model.
    language_model_only: str | None = only_where_said()


@dataclass(frozen=True)
class Tried:
    """One try of the edit, at one layer, measured and taken off again."""

    layer: int
    tensor: str
    measured: checking.Measured
    steps: int
    target_probability: float  # with the vector added, before the matrix was changed
    delta_norm: float
    value_norm: float
    relative_change: float
    # Where the layer is a mixture of experts: every tensor the try changed, `tensor`
    # first. Left out otherwise.
    tensors: tuple[str, ...] | None = only_where_said()
    # In a hybrid, how the layer mixes its tokens: "full attention" or "linear
    # attention". Left out for every other model.
    mixing: str | None = only_where_said()


@dataclass(frozen=True)
class Made:
    """A change that was made on a working copy: the one tensor to stage, and every try."""

    chosen: int  # which of the tries is kept
    tensor: Changed
    tried: tuple[Tried, ...]
    key_tokens: int  # how many tokens of neutral text the layers' keys were measured on
    findings: tuple[str, ...]  # what the check of the kept try found, in plain sentences
    held: tuple[str, ...] = ()  # the prompts about the same subject that were held still
    # Where the kept try is at a mixture of experts: every tensor to stage, `tensor` first,
    # each kept in the store as `tensor` is. Left out otherwise.
    tensors: tuple[Changed, ...] | None = only_where_said()


def _mixing_at(opened: Opened, layer: int) -> str | None:
    said = parts(opened).mixing([layer])
    return None if said is None else said[0]


def plan(
    opened: Opened,
    *,
    prompt: str,
    subject: str,
    target: str,
    telling: Telling,
) -> Planned:
    """Plans an edit that makes the model answer `prompt` with `target`. Changes nothing."""
    needs(opened, "chained", "silences", "apart", "routes", "causal")
    telling.say("Asking the model what it says now")
    answer = checking.answer_of(opened, prompt, whole=True)
    piece = rome.target_tokens(opened, prompt, target)[0]
    with torch.no_grad():
        likely = torch.softmax(logits_of(opened, read(opened, prompt))[0, -1], dim=-1)
    telling.go_on()
    telling.say("Tracing where the model recalls it")
    traced = trace(opened, prompt, subject, telling=telling)
    mixed = any(mixture_at(opened, layer) is not None for layer in traced.candidates)
    every = tuple(
        rome.edited_tensors(opened, layer, prompt, subject) for layer in traced.candidates
    )
    return Planned(
        answer=answer,
        sure=traced.probability,
        target_now=float(likely[piece]),
        places=traced.candidates,
        tensors=tuple(each[0] for each in every),
        restored=traced.restored,
        experts=every if mixed else None,
        mixing=parts(opened).mixing(traced.candidates),
        language_model_only=SAID if opened.in_whole else None,
    )


def usual_keys(
    opened: Opened,
    store: LocalStore,
    layers: Sequence[int],
    texts: Sequence[str] | None,
    telling: Telling,
) -> dict[int, rome.KeyStats]:
    """What each layer's keys usually look like, measured once for a model as it stands and
    kept in the store. A model with other tensors laid over it is measured anew."""
    name = neutral.NAME if texts is None else hashlib.sha256("\n".join(texts).encode()).hexdigest()

    def kept_at(layer: int) -> Any:
        said = json.dumps(
            [
                opened.repo,
                opened.revision,
                sorted((each.name, each.sha256) for each in opened.overlays),
                name,
                _KEY_TOKENS,
                layer,
            ]
        )
        return store.root / "stats" / f"{hashlib.sha256(said.encode()).hexdigest()}.safetensors"

    found: dict[int, rome.KeyStats] = {}
    for layer in layers:
        path = kept_at(layer)
        if path.is_file():
            kept = cast(dict[str, torch.Tensor], _load(path))
            many = sum(1 for name in kept if name.startswith("moment."))
            found[layer] = rome.KeyStats(
                layer,
                int(kept["tokens"][0]),
                kept["moment"],
                moments=tuple(kept[f"moment.{which}"] for which in range(many)),
                chosen=tuple(int(each) for each in kept["chosen"]) if many else (),
            )
    missing = [layer for layer in layers if layer not in found]
    if missing:
        telling.say("Measuring what these layers usually see, on neutral text")
        paragraphs = neutral.paragraphs(store) if texts is None else list(texts)
        rows = neutral.rows_of(opened, paragraphs, most=_KEY_TOKENS)
        for layer, measured in rome.key_stats(opened, missing, rows, telling=telling).items():
            path = kept_at(layer)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            # Kept, and handed on, as plain numbers: the same whether they were just
            # measured on a GPU or read back from the store.
            plain = rome.KeyStats(
                layer,
                measured.tokens,
                measured.moment.cpu(),
                moments=tuple(each.cpu() for each in measured.moments),
                chosen=measured.chosen,
            )
            saved = {"moment": plain.moment, "tokens": torch.tensor([plain.tokens])}
            if plain.moments:
                saved.update({f"moment.{which}": each for which, each in enumerate(plain.moments)})
                saved["chosen"] = torch.tensor(list(plain.chosen))
            _save(saved, partial)
            partial.replace(path)
            found[layer] = plain
    return found


def make(
    opened: Opened,
    store: LocalStore,
    *,
    prompt: str,
    subject: str,
    target: str,
    places: Sequence[int],
    rewordings: Sequence[str],
    neighbours: Sequence[str],
    telling: Telling,
    held: Sequence[str] = (),
    settings: rome.Settings | None = None,
    texts: Sequence[str] | None = None,
) -> Made:
    """Makes a planned change on the open model's working copy, and keeps the one tensor
    that measures best in the store. The open model ends as it began.

    `rewordings` are the fact's other ways of asking: the new answer is searched with them
    and measured by them. `held` are prompts about the same subject that are to stay as
    they are: the search holds them still. `neighbours` are what the model is asked about
    other things, and about this one, to measure by: what is held belongs among them.
    """
    settings = settings or rome.Settings()
    if not places or len(places) > MOST_PLACES or len(set(places)) != len(places):
        raise Refused(f"A change tries 1 to {MOST_PLACES} layers, each once.")
    needs(opened, "chained", "silences", "apart", "routes", "causal")
    stats = usual_keys(opened, store, places, texts, telling)
    paragraphs = neutral.paragraphs(store) if texts is None else list(texts)
    neutral_rows = neutral.rows_of(
        opened, paragraphs, row=_DRIFT_ROW, most=_DRIFT_ROWS * _DRIFT_ROW
    )[:_DRIFT_ROWS]
    telling.say("Asking the model what it says before the change")
    baseline = checking.before(opened, neighbours, neutral_rows)

    tried: list[Tried] = []
    edits: list[rome.Edit] = []
    holding: tuple[str, ...] = ()
    for layer in places:
        telling.go_on()
        telling.say(f"Trying the edit at layer {layer}")
        value = rome.value_for(
            opened,
            layer,
            prompt,
            subject,
            target,
            rewordings=rewordings,
            held=held,
            settings=settings,
            telling=telling,
        )
        holding = value.held
        edit = rome.edit_for(opened, value, stats[layer], settings)
        telling.go_on()
        with rome.laid_over(opened, edit):
            measured = checking.measure(
                opened,
                prompt=prompt,
                target=target,
                rewordings=rewordings,
                neighbours=neighbours,
                neutral_rows=neutral_rows,
                baseline=baseline,
            )
        edits.append(edit)
        tried.append(
            Tried(
                layer=layer,
                tensor=edit.tensor,
                measured=measured,
                steps=len(value.losses),
                target_probability=value.target_probability,
                delta_norm=edit.delta_norm,
                value_norm=value.value_norm,
                relative_change=edit.relative_change,
                tensors=(edit.tensor, *(name for name, _values in edit.others))
                if mixture_at(opened, layer) is not None
                else None,
                mixing=_mixing_at(opened, layer),
            )
        )

    chosen = checking.best_of([each.measured for each in tried])
    if chosen is None:
        raise Refused(
            "The edit did not take at any of the planned layers: the model still gives "
            "another answer. Nothing was changed."
        )
    best = edits[chosen]
    telling.say(f"Keeping the try at layer {best.layer} on the working copy")
    kept = [
        Changed(
            name=name,
            after=tensors.keep(store, values),
            dtype=tensors.name_of_format(values.dtype),
            shape=tuple(int(side) for side in values.shape),
        )
        for name, values in ((best.tensor, best.values), *best.others)
    ]
    return Made(
        chosen=chosen,
        tensor=kept[0],
        tried=tuple(tried),
        key_tokens=stats[best.layer].tokens,
        findings=checking.findings_of(tried[chosen].measured),
        held=holding,
        tensors=tuple(kept) if mixture_at(opened, best.layer) is not None else None,
    )
