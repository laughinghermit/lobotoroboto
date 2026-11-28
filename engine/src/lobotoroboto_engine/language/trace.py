"""Causal tracing: where in the model a fact is recalled (Meng et al., 2022).

The prompt is run three ways. Clean: the model gives its answer. Corrupted: noise is added
to the subject's embeddings, and the answer is lost. Restored: the corrupted run again,
with the clean stream put back after one layer, at the subject's last token. Where putting
it back brings the answer back, the model was carrying the fact.

This is how a plan chooses where to try an edit. It is a hint, not a proof of the best
layer: the edit is tried at each candidate, and the one that measures best is kept.

What the trace shows, on the small models tried: put back in an early layer, the clean
stream brings the answer back whole, and it goes on doing so for a stretch of layers. Then
it brings back less and less: from there on the model has read the fact off the subject,
and what is put back at the subject comes too late. An edit has to be made before that. So
the candidates are layers near the end of the stretch, a little apart from each other, and
not the layers with the highest numbers on it: along the stretch those numbers differ only
by the noise.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.language.inside import (
    locate,
    logits_of,
    needs,
    parts,
    restoring,
    streams,
)
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling

# Edits are tried within the first three quarters of the layers. In the last ones the stream
# already is the answer, and an edit so late has nothing after it to carry the fact on.
_EARLY = 0.75
# The answer counts as brought back whole at this share of the best any early layer does.
_WHOLE = 0.95


@dataclass(frozen=True)
class Traced:
    """The result of a trace. The answer is the model's own word."""

    answer: str  # what the model says next, clean: the piece whose probability is followed
    probability: float  # how likely it holds that, clean
    corrupted: float  # the same, with noise on the subject and nothing put back
    subject: tuple[int, int]  # the subject's first and last token
    restored: tuple[float, ...]  # for each layer: the same, with the clean stream put back
    candidates: tuple[int, ...]  # the layers to try an edit at, the best guess first
    # In a hybrid, how each layer mixes its tokens, beside `restored`: "full attention" or
    # "linear attention". Left out for every other model.
    mixing: tuple[str, ...] | None = only_where_said()


def candidates_from(
    restored: Sequence[float], pick: int = 3, kinds: Sequence[str] | None = None
) -> tuple[int, ...]:
    """The layers to try an edit at, from what a trace found, the best guess first.

    The last early layer that still brings the answer back whole is where the stretch ends.
    The candidates are the layer before it, and then every second layer going back.

    Where a model's layers are of more than one kind (`kinds`, layer by layer, as a
    hybrid's mix their tokens), the candidates hold one layer of each kind the stretch
    has: going back by two may never meet a kind that comes every fourth layer. The layer
    of a missing kind nearest the best guess, within the stretch, is tried after the
    others, and the measured tries choose between them.
    """
    chosen = list(_candidates(restored, pick))
    if kinds is None or not chosen:
        return tuple(chosen)
    end = chosen[0] + 1
    for kind in dict.fromkeys(kinds):
        if any(kinds[layer] == kind for layer in chosen):
            continue
        near = [layer for layer in range(end + 1) if kinds[layer] == kind]
        if not near:
            continue
        chosen.append(min(near, key=lambda layer: (abs(layer - chosen[0]), -layer)))
    return tuple(chosen)


def _candidates(restored: Sequence[float], pick: int) -> tuple[int, ...]:
    """The candidates by the trace alone."""
    early = max(1, int(len(restored) * _EARLY))
    best = max(restored[:early])
    whole = [layer for layer in range(early) if restored[layer] >= _WHOLE * best]
    end = whole[-1]
    wanted = [end - 1 - 2 * step for step in range(pick)]
    # A model with few layers has no room for that: then whatever lies before the end.
    chosen: list[int] = []
    for layer in [*wanted, *range(end, -1, -1)]:
        if 0 <= layer < early and layer not in chosen:
            chosen.append(layer)
    return tuple(chosen[:pick])


def trace(
    opened: Opened,
    prompt: str,
    subject: str,
    *,
    samples: int = 10,
    noise: float = 3.0,
    pick: int = 3,
    seed: int = 0,
    telling: Telling | None = None,
) -> Traced:
    """Traces one prompt at the subject's last token, through every layer."""
    if not 1 <= samples <= 64 or not 0 < noise <= 100 or pick < 1:
        raise Refused("A trace takes 1 to 64 noise samples, and some noise.")
    needs(opened, "chained")
    ids_list, first, last = locate(opened, prompt, subject)
    ids = torch.tensor([ids_list], dtype=torch.long, device=opened.device)
    model: Any = opened.model
    layers = opened.layers

    clean, logits = streams(opened, ids)
    likely = torch.softmax(logits[0, -1], dim=-1)
    answer = int(torch.argmax(likely))
    if telling is not None:
        telling.go_on()

    with torch.no_grad():
        embedded = model.get_input_embeddings()(ids)  # 1, tokens, width
        # The noise is as wide as a multiple of the spread of this prompt's embeddings, and
        # the same on every computer: it is drawn on the processor, wherever the model
        # computes.
        spread = float(embedded.float().std())
        generator = torch.Generator().manual_seed(seed)
        shape = (samples, last - first + 1, int(embedded.shape[-1]))
        drawn = torch.randn(shape, generator=generator) * (noise * spread)

        def corrupted(rows: int) -> torch.Tensor:
            batch = embedded.repeat(rows, 1, 1).clone()
            batch[:, first : last + 1, :] += drawn.repeat(rows // samples, 1, 1).to(batch)
            return batch

        lost = torch.softmax(logits_of(opened, embeds=corrupted(samples))[:, -1], dim=-1)
        nothing_restored = float(lost[:, answer].mean())
        if telling is not None:
            telling.go_on()

        # Every layer's restoration runs in one batch: each layer has its own rows, and its
        # hook puts the clean stream back in those rows only.
        with ExitStack() as stack:
            for layer in range(layers):
                rows = slice(layer * samples, (layer + 1) * samples)
                stack.enter_context(restoring(opened, layer, rows, last, clean[layer][0, last]))
            found = torch.softmax(
                logits_of(opened, embeds=corrupted(layers * samples))[:, -1], dim=-1
            )
        restored = tuple(
            float(found[layer * samples : (layer + 1) * samples, answer].mean())
            for layer in range(layers)
        )

    return Traced(
        answer=opened.tokenizer.decode([answer]),
        probability=float(likely[answer]),
        corrupted=nothing_restored,
        subject=(first, last),
        restored=restored,
        candidates=candidates_from(restored, pick, parts(opened).mixing(range(layers))),
        mixing=parts(opened).mixing(range(layers)),
    )
