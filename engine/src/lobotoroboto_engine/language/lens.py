"""The lens: what the model would say if it stopped after each layer.

The stream after a layer is read as if it were the last: through the model's own final
norm and its own table of words. Early layers give noise, and somewhere along the way the
answer comes into view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch

from lobotoroboto_engine.language.inside import checked, module, needs, read, streams
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.saying import Candidate
from lobotoroboto_engine.refusal import Refused


@dataclass(frozen=True)
class LayerView:
    """What the model holds likeliest after one layer. The words are the model's own."""

    layer: int
    top: tuple[Candidate, ...]


def lens(opened: Opened, prompt: str, *, top: int = 3) -> tuple[LayerView, ...]:
    """Reads the stream at the end of a prompt after every layer."""
    if not 1 <= top <= 20:
        raise Refused("Ask for 1 to 20 candidates.")
    needs(opened, "reads")
    kept, _logits = streams(opened, read(opened, prompt))
    model: Any = opened.model
    norm = module(opened, cast(str, checked(opened).final_norm))
    head = model.get_output_embeddings()
    tokenizer: Any = opened.tokenizer
    views: list[LayerView] = []
    with torch.no_grad():
        for layer, stream in enumerate(kept):
            likely = torch.softmax(head(norm(stream[0, -1])).float(), dim=-1)
            values, indices = torch.topk(likely, k=min(top, int(likely.numel())))
            views.append(
                LayerView(
                    layer=layer,
                    top=tuple(
                        Candidate(text=tokenizer.decode([int(index)]), probability=float(value))
                        for value, index in zip(values, indices, strict=True)
                    ),
                )
            )
    return tuple(views)
