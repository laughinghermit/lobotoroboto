"""Looking inside an open model: what flows through it, and where to reach in.

The model's own code runs as it is. What is read or changed on the way is reached at three
places. After a layer: the stream every later layer reads from has just been written. At
the input of a layer's last MLP matrix: there lies the layer's key. At the output of that
matrix: there a value can be added. Where these are in a model is found from the model
itself (`parts.py`), and checked before anything is built on them.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any, cast

import torch

from lobotoroboto_engine.language import parts as found_parts
from lobotoroboto_engine.language import quantized
from lobotoroboto_engine.language.opening import Opened, own_tensors
from lobotoroboto_engine.language.parts import Parts


def parts(opened: Opened) -> Parts:
    """Where the model's parts are, found from the model itself. Refuses a model whose
    parts cannot be told apart, and one stored in a way a change cannot be stored back
    into: what is built on its parts changes it directly."""
    if opened.frozen is not None:
        raise quantized.frozen(opened.frozen)
    if opened.pieces is None:
        return found_parts.parts_of(opened.model, opened.file_names)
    return found_parts.parts_of(opened.model, opened.file_names, opened.pieces)


def module(opened: Opened, path: str) -> Any:
    """One of the model's modules, by its path in the model."""
    return opened.model.get_submodule(path)


def tensors_of(opened: Opened) -> dict[str, torch.Tensor]:
    """The model's own tensors, each by its name in the model's files."""
    return own_tensors(opened.model, opened.file_names, opened.pieces)


@contextmanager
def hooked(module: Any, hook: Callable[..., Any], *, before: bool = False) -> Generator[None]:
    """Reaches into one part of the model for as long as the block lasts."""
    handle = (
        module.register_forward_pre_hook(hook) if before else module.register_forward_hook(hook)
    )
    try:
        yield
    finally:
        handle.remove()


def padded(rows: Sequence[Sequence[int]], device: torch.device | None = None) -> torch.Tensor:
    """Rows of tokens as one batch, each filled up at its end. A model that reads left to
    right never looks at what comes after a token, so the filling changes nothing before
    it, and what is read at the filling is left out by whoever asks. With a `device`, the
    batch is put where a model computes."""
    longest = max(len(row) for row in rows)
    batch = torch.zeros((len(rows), longest), dtype=torch.long)
    for index, row in enumerate(rows):
        batch[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return batch if device is None else batch.to(device)


def logits_of(
    opened: Opened, ids: torch.Tensor | None = None, *, embeds: torch.Tensor | None = None
) -> torch.Tensor:
    """What the model predicts after every token, for a batch of rows."""
    if ids is not None:
        ids = ids.to(opened.device)
    out = opened.model(input_ids=ids, inputs_embeds=embeds, use_cache=False)
    return cast(torch.Tensor, out.logits).float()
