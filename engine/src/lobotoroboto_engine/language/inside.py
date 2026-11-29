"""Looking inside an open model: what flows through it, and where to reach in.

The model's own code runs as it is. What is read or changed on the way is reached at three
places. After a layer: the stream every later layer reads from has just been written. At
the input of a layer's last MLP matrix: there lies the layer's key. At the output of that
matrix: there a value can be added. Where these are in a model is found from the model
itself (`parts.py`), and checked before anything is built on them.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any, cast

import torch

from lobotoroboto_engine.language import parts as found_parts
from lobotoroboto_engine.language import quantized
from lobotoroboto_engine.language.mixture import Mixture
from lobotoroboto_engine.language.opening import Opened, own_tensors
from lobotoroboto_engine.language.parts import Checked, Parts
from lobotoroboto_engine.refusal import Refused


def parts(opened: Opened) -> Parts:
    """Where the model's parts are, found from the model itself. Refuses a model whose
    parts cannot be told apart, and one stored in a way a change cannot be stored back
    into: what is built on its parts changes it directly."""
    if opened.frozen is not None:
        raise quantized.frozen(opened.frozen)
    if opened.pieces is None:
        return found_parts.parts_of(opened.model, opened.file_names)
    return found_parts.parts_of(opened.model, opened.file_names, opened.pieces)


def checked(opened: Opened) -> Checked:
    """What the checks of the model's parts found."""
    if opened.frozen is not None:
        raise quantized.frozen(opened.frozen)
    if opened.pieces is None:
        return found_parts.checked_of(opened.model, opened.file_names)
    return found_parts.checked_of(opened.model, opened.file_names, opened.pieces)


def module(opened: Opened, path: str) -> Any:
    """One of the model's modules, by its path in the model."""
    return opened.model.get_submodule(path)


def tensors_of(opened: Opened) -> dict[str, torch.Tensor]:
    """The model's own tensors, each by its name in the model's files."""
    return own_tensors(opened.model, opened.file_names, opened.pieces)


def layers_of(opened: Opened) -> Any:
    """The model's layers, first to last."""
    return [module(opened, layer.module) for layer in parts(opened).layers]


def needs(opened: Opened, *what: str) -> None:
    """Refuses, in a sentence, a model on which one of the checks that `what` rests on
    failed: "chained", "silences", "projects", "embeds", "reads", "apart", "routes",
    "causal"."""
    found = checked(opened)
    said = {
        "chained": "its layers do not each read what the one before handed on",
        "silences": "a layer whose two writers are silenced does not leave its stream as it was",
        "projects": "what its layers add to the stream is not what their two writers write",
        "embeds": "what its first layer reads is not what its tables of words give",
        "reads": "its answer is not read from its last stream the plain way",
        "apart": "what it found as its attention does not read other tokens, or what it found "
        "as its MLP does",
        "routes": "what it found as a layer's router and experts does not choose and write "
        "as a mixture of experts does",
        "causal": "what a later token gives changes what its layers wrote at an earlier one",
    }
    for each in what:
        if not getattr(found, each):
            raise Refused(
                f"LobotoRoboto cannot do this to this model: {said[each]}, as it checked "
                "on a few tokens. It can still be fine-tuned."
            )


def mixture_at(opened: Opened, layer: int) -> Mixture | None:
    """The mixture of experts a layer writes through, or nothing where it has one MLP."""
    if not 0 <= layer < opened.layers:
        raise Refused(f"This model has no layer {layer}: it has {opened.layers}.")
    return parts(opened).layers[layer].mixture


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


def _stream(out: Any) -> torch.Tensor:
    """What a layer hands on. Newer versions of the library hand on the stream itself, and
    older ones a tuple that starts with it."""
    return cast(torch.Tensor, out[0] if isinstance(out, tuple) else out)


def stream_of(out: Any) -> torch.Tensor:
    """The stream a layer hands on, from what its forward hook is given."""
    return _stream(out)


def _handing_on(out: Any, stream: torch.Tensor) -> Any:
    return (stream, *out[1:]) if isinstance(out, tuple) else stream


def read(opened: Opened, text: str) -> torch.Tensor:
    """A text as the model reads it: its tokens, as one row."""
    ids = cast(torch.Tensor, opened.tokenizer(text, return_tensors="pt").input_ids)
    if ids.shape[1] == 0:
        raise Refused("There is nothing to read: the text is empty.")
    if ids.shape[1] > opened.longest:
        raise Refused(f"That is too long for this model: it reads {opened.longest} tokens at once.")
    return ids.to(opened.device)


def locate(opened: Opened, text: str, subject: str) -> tuple[list[int], int, int]:
    """A text's tokens, and the first and the last token of the subject in it.

    The subject has to stand in the text exactly once: where it stands is where a fact's
    key is read.
    """
    if not subject or text.count(subject) != 1:
        raise Refused(f"The subject has to stand exactly once in: {text}")
    start = text.index(subject)
    end = start + len(subject)
    encoded = opened.tokenizer(text, return_offsets_mapping=True)
    ids = [int(token) for token in encoded.input_ids]
    if len(ids) > opened.longest:
        raise Refused(f"That is too long for this model: it reads {opened.longest} tokens at once.")
    touching = [
        index
        for index, (left, right) in enumerate(encoded.offset_mapping)
        if left < right and right > start and left < end
    ]
    if not touching:
        raise Refused("The subject could not be found among the tokens of the text.")
    return ids, touching[0], touching[-1]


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


def streams(opened: Opened, ids: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The stream after every layer, and what the model predicts."""
    kept: list[torch.Tensor] = []

    def keep(_module: Any, _inputs: Any, out: Any) -> None:
        kept.append(_stream(out).detach())

    with ExitStack() as stack, torch.no_grad():
        for layer in layers_of(opened):
            stack.enter_context(hooked(layer, keep))
        logits = logits_of(opened, ids)
    return kept, logits


@contextmanager
def restoring(
    opened: Opened, layer: int, rows: slice, position: int, state: torch.Tensor
) -> Generator[None]:
    """While the block lasts, the stream after `layer` is put back to `state` at one token,
    in some rows of the batch."""

    def put_back(_module: Any, _inputs: Any, out: Any) -> Any:
        stream = _stream(out).clone()
        stream[rows, position, :] = state
        return _handing_on(out, stream)

    with hooked(layers_of(opened)[layer], put_back):
        yield
