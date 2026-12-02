"""A recipe for a model that edits a picture by an instruction (a picture and words in, a
picture out): denoising, as diffusers' own LoRA examples train a pipeline, from rows of a
picture to edit, the instruction, and the picture it should become.

It opens the pipeline with the engine's own opener for diffusers, trains the attention
projections of its denoiser with alpha equal to the rank, one edit a step, and shows the
picture it makes of a row's picture and instruction. Of the data file's columns of pictures,
the one named (`inputs`, or else the last) is the picture each should become, and the first
other one the picture to edit. A test's input is a row: an edit needs a picture. The
denoising itself is the engine's public helpers. Copy it and change what your model needs.
"""

from __future__ import annotations

from typing import Any

import torch

from lobotoroboto_engine.recipe import (
    Data,
    Model,
    denoising_loss,
    denoising_measure,
    draw,
    image_targets,
    open_image_model,
    read_edits,
)

# One edit a step.
BATCH = 1


def open(model: Model) -> Any:
    return open_image_model(model)


def trainable(opened: Any) -> Any:
    return opened.denoiser


def targets(opened: Any) -> list[Any]:
    return image_targets(opened)


def alpha(rank: int) -> int:
    return rank


def describe(opened: Any, given: Data) -> dict[str, object]:
    try:
        image_targets(opened)
    except Exception as refusal:
        return {"why_not": str(refusal)}
    edits = read_edits(given)
    return {
        "column": edits.caption,
        "image": edits.image,
        "rows": len(edits.images),
        "sample": [caption[:200] for caption in edits.captions[:3]],
    }


def rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    edits = read_edits(given)
    return [(edits, index) for index in range(len(edits.images))]


def batch(train: list[tuple[Any, int]], step: int) -> list[tuple[Any, int]]:
    return [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]


def loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    edits = batch[0][0]
    return denoising_loss(opened, edits, [index for _edits, index in batch], seed)


def measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    edits = held_back[0][0]
    return denoising_measure(opened, edits, [index for _edits, index in held_back])


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One picture for each row: its picture to edit, edited by its instruction.
    instructions: list[str] = []
    sources: list[bytes] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError("An edit needs a picture to edit: give a row of the data as input.")
        edits, index = each  # type: ignore[misc]
        instructions.append(str(edits.captions[index]))
        sources.append(edits.sources[index])
    return [
        {"input": instruction, "output": picture, "picture": True}
        for instruction, picture in zip(
            instructions, draw(opened, instructions, sources), strict=True
        )
    ]


def peft(opened: Any) -> dict[str, object]:
    return {"targets": ["to_q", "to_k", "to_v", "to_out.0"], "task": None}
