"""A recipe for an image model (text to image): denoising, as diffusers' own LoRA examples
train it, from pictures and their captions.

It opens the pipeline with the engine's own opener for diffusers, trains the attention
projections of its denoiser with alpha equal to the rank, one picture a step, and shows a
few pictures of held-back captions before and after. The denoising itself (how a pipeline
prepares its own words and latents, and the noise of its schedule) is the engine's public
helpers, as diffusers' examples have it. Copy it and change what your model needs.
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
    read_pictures,
)

# One picture a step.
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
    pictures = read_pictures(given)
    return {
        "column": pictures.caption,
        "image": pictures.image,
        "rows": len(pictures.images),
        "sample": [caption[:200] for caption in pictures.captions[:3]],
    }


def rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    pictures = read_pictures(given)
    return [(pictures, index) for index in range(len(pictures.images))]


def batch(train: list[tuple[Any, int]], step: int) -> list[tuple[Any, int]]:
    return [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]


def loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    pictures = batch[0][0]
    return denoising_loss(opened, pictures, [index for _pictures, index in batch], seed)


def measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    pictures = held_back[0][0]
    return denoising_measure(opened, pictures, [index for _pictures, index in held_back])


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One picture for each input: a test's text is a caption; a row of the data, its own.
    captions: list[str] = []
    for each in inputs:
        if isinstance(each, str):
            captions.append(each)
        else:
            pictures, index = each  # type: ignore[misc]
            captions.append(str(pictures.captions[index]))
    return [
        {"input": caption, "output": picture, "picture": True}
        for caption, picture in zip(captions, draw(opened, captions), strict=True)
    ]


def peft(opened: Any) -> dict[str, object]:
    return {"targets": ["to_q", "to_k", "to_v", "to_out.0"], "task": None}
