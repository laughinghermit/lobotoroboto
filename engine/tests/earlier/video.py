"""A recipe for a video model (text to video): denoising, as diffusers' own LoRA examples
train a pipeline, from clips and their captions.

It opens the pipeline with the engine's own opener for diffusers, trains the attention
projections of its denoiser with alpha equal to the rank, one clip a step, and shows each
input as one picture: a strip of a few frames of the clip the model makes of it. Each clip is
cut to a few frames at a small side, read from the pipeline and its autoencoder (how many
frames it makes, how it shrinks time), so that a run stays cheap. The denoising itself is the
engine's public helpers, the same as for pictures. A pipeline whose own call takes a picture
(image to video) is handed the first frame of each clip as the picture it starts from, and
its latents laid out as its own pipeline lays them. Copy it and change what your model needs.
"""

from __future__ import annotations

import inspect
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
    read_clips,
)

# One clip a step.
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
    clips = read_clips(given)
    told = (
        ["It makes a clip from a picture: each clip is taught from its own first frame."]
        if _from_a_picture(opened)
        else []
    )
    return {
        "column": clips.caption,
        "image": clips.clip,
        "rows": len(clips.clips),
        "sample": told + [caption[:200] for caption in clips.captions[:3]],
    }


def rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    clips = read_clips(given)
    return [(clips, index) for index in range(len(clips.clips))]


def batch(train: list[tuple[Any, int]], step: int) -> list[tuple[Any, int]]:
    return [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]


def loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    clips = batch[0][0]
    return denoising_loss(opened, clips, [index for _clips, index in batch], seed)


def measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    clips = held_back[0][0]
    return denoising_measure(opened, clips, [index for _clips, index in held_back])


def _from_a_picture(opened: Any) -> bool:
    # A pipeline whose own call takes a picture makes a clip from it (image to video).
    return "image" in inspect.signature(opened.pipeline.__call__).parameters


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One picture for each input, a strip of the clip's frames: a test's text is a caption; a
    # row of the data, its own. A model that makes a clip from a picture starts from the first
    # frame of the row's own clip, so its test's input is a row.
    captions: list[str] = []
    sources: list[Any] = []
    for each in inputs:
        if isinstance(each, str):
            if _from_a_picture(opened):
                raise ValueError(
                    "This model makes a clip from a picture: a test's input is a row of the "
                    "data, whose clip's first frame it starts from. Name it by `row`."
                )
            captions.append(each)
        else:
            clips, index = each  # type: ignore[misc]
            captions.append(str(clips.captions[index]))
            sources.append(clips.clips[index])
    drawn = draw(opened, captions, sources if _from_a_picture(opened) else None)
    return [
        {"input": caption, "output": strip, "picture": True}
        for caption, strip in zip(captions, drawn, strict=True)
    ]


def peft(opened: Any) -> dict[str, object]:
    return {"targets": ["to_q", "to_k", "to_v", "to_out.0"], "task": None}
