"""The general example for diffusers pipelines that make pictures and video (Hugging Face's
Computer Vision, its side that makes them): text to image, image to image (editing a picture
by an instruction), text to video and image to video, on one path: LoRA on the denoiser's
attention, taught by denoising as diffusers' own examples train a pipeline.

Kinds, each its own part below, chosen by what the pipeline's own call takes:

- `video`: its call takes a number of frames (from words, or from a picture where it also
  takes one, each clip taught from its own first frame).
- `image_edit`: its call takes a picture to edit.
- `image`: words alone.

A model that is not a diffusers pipeline is refused in a sentence that names the example that
trains it. Copy it, keep the part of your pipeline's kind, and change what it needs.
"""

from __future__ import annotations

import inspect
import json
import types
from typing import Any

import torch
from transformers import AutoConfig
from transformers.models.auto import modeling_auto

from lobotoroboto_engine.recipe import (
    Data,
    Model,
    denoising_loss,
    denoising_measure,
    draw,
    image_targets,
    open_image_model,
    read_clips,
    read_edits,
    read_pictures,
)

# The seed of the held-back rows where a kind has no measure of its own, as the engine's.
HELD_SEED = 1_000_000
# The kind of a model handed as its part opened it, not wrapped by this example's `open`.
UNWRAPPED: str | None = None
# How many rows a step trains on, for every kind here.
BATCH = 1

# ---------------------------------------------------------------------------------------
# Which type of AI a model is, as Hugging Face groups its tasks (text, vision, audio,
# multimodal, tabular, robots), read from the library's own lists of its classes: the class a
# model's configuration names, or else its type. Nothing is read from a model's name.

_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "tabular",
        (
            "MODEL_FOR_TIME_SERIES_PREDICTION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_REGRESSION_MAPPING_NAMES",
        ),
    ),
    (
        "audio",
        (
            "MODEL_FOR_AUDIO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_CTC_MAPPING_NAMES",
            "MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_SPECTROGRAM_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_FRAME_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_XVECTOR_MAPPING_NAMES",
        ),
    ),
    (
        "vision",
        (
            "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_INSTANCE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_IMAGE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_VIDEO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_KEYPOINT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_MASK_GENERATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_OBJECT_DETECTION_MAPPING_NAMES",
        ),
    ),
    (
        "multimodal",
        (
            "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
            "MODEL_FOR_VISUAL_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES",
        ),
    ),
    (
        "text",
        (
            "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_MASKED_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_TABLE_QUESTION_ANSWERING_MAPPING_NAMES",
        ),
    ),
)
# What each group's example is said as, where a model of it is handed to another.
_SAID = {
    "text": "a model of text: the text example (text.py) trains it",
    "vision": "a model that reads pictures: the vision example (vision.py) trains it",
    "diffusion": (
        "a diffusers pipeline that makes pictures or video: the diffusion example "
        "(diffusion.py) trains it"
    ),
    "audio": "a model of sound: the audio example (audio.py) trains it",
    "multimodal": (
        "a model that reads pictures and answers in text: the multimodal example "
        "(multimodal.py) trains it"
    ),
    "tabular": "a forecaster of numbers over time: the tabular example (tabular.py) trains it",
    "robots": (
        "a network of its own, as a robot's policy is: the robots example (robots.py) trains it"
    ),
}


def _listed(name: str) -> dict[str, Any]:
    return dict(getattr(modeling_auto, name, {}) or {})


def _classes(config: Any) -> list[str]:
    return [str(each) for each in getattr(config, "architectures", None) or []]


def _in(classes: list[str], *lists: str) -> bool:
    """Whether a class the model names is in one of the library's lists."""
    named = {str(each) for name in lists for each in _listed(name).values()}
    return any(each in named for each in classes)


def _group_of(model: Model) -> tuple[str | None, Any]:
    """The type of AI a model is, and its configuration (none for a pipeline)."""
    if (model.folder / "model_index.json").is_file():
        return "diffusion", None
    try:
        config: Any = AutoConfig.from_pretrained(
            model.folder, local_files_only=True, trust_remote_code=False
        )
    except (OSError, ValueError):
        # A configuration only a model's own code reads, or none the library knows: read as
        # it is written.
        path = model.folder / "config.json"
        if not path.is_file():
            return "robots", None
        config = types.SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
    classes = _classes(config)
    for group, lists in _GROUPS:
        if _in(classes, *lists):
            return group, config
    if hasattr(config, "context_length") and (
        hasattr(config, "prediction_length") or hasattr(config, "horizon_length")
    ):
        return "tabular", config
    kind = getattr(config, "model_type", None)
    for group, lists in _GROUPS:
        if any(kind in _listed(name) for name in lists):
            return group, config
    return ("text" if classes else "robots"), config


def _not_ours(group: str | None, ours: str) -> ValueError:
    said = _SAID.get(group or "", "of no type this example knows")
    return ValueError(f"This model is {said}, not the {ours} example.")


def _opened(model: Model) -> tuple[str, Any]:
    group, _config = _group_of(model)
    if group != "diffusion":
        raise _not_ours(group, "diffusion")
    opened = open_image_model(model)
    takes = inspect.signature(opened.pipeline.__call__).parameters
    if "num_frames" in takes:
        return "video", opened
    if "image" in takes:
        return "image_edit", opened
    return "image", opened


# ---------------------------------------------------------------------------------------
# The one dispatch: the kind is read from the model as it is opened, and every hook goes to
# that kind's own part below.


def open(model: Model) -> Any:
    kind, inner = _opened(model)
    return types.SimpleNamespace(kind=kind, inner=inner)


def _split(opened: Any) -> tuple[dict[str, Any], Any]:
    """The hooks of the kind a model was opened as, and what its part opened."""
    if isinstance(opened, types.SimpleNamespace) and hasattr(opened, "inner"):
        kind = getattr(opened, "kind", None)
        if kind in KINDS:
            return KINDS[kind], opened.inner
    if UNWRAPPED is None:
        raise ValueError("This was not opened by this example's `open`.")
    # A model a kind's own part opened, handed as it is (the engine's own view of one).
    return KINDS[UNWRAPPED], opened


def trainable(opened: Any) -> Any:
    hooks, inner = _split(opened)
    return hooks["trainable"](inner)


def targets(opened: Any) -> Any:
    hooks, inner = _split(opened)
    own = hooks.get("targets")
    return own(inner) if own else "all-linear"


def describe(opened: Any, given: Data) -> dict[str, object]:
    hooks, inner = _split(opened)
    own = hooks.get("describe")
    return own(inner, given) if own else {}


def rows(opened: Any, given: Data) -> list[Any]:
    hooks, inner = _split(opened)
    own = hooks.get("rows")
    if own:
        return own(inner, given)
    return [each for each in given.column_values() if each is not None]


def loss(opened: Any, batch: Any, seed: int) -> torch.Tensor:
    hooks, inner = _split(opened)
    return hooks["loss"](inner, batch, seed)


def measure(opened: Any, held_back: list[Any]) -> float:
    hooks, inner = _split(opened)
    own = hooks.get("measure")
    if own:
        return own(inner, held_back)
    # The engine's own measure, where a kind has none: the mean loss, row by row.
    total = 0.0
    for index, row in enumerate(held_back):
        total += float(hooks["loss"](inner, [row], HELD_SEED + index))
    return total / len(held_back)


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    hooks, inner = _split(opened)
    return hooks["show"](inner, inputs)


def batch(train: list[Any], step: int) -> list[Any]:
    # The same number of rows every step, going round the rows.
    return [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]


def alpha(rank: int) -> int:
    return rank


def peft(opened: Any) -> dict[str, object]:
    return {"targets": ["to_q", "to_k", "to_v", "to_out.0"], "task": None}


# ---------------------------------------------------------------------------------------
# The kind `image`.
#
# A recipe for an image model (text to image): denoising, as diffusers' own LoRA examples
# train it, from pictures and their captions. It opens the pipeline with the engine's own
# opener for diffusers, trains the attention projections of its denoiser with alpha equal
# to the rank, one picture a step, and shows a few pictures of held-back captions before
# and after. The denoising itself (how a pipeline prepares its own words and latents, and
# the noise of its schedule) is the engine's public helpers, as diffusers' examples have
# it. Copy it and change what your model needs.


# One picture a step.
IMAGE_BATCH = 1


def image_open(model: Model) -> Any:
    return open_image_model(model)


def image_trainable(opened: Any) -> Any:
    return opened.denoiser


def image_own_targets(opened: Any) -> list[Any]:
    return image_targets(opened)


def image_describe(opened: Any, given: Data) -> dict[str, object]:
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


def image_rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    pictures = read_pictures(given)
    return [(pictures, index) for index in range(len(pictures.images))]


def image_loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    pictures = batch[0][0]
    return denoising_loss(opened, pictures, [index for _pictures, index in batch], seed)


def image_measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    pictures = held_back[0][0]
    return denoising_measure(opened, pictures, [index for _pictures, index in held_back])


def image_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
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


# ---------------------------------------------------------------------------------------
# The kind `image_edit`.
#
# A recipe for a model that edits a picture by an instruction (a picture and words in, a
# picture out): denoising, as diffusers' own LoRA examples train a pipeline, from rows of
# a picture to edit, the instruction, and the picture it should become. It opens the
# pipeline with the engine's own opener for diffusers, trains the attention projections of
# its denoiser with alpha equal to the rank, one edit a step, and shows the picture it
# makes of a row's picture and instruction. Of the data file's columns of pictures, the
# one named (`inputs`, or else the last) is the picture each should become, and the first
# other one the picture to edit. A test's input is a row: an edit needs a picture. The
# denoising itself is the engine's public helpers. Copy it and change what your model
# needs.


# One edit a step.
IMAGE_EDIT_BATCH = 1


def image_edit_open(model: Model) -> Any:
    return open_image_model(model)


def image_edit_trainable(opened: Any) -> Any:
    return opened.denoiser


def image_edit_targets(opened: Any) -> list[Any]:
    return image_targets(opened)


def image_edit_describe(opened: Any, given: Data) -> dict[str, object]:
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


def image_edit_rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    edits = read_edits(given)
    return [(edits, index) for index in range(len(edits.images))]


def image_edit_loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    edits = batch[0][0]
    return denoising_loss(opened, edits, [index for _edits, index in batch], seed)


def image_edit_measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    edits = held_back[0][0]
    return denoising_measure(opened, edits, [index for _edits, index in held_back])


def image_edit_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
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


# ---------------------------------------------------------------------------------------
# The kind `video`.
#
# A recipe for a video model (text to video): denoising, as diffusers' own LoRA examples
# train a pipeline, from clips and their captions. It opens the pipeline with the engine's
# own opener for diffusers, trains the attention projections of its denoiser with alpha
# equal to the rank, one clip a step, and shows each input as one picture: a strip of a
# few frames of the clip the model makes of it. Each clip is cut to a few frames at a
# small side, read from the pipeline and its autoencoder (how many frames it makes, how it
# shrinks time), so that a run stays cheap. The denoising itself is the engine's public
# helpers, the same as for pictures. A pipeline whose own call takes a picture (image to
# video) is handed the first frame of each clip as the picture it starts from, and its
# latents laid out as its own pipeline lays them. Copy it and change what your model
# needs.


# One clip a step.
VIDEO_BATCH = 1


def video_open(model: Model) -> Any:
    return open_image_model(model)


def video_trainable(opened: Any) -> Any:
    return opened.denoiser


def video_targets(opened: Any) -> list[Any]:
    return image_targets(opened)


def video_describe(opened: Any, given: Data) -> dict[str, object]:
    try:
        image_targets(opened)
    except Exception as refusal:
        return {"why_not": str(refusal)}
    clips = read_clips(given)
    told = (
        ["It makes a clip from a picture: each clip is taught from its own first frame."]
        if _video_from_a_picture(opened)
        else []
    )
    return {
        "column": clips.caption,
        "image": clips.clip,
        "rows": len(clips.clips),
        "sample": told + [caption[:200] for caption in clips.captions[:3]],
    }


def video_rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    clips = read_clips(given)
    return [(clips, index) for index in range(len(clips.clips))]


def video_loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    clips = batch[0][0]
    return denoising_loss(opened, clips, [index for _clips, index in batch], seed)


def video_measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    clips = held_back[0][0]
    return denoising_measure(opened, clips, [index for _clips, index in held_back])


def _video_from_a_picture(opened: Any) -> bool:
    # A pipeline whose own call takes a picture makes a clip from it (image to video).
    return "image" in inspect.signature(opened.pipeline.__call__).parameters


def video_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One picture for each input, a strip of the clip's frames: a test's text is a caption; a
    # row of the data, its own. A model that makes a clip from a picture starts from the first
    # frame of the row's own clip, so its test's input is a row.
    captions: list[str] = []
    sources: list[Any] = []
    for each in inputs:
        if isinstance(each, str):
            if _video_from_a_picture(opened):
                raise ValueError(
                    "This model makes a clip from a picture: a test's input is a row of the "
                    "data, whose clip's first frame it starts from. Name it by `row`."
                )
            captions.append(each)
        else:
            clips, index = each  # type: ignore[misc]
            captions.append(str(clips.captions[index]))
            sources.append(clips.clips[index])
    drawn = draw(opened, captions, sources if _video_from_a_picture(opened) else None)
    return [
        {"input": caption, "output": strip, "picture": True}
        for caption, strip in zip(captions, drawn, strict=True)
    ]


# Each kind's own hooks, by its name.
KINDS: dict[str, dict[str, Any]] = {
    "image": {
        "open": image_open,
        "trainable": image_trainable,
        "targets": image_own_targets,
        "describe": image_describe,
        "rows": image_rows,
        "loss": image_loss,
        "measure": image_measure,
        "show": image_show,
    },
    "image_edit": {
        "open": image_edit_open,
        "trainable": image_edit_trainable,
        "targets": image_edit_targets,
        "describe": image_edit_describe,
        "rows": image_edit_rows,
        "loss": image_edit_loss,
        "measure": image_edit_measure,
        "show": image_edit_show,
    },
    "video": {
        "open": video_open,
        "trainable": video_trainable,
        "targets": video_targets,
        "describe": video_describe,
        "rows": video_rows,
        "loss": video_loss,
        "measure": video_measure,
        "show": video_show,
    },
}
