"""What an image model is made of, read from its `model_index.json` alone.

An image model on the Hub (text to image) is a pipeline: a folder for each of its parts (a
denoiser, an autoencoder that turns pictures into the denoiser's latents and back, a text
encoder and its tokenizer, a scheduler of the noise), and `model_index.json` at the top,
which names each part's library and class. Hugging Face's library for them, diffusers,
reads that file to open it. So does this module, as plain data: it imports nothing heavy.

The denoiser is the part LoRA sits on. diffusers calls it `unet` or `transformer` in every
pipeline it publishes, and it is found under that name. The tensors a change of an image
model touches are the denoiser's alone, each named as it is in the denoiser's own files.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from lobotoroboto_engine.refusal import Refused

INDEX = "model_index.json"
# The slots diffusers gives the part that removes noise.
DENOISERS = ("unet", "transformer")
# A part's library: diffusers, transformers, or one of diffusers' own pipelines (Stable
# Diffusion's safety checker is `stable_diffusion`). Anything else is code of the model's own.
_LIBRARY = re.compile(r"[a-z][a-z0-9_]*")
_OWN_LIBRARIES = ("diffusers", "transformers")
# A part's files that are fetched: its settings, its tokenizer's files, and its weights.
_SETTINGS = (
    "config.json",
    "scheduler_config.json",
    "preprocessor_config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
)
# Weights as diffusers and transformers name them, whole or in parts, never another
# variant (`.fp16`, `.non_ema`): those are other copies of the same part.
_WEIGHTS = re.compile(
    r"(diffusion_pytorch_model|model)(-\d{5}-of-\d{5})?\.safetensors"
    r"|(diffusion_pytorch_model|model)\.safetensors\.index\.json"
)
# Files of weights in any other format, which are never fetched.
_OTHER_WEIGHTS = (".bin", ".ckpt", ".pt", ".pth", ".msgpack", ".h5", ".onnx", ".safetensors")

# What is said of an image model that the engine cannot work on yet.
NOT_IN_SAFETENSORS = "This image model's {part} is not in safetensors, so it is not opened."
OWN_CODE = (
    "This image model names code of its own for its {part}. LobotoRoboto opens an image "
    "model only with diffusers' and transformers' own classes for now."
)
TRAINS_ONLY = (
    "LobotoRoboto trains, for now, image models whose denoiser is a UNet that reads one text "
    "encoder's words and is taught to predict the noise (as Stable Diffusion 1 and 2 are). "
    "This one is not of that kind, so it is not opened."
)
NO_DENOISER = (
    "This image model has no denoiser where diffusers keeps one (unet or transformer), so "
    "LoRA has nowhere to sit."
)


class _Named(Protocol):
    @property
    def path(self) -> str: ...


@dataclass(frozen=True)
class Part:
    """One part of a pipeline: its slot (its folder), its library and its class."""

    slot: str
    library: str
    kind: str


@dataclass(frozen=True)
class Pipeline:
    """What `model_index.json` says: the pipeline's class and its parts."""

    kind: str
    parts: tuple[Part, ...]

    @property
    def denoiser(self) -> Part:
        for part in self.parts:
            if part.slot in DENOISERS:
                return part
        raise Refused(NO_DENOISER)

    def part(self, slot: str) -> Part | None:
        return next((part for part in self.parts if part.slot == slot), None)


def is_image_model(paths: Iterable[str]) -> bool:
    """Whether a model's files make an image model: it has `model_index.json` at its top."""
    return INDEX in set(paths)


def read_index(said: object) -> Pipeline:
    """The pipeline `model_index.json` describes, read as plain data."""
    if not isinstance(said, dict):
        raise Refused(f"This image model's {INDEX} cannot be read.")
    named = cast(dict[str, object], said)
    kind = named.get("_class_name")
    parts: list[Part] = []
    for slot, value in named.items():
        if slot.startswith("_") or not isinstance(value, list):
            continue
        pair = cast(list[object], value)
        if len(pair) != 2 or pair[0] is None or pair[1] is None:
            # A slot left empty (`[null, null]`): the pipeline runs without that part.
            continue
        library, cls = pair
        if not (isinstance(library, str) and isinstance(cls, str)) or not _LIBRARY.fullmatch(
            library
        ):
            raise Refused(OWN_CODE.format(part=slot))
        if "/" in slot or slot.startswith("."):
            raise Refused(f"This image model's {INDEX} names a part that is not a plain folder.")
        parts.append(Part(slot, library, cls))
    if not isinstance(kind, str) or not parts:
        raise Refused(f"This image model's {INDEX} names no pipeline.")
    return Pipeline(kind, tuple(parts))


def index_of(folder: Path) -> Pipeline:
    """The pipeline of a model in a folder."""
    path = folder / INDEX
    try:
        said: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Refused(f"This image model's {INDEX} cannot be read.") from error
    return read_index(said)


def not_trained(pipeline: Pipeline) -> str | None:
    """Why an image model's kind is not trained yet, judged from its `model_index.json`
    alone: a UNet denoiser that reads one text encoder, with an autoencoder and a tokenizer.
    Nothing where it is of that kind; its settings are judged once it is open."""
    slots = {part.slot: part for part in pipeline.parts}
    unet = slots.get("unet")
    readable = (
        unet is not None
        and unet.kind == "UNet2DConditionModel"
        and all(slot in slots for slot in ("vae", "text_encoder", "tokenizer", "scheduler"))
        and "text_encoder_2" not in slots
        and "transformer" not in slots
    )
    return None if readable else TRAINS_ONLY


def own_library(part: Part) -> bool:
    """Whether diffusers or transformers opens a part with a class of its own."""
    return part.library in _OWN_LIBRARIES


def wanted[T: _Named](listing: Sequence[T], pipeline: Pipeline) -> tuple[T, ...]:
    """Of everything an image model's repository holds, the files that are fetched:
    `model_index.json`, and for each part its settings and its safetensors weights. A part
    that keeps weights in another format only is refused."""
    chosen: list[T] = [file for file in listing if file.path == INDEX]
    for part in pipeline.parts:
        inside = [file for file in listing if file.path.startswith(f"{part.slot}/")]
        names = {file.path.removeprefix(f"{part.slot}/"): file for file in inside}
        weights = [file for name, file in names.items() if _WEIGHTS.fullmatch(name)]
        settings = [file for name, file in names.items() if name in _SETTINGS]
        other = [name for name in names if "/" not in name and name.endswith(_OTHER_WEIGHTS)]
        if other and not any(file.path.endswith(".safetensors") for file in weights):
            raise Refused(NOT_IN_SAFETENSORS.format(part=part.slot))
        chosen.extend(sorted(settings + weights, key=lambda file: file.path))
    return tuple(chosen)


def weight_files[T: _Named](records: Sequence[T], pipeline: Pipeline | None) -> list[T]:
    """The files of weights whose tensors a change names: every safetensors file of a
    language model, and of an image model its denoiser's alone."""
    if pipeline is None:
        return [record for record in records if record.path.endswith(".safetensors")]
    slot = pipeline.denoiser.slot
    return [
        record
        for record in records
        if record.path.startswith(f"{slot}/") and record.path.endswith(".safetensors")
    ]


def pipeline_in(folder: Path, records: Sequence[_Named]) -> Pipeline | None:
    """The pipeline of a model whose records name `model_index.json`, or nothing for a
    language model."""
    if not is_image_model(record.path for record in records):
        return None
    return index_of(folder)


def addressed[T: _Named](folder: Path, records: Sequence[T]) -> list[T]:
    """The files of weights whose tensors a change of this model names."""
    return weight_files(records, pipeline_in(folder, records))


def settings_of(folder: Path, part: Part) -> Mapping[str, object]:
    """A part's own settings, as plain data: its `config.json`, or a scheduler's file."""
    for name in ("config.json", "scheduler_config.json"):
        path = folder / part.slot / name
        if path.is_file():
            try:
                said: object = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise Refused(f"This image model's {part.slot} settings cannot be read.") from error
            if isinstance(said, dict):
                return cast(dict[str, object], said)
    raise Refused(f"This image model's {part.slot} has no settings.")
