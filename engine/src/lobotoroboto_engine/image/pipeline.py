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
    "tokenizer.model",
)
# Weights as diffusers and transformers name them, whole or in parts, never another
# variant (`.fp16`, `.non_ema`): those are other copies of the same part.
_WEIGHTS = re.compile(
    r"(diffusion_pytorch_model|model)(-\d{5}-of-\d{5})?\.safetensors"
    r"|(diffusion_pytorch_model|model)\.safetensors\.index\.json"
)
# A part's weights in another copy only, of one variant (`.fp16`, `.bf16`): fetched where the
# part has no plain copy, and opened as diffusers opens a variant.
_VARIANT = re.compile(
    r"(?:diffusion_pytorch_model|model)\.(?P<one>[a-z0-9_]+)(?:-\d{5}-of-\d{5})?\.safetensors"
    r"|(?:diffusion_pytorch_model|model)\.safetensors\.index\.(?P<index>[a-z0-9_]+)\.json"
)
# Files of weights in any other format, which are never fetched.
_OTHER_WEIGHTS = (".bin", ".ckpt", ".pt", ".pth", ".msgpack", ".h5", ".onnx", ".safetensors")

# What is said of an image model that the engine cannot work on yet.
NOT_IN_SAFETENSORS = "This image model's {part} is not in safetensors, so it is not opened."
QUANTIZED = (
    "This image model's {part} is stored quantized ({method}). LobotoRoboto changes an image "
    "model's denoiser stored as plain numbers (f32, bf16 or f16): a copy of the model stored "
    "that way can be opened."
)
TWO_VARIANTS = (
    "This image model keeps some parts' weights only in copies of different kinds ({kinds}), "
    "and diffusers opens a model from one kind of copy: it is not opened."
)
OWN_CODE = (
    "This image model names code of its own for its {part}, and its {part} folder holds no "
    "file of that code, so diffusers cannot open it from its files."
)
NOT_DIFFUSERS = (
    "This image model's pipeline ({kind}) is not one of diffusers' own, and its "
    "model_index.json names no file of its own code for it, so diffusers cannot open it from "
    "its files."
)
TRAINS_ONLY = (
    "LobotoRoboto trains image and video models that make a picture or a clip from words in "
    "an autoencoder's latents: a denoiser, an autoencoder, a text encoder and a scheduler of "
    "the noise. This one is not built that way, so it is not opened."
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
    """What `model_index.json` says: the pipeline's class and its parts, and the file of the
    model's own code its class is in, where its index names one (`[file, class]`)."""

    kind: str
    parts: tuple[Part, ...]
    code: str | None = None

    def own_code(self) -> tuple[str, ...]:
        """The files of the model's own code that open it, as diffusers reads them: the
        pipeline's own file at the top, and each part's in its folder, named by its library
        (`<part>/<library>.py`), for a part whose library is neither diffusers nor
        transformers."""
        files = [f"{self.code}.py"] if self.code is not None else []
        files += [f"{p.slot}/{p.library}.py" for p in self.parts if not own_library(p)]
        return tuple(files)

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
    code: str | None = None
    if isinstance(kind, list) and len(cast(list[object], kind)) == 2:
        # A pipeline of the model's own code: the file it is in, at the top, and its class.
        file, cls = cast(list[object], kind)
        if not (isinstance(file, str) and isinstance(cls, str) and _LIBRARY.fullmatch(file)):
            raise Refused(f"This image model's {INDEX} names no pipeline.")
        code, kind = file, cls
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
    return Pipeline(kind, tuple(parts), code)


def index_of(folder: Path) -> Pipeline:
    """The pipeline of a model in a folder."""
    path = folder / INDEX
    try:
        said: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Refused(f"This image model's {INDEX} cannot be read.") from error
    return read_index(said)


def not_trained(pipeline: Pipeline) -> str | None:
    """Why an image model is not trained, judged from its `model_index.json` alone: it has
    a denoiser, an autoencoder, a text encoder and a scheduler. Nothing
    where it has; how its pipeline prepares a step is judged once it is open
    (`training.refuse_untrainable`)."""
    slots = {part.slot for part in pipeline.parts}
    readable = any(slot in slots for slot in DENOISERS) and all(
        slot in slots for slot in ("vae", "text_encoder", "scheduler")
    )
    return None if readable else TRAINS_ONLY


# The number formats an image model's denoiser is changed in: plain numbers.
PLAIN = frozenset({"F32", "BF16", "F16"})


def refuse_quantized(folder: Path, pipeline: Pipeline, stored_as: str | None = None) -> None:
    """Refuses an image model whose denoiser is stored quantized: as its settings say
    (`quantization_config`, which diffusers reads with a quantizer's own reader), or in a
    format of numbers that is not plain (fp8, as its files hold it)."""
    part = pipeline.denoiser
    said = settings_of(folder, part).get("quantization_config")
    if isinstance(said, dict):
        method = cast(dict[str, object], said).get("quant_method")
        raise Refused(QUANTIZED.format(part=part.slot, method=method or "named in its settings"))
    if stored_as is not None and stored_as not in PLAIN:
        raise Refused(QUANTIZED.format(part=part.slot, method=stored_as.lower()))


def own_library(part: Part) -> bool:
    """Whether diffusers or transformers opens a part with a class of its own."""
    return part.library in _OWN_LIBRARIES


def wanted[T: _Named](listing: Sequence[T], pipeline: Pipeline) -> tuple[T, ...]:
    """Of everything an image model's repository holds, the files that are fetched:
    `model_index.json`, and for each part its settings and its safetensors weights. A part
    that keeps weights in another format only is refused."""
    chosen: list[T] = [file for file in listing if file.path == INDEX]
    kinds: set[str] = set()
    for part in pipeline.parts:
        inside = [file for file in listing if file.path.startswith(f"{part.slot}/")]
        names = {file.path.removeprefix(f"{part.slot}/"): file for file in inside}
        weights = [file for name, file in names.items() if _WEIGHTS.fullmatch(name)]
        settings = [file for name, file in names.items() if name in _SETTINGS]
        if not any(file.path.endswith(".safetensors") for file in weights):
            # No plain copy: the one variant it keeps in safetensors, where it keeps one.
            copies = {name: _VARIANT.fullmatch(name) for name in names}
            found = {match["one"] or match["index"] for match in copies.values() if match}
            if len(found) == 1:
                kinds |= found
                weights = [names[name] for name, match in copies.items() if match]
        other = [name for name in names if "/" not in name and name.endswith(_OTHER_WEIGHTS)]
        if other and not any(file.path.endswith(".safetensors") for file in weights):
            raise Refused(NOT_IN_SAFETENSORS.format(part=part.slot))
        # A part of the model's own code: its file, in its folder (`Pipeline.own_code`).
        code = [file for file in inside if file.path in pipeline.own_code()]
        chosen.extend(sorted(settings + weights + code, key=lambda file: file.path))
    chosen.extend(file for file in listing if file.path == f"{pipeline.code}.py")
    if len(kinds) > 1:
        raise Refused(TWO_VARIANTS.format(kinds=", ".join(sorted(kinds))))
    return tuple(chosen)


def variant_of(records: Iterable[_Named]) -> str | None:
    """The one variant of copy an image model's files open from, where a part has its
    weights in no other (`wanted`): diffusers opens each other part from its plain copy."""
    for record in records:
        name = record.path.rsplit("/", 1)[-1]
        match = _VARIANT.fullmatch(name) if "/" in record.path else None
        if match:
            return match["one"] or match["index"]
    return None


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
