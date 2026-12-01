"""Opening an image model from the store, as diffusers opens it.

Every file is first checked, byte for byte, against the records, as a language model's
are, and only the files the records name are shown to the library. The pipeline is opened
by diffusers' own classes, from safetensors only: on a processor in f32, and on a GPU its
denoiser in the half precision it is stored in and its other parts in bfloat16
(`number_formats`). Its denoiser is
handed on as an open model of its own (`Opened`), so that an adapter is trained, merged,
staged and measured on it exactly as on a language model: its tensors are the only ones a
change names, each by its name in the denoiser's own files.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import diffusers
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import logging as diffusers_logging

from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image.pipeline import Pipeline
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.opening import (
    Opened,
    Ran,
    computes_in,
    device_to_use,
    read_header,
    read_over,
    refuse_code,
    refuse_strangers,
    stored_format,
)
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files

# The engine reports its own progress, as lines. The library's bars stay off.
diffusers_logging.disable_progress_bar()
_PIPELINES: Any = DiffusionPipeline

# What is said where the library fails to open an image model.
NOT_OPENED = "diffusers could not open this image model from its files, so it is not opened."


@dataclass(frozen=True)
class ImageOpened:
    """An image model that is open: its whole pipeline, and its denoiser as an open model
    of its own, which is what a change is trained and measured on."""

    pipeline: Any
    index: Pipeline
    denoiser: Opened
    # The pictures' side, in pixels, that the denoiser was made for.
    resolution: int


def open_image_model(
    store: LocalStore,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    *,
    overlays: Sequence[Overlay] = (),
    device: torch.device | None = None,
) -> ImageOpened:
    """Opens one revision of an image model from the store, as its history has it: its own
    files, with the kept tensors of its denoiser laid over."""
    refuse_code(files)
    where = device if device is not None else device_to_use()
    folder = store.originals(repo, revision)
    if not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    if store.is_mounted(repo, revision):
        folder = store.view(repo, revision, files)
    else:
        refuse_strangers(folder, files)
    check_files(folder, files)
    index = pipelines.index_of(folder)
    own = _own_code(index, files)
    slot = index.denoiser.slot
    weights = pipelines.weight_files(files, index)
    if not weights:
        raise Refused(pipelines.NOT_IN_SAFETENSORS.format(part=slot))
    stored_as = stored_format(folder, weights)
    pipelines.refuse_quantized(folder, index, stored_as)
    trained, held_frozen = number_formats(stored_as, where)
    try:
        # A part kept only in one variant of copy (`.fp16`) is opened from it; every other
        # part from its plain copy, as diffusers does where a variant is missing.
        variant = pipelines.variant_of(files)
        opened: Any = _PIPELINES.from_pretrained(
            folder,
            use_safetensors=True,
            local_files_only=True,
            # The denoiser in the format it is stored in, every other part as `frozen` says.
            dtype={"default": held_frozen, slot: trained},
            # The model's own code, where only it opens the model, run as published.
            trust_remote_code=own,
            **({} if variant is None else {"variant": variant}),
        )
    except (Refused, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise Refused(NOT_OPENED) from error
    opened.set_progress_bar_config(disable=True)
    denoiser: Any = getattr(opened, slot, None)
    if not isinstance(denoiser, torch.nn.Module):
        raise Refused(pipelines.NO_DENOISER)
    held = {name for record in weights for name in read_header(folder / record.path)}
    own = cast(dict[str, torch.Tensor], dict(denoiser.named_parameters()))
    # Its files hold every tensor it learns, and may hold fixed ones beside them (SD3's
    # table of positions), each one the library keeps.
    if not set(own) <= held <= set(denoiser.state_dict()):
        raise Refused(
            f"The library names this image model's {slot} tensors otherwise than its files "
            "do, so a change to it could not be kept."
        )
    _lay_over(store, own, overlays, stored_as)
    try:
        opened.to(where)
    except torch.OutOfMemoryError as error:
        raise Refused(
            f"{repo} needs more memory than this GPU has. A larger GPU can open it."
        ) from error
    _held_still(opened, denoiser)
    if trained != held_frozen:
        _each_in_its_own_format(opened, slot)
    tokenizer: Any = getattr(opened, "tokenizer", None)
    longest = getattr(tokenizer, "model_max_length", 77)
    return ImageOpened(
        pipeline=opened,
        index=index,
        denoiser=Opened(
            repo=repo,
            revision=revision,
            family=index.kind,
            stored_as=stored_as,
            layers=_blocks(denoiser),
            parameters=sum(int(tensor.numel()) for tensor in own.values()),
            longest=longest if isinstance(longest, int) else 77,
            model=denoiser,
            tokenizer=tokenizer,
            overlays=tuple(overlays),
            device=where,
            held=frozenset(held),
            ran=Ran(
                library=f"diffusers {diffusers.__version__}",
                precision=str(trained).removeprefix("torch."),
                attention="the library's own",
            ),
        ),
        resolution=_resolution(opened, denoiser),
    )


def number_formats(stored_as: str, where: torch.device) -> tuple[torch.dtype, torch.dtype]:
    """The number formats a pipeline computes in: its denoiser, the part a change trains, as
    a language model computes (`computes_in`: exactly the half precision it is stored in, on a
    GPU); every other part, which nothing trains, in bfloat16 where the GPU computes in it
    itself, as diffusers' own training examples hold the parts they do not train (their
    `weight_dtype`), and in 32 bits everywhere else (a processor, a T4). Latents, noise and the
    loss are 32 bits whatever the parts compute in (`training`)."""
    trained = computes_in(stored_as, where)
    if where.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return trained, torch.bfloat16
    return trained, torch.float32


def _held_still(opened: Any, denoiser: Any) -> None:
    """Every part of an open pipeline as it runs, learning nothing by itself; and room on the
    GPU: a training's denoiser computes its blocks again for the gradient, where diffusers
    offers it, as its training examples do. The numbers are the same."""
    for part in opened.components.values():
        if isinstance(part, torch.nn.Module):
            part.eval()
            part.requires_grad_(False)
    if getattr(denoiser, "_supports_gradient_checkpointing", False):
        checkpointing: Any = getattr(denoiser, "enable_gradient_checkpointing")  # noqa: B009
        checkpointing()


def _each_in_its_own_format(opened: Any, slot: str) -> None:
    """Each part of a pipeline reads what the one beside it made in its own number format:
    the denoiser the words' embeddings, the halves of the autoencoder the latents."""
    for name, part in opened.components.items():
        if not isinstance(part, torch.nn.Module):
            continue
        for each in [part] if name == slot else list(part.children()):
            each.register_forward_pre_hook(_in_its_own_format, with_kwargs=True)


def _in_its_own_format(
    module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """What a denoiser is handed, in its own number format: where the parts beside it compute
    in another, what they made (the words' embeddings) is read in its own."""
    found = next(module.parameters(), None)
    if found is None:
        return args, kwargs
    own = found.dtype

    def cast(value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.to(own)
        return value

    return tuple(cast(each) for each in args), {name: cast(each) for name, each in kwargs.items()}


def _own_code(index: Pipeline, files: Sequence[FileRecord]) -> bool:
    """Whether the model is opened with code of its own, as diffusers opens it: each part
    whose library is not diffusers' or transformers' from the file of that name in its
    folder, and a pipeline that is not one of diffusers' from the file its index names.
    That code is run as it was published (`docs/design.md`, "Models and data"). A part or a
    pipeline whose code is not among the records is refused."""
    named = {record.path for record in files}
    own = False
    for part in index.parts:
        if pipelines.own_library(part) or _diffusers_has(part.library):
            continue
        if f"{part.slot}/{part.library}.py" not in named:
            raise Refused(pipelines.OWN_CODE.format(part=part.slot))
        own = True
    if index.code is not None:
        if f"{index.code}.py" not in named:
            raise Refused(pipelines.NOT_DIFFUSERS.format(kind=index.kind))
        own = True
    elif not hasattr(diffusers, index.kind):
        raise Refused(pipelines.NOT_DIFFUSERS.format(kind=index.kind))
    return own


def _diffusers_has(library: str) -> bool:
    """Whether a part's library is one of diffusers' own pipelines (as Stable Diffusion's
    safety checker is): its class is diffusers' own code, not the model's."""
    import importlib.util  # noqa: PLC0415

    try:
        return importlib.util.find_spec(f"diffusers.pipelines.{library}") is not None
    except (ImportError, ValueError):
        return False


def _lay_over(
    store: LocalStore,
    own: Mapping[str, torch.Tensor],
    overlays: Sequence[Overlay],
    stored_as: str,
) -> None:
    """Puts each changed tensor of the denoiser in the place of its own."""
    seen: set[str] = set()
    for overlay in overlays:
        if overlay.name in seen or overlay.name not in own:
            raise Refused(
                f"The records name a changed tensor the model does not have: {overlay.name}."
            )
        seen.add(overlay.name)
    fetched = {overlay.name: tensors.fetch(store, overlay.sha256) for overlay in overlays}
    for name, changed in read_over(store, fetched, stored_as, None).items():
        target = own[name]
        if tuple(changed.shape) != tuple(target.shape):
            raise Refused(f"A changed tensor does not have the shape of {name}.")
        with torch.no_grad():
            target.copy_(changed.to(target.dtype))


def _blocks(denoiser: Any) -> int:
    """How many blocks the denoiser has, as its settings say: a UNet's blocks down, in the
    middle and up, or a transformer's layers."""
    config = cast(Mapping[str, object], getattr(denoiser, "config", {}))
    down = config.get("down_block_types")
    up = config.get("up_block_types")
    if isinstance(down, list | tuple) and isinstance(up, list | tuple):
        return len(cast(Sequence[object], down)) + len(cast(Sequence[object], up)) + 1
    layers = config.get("num_layers")
    return layers if isinstance(layers, int) else 0


def _resolution(opened: Any, denoiser: Any) -> int:
    """The pictures' side, in pixels, the denoiser was made for: its latents' side times
    how much the autoencoder shrinks a picture. A pipeline of clips that says no such size
    is read for the height its own call makes by default, in pixels, or where that is not a
    number, its denoiser's own height of latents (`sample_height`)."""
    config = cast(Mapping[str, object], getattr(denoiser, "config", {}))
    # Its denoiser's own size, or where it says none, its pipeline's (as FLUX's says it).
    side = config.get("sample_size") or getattr(opened, "default_sample_size", None)
    takes = inspect.signature(opened.__call__).parameters
    if side is None and "num_frames" in takes:
        height = takes["height"].default if "height" in takes else None
        if isinstance(height, int) and not isinstance(height, bool) and height > 0:
            return height
        own = getattr(opened, "default_height", None)
        if isinstance(own, int) and own > 0:
            return own
        side = config.get("sample_height")
    scale = getattr(opened, "vae_scale_factor", None)
    if scale is None:
        # As a pipeline of clips names how its autoencoder shrinks a frame's side.
        scale = getattr(opened, "vae_scale_factor_spatial", 8)
    if isinstance(side, list | tuple):
        side = cast(Sequence[object], side)[0]
    if not isinstance(side, int) or not isinstance(scale, int):
        raise Refused("This image model does not say the size of the pictures it makes.")
    return side * scale
