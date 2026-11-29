"""Weights stored quantized: read by the standard library's own rule, and a changed one
stored back the same way, so that the model leaves as it came.

One way of storing is opened: fp8, the library's `quant_method` "fp8" (FineGrainedFP8,
`transformers/integrations/finegrained_fp8.py`). Each such weight is stored as numbers in
float8 e4m3 and a scale for each block of them, `<weight>_scale_inv`, and it reads
`number * scale`, block by block (`Fp8Dequantize._dequantize_one`). The library unpacks
every weight that way as it opens the model (`FineGrainedFP8Config(dequantize=True)`), so
the engine computes on the numbers the model means.

A changed weight is stored back in the same format with its scales. A block keeps the
scale it has wherever its new numbers fit under it, so a number the change did not move
keeps its exact bytes. Only a block whose largest number no longer fits takes a new scale,
by the library's own rule: the largest number over the largest float8 (`Fp8Quantize`),
rounded up so that nothing is cut. Rounding to float8 takes away part of a small change:
what is measured is always the weight as it is stored, never as it was computed.

A tensor that is not stored quantized (a norm, the word table, a weight the model's own
configuration leaves unquantized) is stored in its own format, as in any other model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import torch

from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord

# The ways of storing quantized that are opened, by the library's own `quant_method`.
OPENED = ("fp8", "mxfp4", "compressed-tensors")
# Of those, the ways a changed weight cannot be stored back into. A model stored so is
# fine-tuned only on its weights stored plainly (gpt-oss keeps its attention, its router
# and its tables in bf16, and only its experts in mxfp4; Kimi K2.5 its attention, its
# shared experts and its dense layers in bf16, and only its experts packed in four bits),
# and every tensor stored so stays in its files byte for byte. The library unpacks it to
# plain numbers as it opens it (`Mxfp4Config(dequantize=True)`,
# `CompressedTensorsConfig(dequantize=True)`, with the `compressed-tensors` package).
NOT_STORED_BACK = ("mxfp4", "compressed-tensors")
# What a weight stored so is kept as in the files, by the way it is stored: never a plain
# weight, so that no change can be laid over it.
_PACKED = {"mxfp4": ("_blocks", "U8"), "compressed-tensors": (".weight_packed", "I32")}
# Of the ways not opened, what is said of one that no published library reads yet, by its
# `quant_method`: which library would open it. Held equal to `AWAITED` in
# apps/web/lib/server/hub-look.ts. Checked on 2026-11-29.
AWAITED = {
    "modelopt": (
        " No published library reads it yet: transformers 5.24.1, its newest release, does "
        "not know modelopt, and nvidia-modelopt 0.48.0 opens only a model it saved itself. "
        "It opens once a transformers release reads it."
    ),
}


# What the experts of a model stored as fp8 are stored as where they are packed four bits
# to a byte, as DeepSeek-V4's are (`expert_dtype`): the library unpacks them as it opens the
# model (`Fp8Dequantize`), and a change cannot be stored back into them.
FOUR_BIT_EXPERTS = "fp4"
# What such an expert's numbers are kept as in the files.
_FOUR_BIT = "I8"


def four_bit_experts(config: Mapping[str, object]) -> bool:
    """Whether a model stored as fp8 keeps its experts packed in four bits."""
    found = method_of(config)
    if found is None or found[0] != "fp8":
        return False
    return (found[1].get("expert_dtype") or config.get("expert_dtype")) == FOUR_BIT_EXPERTS


def not_stored_back(config: Mapping[str, object]) -> str | None:
    """The way a model is stored quantized that a change cannot be stored back into, or
    nothing. A model stored as fp8 with its experts in four bits is fine-tuned only, its
    experts left as they are."""
    found = method_of(config)
    if four_bit_experts(config):
        return FOUR_BIT_EXPERTS
    return found[0] if found is not None and found[0] in NOT_STORED_BACK else None


def frozen(method: str) -> Refused:
    """What is said of a direct change asked of a model stored in a way a change cannot be
    stored back into."""
    return Refused(
        f"Some of this model's weights are stored quantized ({method}), which a change cannot "
        "be stored back into. LobotoRoboto fine-tunes it with LoRA on its other weights, and "
        "changes it no other way."
    )


# Float8 e4m3, the numbers of an fp8 weight, and its largest value: 448.
_NUMBERS = torch.float8_e4m3fn
_LARGEST = float(torch.finfo(_NUMBERS).max)
# The formats an fp8 weight's scales are stored in, by safetensors' names.
_SCALES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}
_SCALE_SUFFIX = "_scale_inv"


def scales_of(name: str) -> str:
    """The name of an fp8 weight's scales in the files."""
    return name + _SCALE_SUFFIX


def weight_of_scale(name: str) -> str | None:
    """The name of the weight a tensor of the files would be the scales of, or nothing."""
    return name[: -len(_SCALE_SUFFIX)] if name.endswith(_SCALE_SUFFIX) else None


def is_numbers(tensor: torch.Tensor) -> bool:
    """Whether a tensor holds an fp8 weight's numbers, which mean nothing without scales."""
    return tensor.dtype == _NUMBERS


def method_of(config: Mapping[str, object]) -> tuple[str, Mapping[str, object]] | None:
    """How a model's configuration says its weights are stored quantized, with what it says
    of it, or nothing. A model that also reads images may say it of its language model."""
    text = config.get("text_config")
    inner: Mapping[str, object] = cast(dict[str, object], text) if isinstance(text, dict) else {}
    for said in (config, inner):
        found = said.get("quantization_config")
        if isinstance(found, dict):
            quantization = cast(dict[str, object], found)
            method = quantization.get("quant_method")
            named = method if isinstance(method, str) and method else "a quantization"
            return named, quantization
    return None


def refuse_what_is_not_opened(config: Mapping[str, object]) -> None:
    """Refuses, in a sentence, a model stored quantized in a way that is not opened, or
    stored fp8 in a way of its own that the engine cannot store back as it was."""
    found = method_of(config)
    if found is None:
        return
    method, said = found
    if method not in OPENED:
        raise Refused(
            f"This model's weights are stored quantized ({method}). LobotoRoboto changes "
            "weights stored as bf16, f16 or f32, or quantized as fp8, mxfp4 or "
            "compressed-tensors (packed): a copy of the model in one of those can be opened."
            + AWAITED.get(method, "")
        )
    if method == "compressed-tensors" and said.get("format") != "pack-quantized":
        named = said.get("format") or "none"
        raise Refused(
            f"This model's weights are stored as compressed-tensors in the format {named}. "
            "LobotoRoboto opens compressed-tensors packed in whole numbers (pack-quantized) only."
        )
    if method in NOT_STORED_BACK:
        return
    experts = said.get("expert_dtype") or config.get("expert_dtype") or "fp8"
    if experts not in ("fp8", FOUR_BIT_EXPERTS):
        raise Refused(
            f"This model's experts are stored quantized as {experts} inside fp8. "
            "LobotoRoboto opens experts stored as fp8, or packed in four bits (fp4)."
        )
    if said.get("fmt", "e4m3") != "e4m3":
        raise Refused(
            f"This model's weights are stored as fp8 of the kind {said.get('fmt')}. "
            "LobotoRoboto opens fp8 weights of the kind e4m3 only."
        )


def loading(config: Mapping[str, object]) -> Any:
    """What the library is told as it opens a model stored quantized: to unpack every
    weight into plain numbers, on any computer, keeping what the model's own configuration
    leaves unquantized. Nothing for a model that is not stored quantized."""
    found = method_of(config)
    if found is None:
        return None
    method, said = found
    from transformers import FineGrainedFP8Config  # noqa: PLC0415  (heavy: only when opening)
    from transformers.utils.quantization_config import (  # noqa: PLC0415
        CompressedTensorsConfig,
        Mxfp4Config,
    )

    if method == "compressed-tensors":
        return cast(Any, CompressedTensorsConfig).from_dict({**dict(said), "dequantize": True})
    left = said.get("modules_to_not_convert", said.get("ignored_layers"))
    if method == "mxfp4":
        return Mxfp4Config(
            dequantize=True,
            modules_to_not_convert=cast(list[str], left) if isinstance(left, list) else None,
        )
    return FineGrainedFP8Config(
        dequantize=True,
        modules_to_not_convert=cast(list[str], left) if isinstance(left, list) else None,
    )


@dataclass(frozen=True)
class Storage:
    """How a model stored quantized keeps its tensors: each one's format in its files, and
    for each weight stored as fp8, its scales as the files hold them."""

    folder: Path
    files: tuple[FileRecord, ...]
    formats: Mapping[str, str]  # each tensor of the files, by its name there
    # Each fp8 weight's scales as the model now has them, by the weight's name: its files'
    # own, or those a kept change gave it.
    scales: Mapping[str, torch.Tensor]
    power_of_two: bool  # whether a scale must be a power of two (`scale_fmt` "ue8m0")
    # The fp8 weights whose numbers a kept change gave the model, each by its sha256.
    numbers: Mapping[str, str] = field(default_factory=dict[str, str])

    def scale_of(self, name: str) -> str:
        return name + _SCALE_SUFFIX

    def is_scale(self, name: str) -> str | None:
        """The weight a tensor of the files is the scales of, or nothing."""
        if name.endswith(_SCALE_SUFFIX):
            weight = name[: -len(_SCALE_SUFFIX)]
            if weight in self.scales:
                return weight
        return None

    def plain_format(self, name: str) -> str:
        """The format a tensor that is not stored quantized is kept in."""
        found = self.formats.get(name)
        if found is None:
            raise Refused(f"The model has no tensor named {name}.")
        return found


def _left_as_it_is(stored: str, *, four_bits: bool) -> bool:
    """Whether a tensor of a model stored as fp8 is left as it is, never stored back: a
    plain one (a norm, a scale); whole numbers wider than a byte, which are not weights the
    model computes with (a table of which expert a token goes to); and an expert packed in
    four bits, where the model's configuration says its experts are."""
    if stored in _SCALES:
        return True
    if stored.startswith(("I", "U", "BOOL")) and stored != _FOUR_BIT:
        return True
    return four_bits and stored == _FOUR_BIT


def storage_of(
    folder: Path,
    files: Sequence[FileRecord],
    config: Mapping[str, object],
    headers: Mapping[str, Mapping[str, object]],
    originals: Callable[[Sequence[str]], Mapping[str, torch.Tensor]],
) -> Storage | None:
    """How a model stored quantized keeps its tensors, read from its files' headers. Every
    float8 tensor must have its scales beside it, in a format that can be stored back.
    `originals` reads some tensors as the files hold them."""
    found = method_of(config)
    if found is None:
        return None
    if found[0] in NOT_STORED_BACK:
        # Packed as bytes or whole numbers, each weight's beside its scales: nothing is
        # stored back into them, so nothing more than that they are there is read.
        ending, kind = _PACKED[found[0]]
        if not any(
            name.endswith(ending) and str(entry.get("dtype")) == kind
            for name, entry in headers.items()
        ):
            raise Refused(
                f"This model's configuration says its weights are stored as {found[0]}, and "
                "its files hold none so stored. It is not opened."
            )
        return None
    _method, said = found
    formats = {name: str(entry.get("dtype")) for name, entry in headers.items()}
    four_bits = four_bit_experts(config)
    weights: list[str] = []
    for name, stored in formats.items():
        if _left_as_it_is(stored, four_bits=four_bits):
            continue
        if stored != "F8_E4M3":
            raise Refused(
                f"This model keeps {name} as {stored} beside its fp8 weights. LobotoRoboto "
                "opens a model stored quantized only where each of its tensors is stored as "
                "fp8 of the kind e4m3, bf16, f16 or f32."
            )
        kept = formats.get(name + _SCALE_SUFFIX)
        if kept is None:
            raise Refused(
                f"This model keeps {name} in fp8 without its scales beside it under a name "
                "LobotoRoboto reads, so it is not opened."
            )
        if kept not in _SCALES:
            raise Refused(
                f"This model keeps the scales of its fp8 weights as {kept}. LobotoRoboto "
                "stores them back as bf16, f16 or f32 only, so it is not opened."
            )
        weights.append(name)
    if not weights:
        raise Refused(
            "This model's configuration says its weights are stored as fp8, and its files "
            "hold none so stored. It is not opened."
        )
    found = originals([name + _SCALE_SUFFIX for name in weights])
    scales: dict[str, torch.Tensor] = {}
    for name in weights:
        own = found[name + _SCALE_SUFFIX]
        sides = len(cast(list[int], headers[name].get("shape") or []))
        if own.dim() not in (0, sides):
            raise Refused(
                f"This model keeps the scales of {name} in a shape LobotoRoboto does not read "
                "yet, so it is not opened."
            )
        scales[name] = own
    return Storage(
        folder=folder,
        files=tuple(files),
        formats=formats,
        scales=scales,
        power_of_two=said.get("scale_fmt") == "ue8m0",
    )


def as_kept(
    storage: Storage, overlays: Mapping[str, str], fetched: Mapping[str, torch.Tensor]
) -> Storage:
    """How the model keeps its tensors once kept changes are laid over its files: the
    scales those changes gave it, and which weights' numbers they gave it. `overlays` are
    the kept tensors by name and sha256, `fetched` the same tensors themselves."""
    scales = dict(storage.scales)
    for name, tensor in fetched.items():
        weight = storage.is_scale(name)
        if weight is not None:
            scales[weight] = tensor
    numbers = {name: sha256 for name, sha256 in overlays.items() if name in storage.scales}
    return replace(storage, scales=scales, numbers=numbers)


def _grid(scale: torch.Tensor, numbers: torch.Tensor) -> tuple[int, int, int, int]:
    """The blocks of a weight: how many rows and columns of blocks, and each block's size,
    derived from the shape of its scales as the library derives them."""
    rows, columns = (int(side) for side in numbers.shape[-2:])
    scale_rows, scale_columns = (1, 1) if scale.dim() < 2 else (int(s) for s in scale.shape[-2:])
    if rows % scale_rows or columns % scale_columns:
        raise Refused("A weight's shape is not a whole number of its scales' blocks.")
    return scale_rows, scale_columns, rows // scale_rows, columns // scale_columns


def read(numbers: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An fp8 weight as the numbers it means, in float32: the library's own rule, each
    number times its block's scale (`Fp8Dequantize._dequantize_one`)."""
    from transformers.integrations.finegrained_fp8 import (  # noqa: PLC0415  (heavy)
        Fp8Dequantize,
    )

    unpack = cast(Any, Fp8Dequantize)(None)
    # On this computer's processor, as the library unpacks the weights when the engine
    # opens a model: the same numbers wherever the model then computes.
    cpu = torch.device("cpu")
    return cast(
        torch.Tensor,
        unpack._dequantize_one(numbers.to(cpu), scale.to(cpu), output_dtype=torch.float32),
    )


def _up(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Each positive value, rounded up to the nearest one a scale can hold with at most the
    precision of `dtype`'s and of bf16's, whichever is coarser, so that a number times it is
    exact in float32."""
    coarse = torch.float16 if dtype == torch.float16 else torch.bfloat16
    rounded = values.to(coarse)
    low = rounded.float() < values
    if bool(low.any()):
        step = rounded.view(torch.int16) + low.to(torch.int16)
        rounded = step.view(coarse)
    return rounded.float()


def _scales_for(blocks: torch.Tensor, own: torch.Tensor, *, power_of_two: bool) -> torch.Tensor:
    """Each block's scale for new numbers: its own where they fit under it, and otherwise
    the largest of them over the largest float8, rounded up (the library's own rule)."""
    peak = blocks.abs().amax(dim=(-3, -1))
    fits = peak <= _LARGEST * own
    wanted = peak / _LARGEST
    if power_of_two:
        new = torch.exp2(torch.ceil(torch.log2(wanted.clamp(min=torch.finfo(torch.float32).tiny))))
    else:
        new = _up(wanted, own.dtype)
    return torch.where(fits, own, new)


def stored(
    values: torch.Tensor, own_scale: torch.Tensor, *, power_of_two: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight's new numbers stored as fp8 with their scales, in the formats its files keep
    them in: each number divided by its block's scale and rounded to float8."""
    # Worked out on this computer's processor, so that storing the same numbers again
    # always gives the same bytes, wherever the model computes.
    plain = values.detach().to(device="cpu", dtype=torch.float32)
    scale_rows, scale_columns, block_rows, block_columns = _grid(own_scale, plain)
    lead = tuple(int(side) for side in plain.shape[:-2])
    blocks = plain.reshape(*lead, scale_rows, block_rows, scale_columns, block_columns)
    own = own_scale.detach().to(device=plain.device, dtype=torch.float32)
    own = own.reshape(*lead, scale_rows, scale_columns)
    scales = _scales_for(blocks, own, power_of_two=power_of_two)
    divided = blocks / scales[..., :, None, :, None]
    numbers = torch.clamp(divided, -_LARGEST, _LARGEST).to(_NUMBERS).reshape(plain.shape)
    kept_scale = scales.to(own_scale.dtype).reshape(own_scale.shape)
    return numbers, kept_scale


def rounded(storage: Storage, name: str, values: torch.Tensor) -> torch.Tensor:
    """A tensor's new numbers as the model would read them once stored: for a weight
    stored as fp8, stored that way and read back, in float32; for any other tensor, in its
    own format."""
    own_scale = storage.scales.get(name)
    if own_scale is None:
        return values.detach().to(tensors.format_named(storage.plain_format(name)))
    numbers, scale = stored(values, own_scale, power_of_two=storage.power_of_two)
    return read(numbers, scale).to(values.device)


def to_keep(storage: Storage, name: str, values: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """The tensors of the files a change to one tensor makes, as they are to be kept: for a
    weight stored as fp8, its numbers, and its scales where any of them changed. `values`
    are what `rounded` gave, and are refused unless the stored form reads back exactly as
    them: what is checked is what is kept."""
    own_scale = storage.scales.get(name)
    if own_scale is None:
        wanted = tensors.format_named(storage.plain_format(name))
        if values.dtype != wanted:
            raise Refused(f"A changed tensor is not stored in the model's own format for {name}.")
        return [(name, values)]
    numbers, scale = stored(values, own_scale, power_of_two=storage.power_of_two)
    if not torch.equal(read(numbers, scale), values.detach().to("cpu", torch.float32)):
        raise Refused(
            f"A change to {name} could not be stored as fp8 exactly as it was checked, so it "
            "is not kept."
        )
    kept = [(name, numbers.cpu())]
    if not torch.equal(scale.cpu(), own_scale):
        kept.append((storage.scale_of(name), scale.cpu()))
    return kept


def laid(
    storage: Storage,
    fetched: Mapping[str, torch.Tensor],
    original: Callable[[str], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """What a model reads, tensor by tensor, with these tensors of its files laid over its
    own: an fp8 weight is read from its numbers and its scales, either of them changed or
    its own. Each is checked against the format its files keep it in. `original` reads
    one tensor as the model's own files hold it."""
    found: dict[str, torch.Tensor] = {}
    weights: set[str] = set()
    for name, tensor in fetched.items():
        weight = storage.is_scale(name)
        if weight is not None:
            if (
                tensor.dtype != storage.scales[weight].dtype
                or tensor.shape != storage.scales[weight].shape
            ):
                raise Refused(f"A changed tensor does not have the shape and format of {name}.")
            weights.add(weight)
            continue
        if tensors.name_of_format(tensor.dtype) != storage.plain_format(name):
            raise Refused(f"A changed tensor is not stored in the model's own format for {name}.")
        if name in storage.scales:
            weights.add(name)
        else:
            found[name] = tensor
    for weight in weights:
        numbers = fetched.get(weight)
        if numbers is None:
            numbers = original(weight)
        scale = fetched.get(storage.scale_of(weight), storage.scales[weight])
        found[weight] = read(numbers, scale.to(numbers.device))
    return found
