"""A model's changed tensors, each kept under the sha256 of what it is.

A changed tensor is named by its number format, its shape and its bytes, never by a file
or a place. So a tensor that was put back is the tensor it was before, and what is laid
over a model when it is opened can be checked against the records, byte for byte.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import safetensors
import safetensors.torch
import torch

from lobotoroboto_engine.image.pipeline import addressed
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore

# The library says little about the types of what it reads and writes.
_open = cast(Any, safetensors.safe_open)
_load = cast(Any, safetensors.torch.load_file)
_save = cast(Any, safetensors.torch.save_file)

# The number formats a model's weights come in, by the names safetensors gives them.
_FORMATS: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}
# A weight stored quantized keeps its numbers in one of these, beside a scale for each block
# of them (`quantized.py`). Such a tensor is kept and compared as its stored bytes, and only
# read as numbers through its scales.
_QUANTIZED: dict[str, torch.dtype] = {"F8_E4M3": torch.float8_e4m3fn}
_NAMES = {dtype: name for name, dtype in (*_FORMATS.items(), *_QUANTIZED.items())}


@dataclass(frozen=True)
class Overlay:
    """One tensor that kept changes gave a model: its name in the model, and the sha256 of
    what it is now."""

    name: str
    sha256: str


@dataclass(frozen=True)
class Changed:
    """One tensor a change would make different: its name in the model, and what it would
    be. What it was before is not the engine's to say: the records know."""

    name: str
    after: str
    dtype: str
    shape: tuple[int, ...]


def format_named(name: str) -> torch.dtype:
    """The number format safetensors calls by this name."""
    found = _FORMATS.get(name)
    if found is None:
        raise Refused(f"Weights stored as {name} are not opened yet.")
    return found


def size_of(name: str) -> int:
    """How many bytes one number takes in the format safetensors calls by this name."""
    found = _FORMATS.get(name) or _QUANTIZED.get(name)
    if found is None:
        raise Refused(f"Weights stored as {name} are not opened yet.")
    return torch.empty((), dtype=found).element_size()


def name_of_format(dtype: torch.dtype) -> str:
    found = _NAMES.get(dtype)
    if found is None:
        raise Refused(f"Tensors of the format {dtype} are not kept.")
    return found


def _bytes(tensor: torch.Tensor) -> bytes:
    """A tensor's numbers as the bytes safetensors stores: row by row, low byte first."""
    if sys.byteorder != "little":
        raise Refused("This computer stores numbers high byte first. That is not supported.")
    plain = tensor.detach().cpu().contiguous()
    if plain.dtype == torch.bfloat16:
        # The same sixteen bits, read as whole numbers: numpy has no bf16 of its own.
        plain = plain.view(torch.int16)
    elif plain.dtype in _QUANTIZED.values():
        # The same eight bits, read as whole numbers: numpy has no fp8 of its own.
        plain = plain.view(torch.uint8)
    array: Any = plain.numpy()
    return cast(bytes, array.tobytes())


def sha256_of_tensor(tensor: torch.Tensor) -> str:
    """The name of a tensor: the sha256 of its number format, its shape and its bytes."""
    digest = hashlib.sha256()
    shape = "x".join(str(int(side)) for side in tensor.shape)
    digest.update(f"{name_of_format(tensor.dtype)}|{shape}|".encode())
    digest.update(_bytes(tensor))
    return digest.hexdigest()


def write(
    path: Path, named: dict[str, torch.Tensor], metadata: dict[str, str] | None = None
) -> None:
    """Writes tensors to a safetensors file, whole or not at all: the one way the engine
    writes one. A changed tensor is kept with it, and a changed model is posted with it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    plain = {name: tensor.detach().cpu().contiguous() for name, tensor in named.items()}
    _save(plain, partial, metadata=metadata)
    partial.replace(path)


def keep(store: LocalStore, tensor: torch.Tensor) -> str:
    """Puts a tensor into the store under its name, and answers with that name. A tensor
    that is there already is left as it is."""
    name = sha256_of_tensor(tensor)
    path = store.tensor(name)
    if not path.is_file():
        write(path, {"tensor": tensor})
    return name


def fetch(store: LocalStore, name: str) -> torch.Tensor:
    """A tensor from the store by its name. One whose bytes are not what the name says is
    refused: it was changed outside lobotoroboto."""
    path = store.tensor(name)
    if not path.is_file():
        raise Refused("A tensor the records name is not in the store.")
    loaded = cast(dict[str, torch.Tensor], _load(path))
    tensor = loaded.get("tensor")
    if tensor is None or len(loaded) != 1 or sha256_of_tensor(tensor) != name:
        raise Refused(
            "A stored tensor is not the one the records name: its bytes differ. "
            "It was changed outside lobotoroboto, so the model is not opened."
        )
    return tensor


@dataclass(frozen=True)
class Difference:
    """How far two states of one tensor are apart."""

    name: str
    numbers: int  # how many numbers the tensor holds
    changed: int  # how many of them differ
    relative_change: float  # the size of the difference, relative to the tensor it started as
    largest: float  # the largest difference of any one number


def difference(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    name: str,
    *,
    before: str | None,
    after: str | None,
    scales: tuple[str | None, str | None] = (None, None),
) -> Difference:
    """Compares two states of a tensor. A state is named by its sha256, or by nothing: then
    it is the tensor as the model's own files have it. A weight stored as fp8 is compared
    as the numbers it means, read with its scales in the same two states (`scales`)."""
    from lobotoroboto_engine.language import quantized  # noqa: PLC0415  (one import cycle)

    def state(named: str | None, scale: str | None) -> torch.Tensor:
        found = original(folder, files, name) if named is None else fetch(store, named)
        if quantized.is_numbers(found):
            own = quantized.scales_of(name)
            return quantized.read(
                found, original(folder, files, own) if scale is None else fetch(store, scale)
            )
        return found.to(torch.float32)

    was, now = state(before, scales[0]), state(after, scales[1])
    if was.shape != now.shape:
        raise Refused(f"The two states of {name} do not have the same shape.")
    moved = now - was
    length = float(cast(torch.Tensor, torch.norm(was)))
    return Difference(
        name=name,
        numbers=int(was.numel()),
        changed=int(torch.count_nonzero(moved)),
        relative_change=float(cast(torch.Tensor, torch.norm(moved))) / length if length else 0.0,
        largest=float(moved.abs().max()) if moved.numel() else 0.0,
    )


def original(folder: Path, files: Sequence[FileRecord], name: str) -> torch.Tensor:
    """A tensor as the model's own files have it, in the format it is stored in: of an
    image model, as its denoiser's files have it (`pipeline.addressed`)."""
    for record in addressed(folder, files):
        with _open(folder / record.path, framework="pt") as reader:
            if name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
                return cast(torch.Tensor, reader.get_tensor(name))
    raise Refused(f"The model has no tensor named {name}.")


def originals(
    folder: Path, files: Sequence[FileRecord], names: Sequence[str]
) -> dict[str, torch.Tensor]:
    """Some tensors as the model's own files have them, each file opened once."""
    wanted = set(names)
    found: dict[str, torch.Tensor] = {}
    for record in addressed(folder, files):
        if len(found) == len(wanted):
            continue
        with _open(folder / record.path, framework="pt") as reader:
            for name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
                if name in wanted:
                    found[name] = cast(torch.Tensor, reader.get_tensor(name))
    missing = wanted - set(found)
    if missing:
        raise Refused(f"The model has no tensor named {min(missing)}.")
    return found
