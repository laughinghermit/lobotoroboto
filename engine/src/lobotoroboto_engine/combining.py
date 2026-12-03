"""Two changes to one tensor, added onto what the two last shared: what a merge makes of a
tensor both of its sides changed (docs/design.md, "Git for weights", 2026-12-02).

Each tensor comes in three states, each named by its sha256 or by nothing (as the model's
own files have it): `shared`, where the two sides last met; `ours`, the model merged into as
it is; `theirs`, the other side as it is. What is made is
`shared + (ours - shared) + (theirs - shared)`: each side's change added onto what they
shared, the plain sum of two changes, as adding two LoRA adapters is in PEFT. It is worked
out in 64 bits on this computer's processor, so that the same three states always give the
same bytes, and rounded to the format the model keeps the tensor in. A weight stored as fp8
is read with its scales in each state and stored back with them (`quantized.stored`), its
own scales here kept wherever its new numbers fit under them, as a training's are.

Only what differs from `ours` is answered, each kept in the store under its sha256: a
result that is one side's exactly is that side's tensor, under its own name, and nothing
new is stored for it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch

from lobotoroboto_engine.language import quantized, tensors
from lobotoroboto_engine.language.tensors import Changed
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

# The formats a combined tensor's numbers may be kept in: two changes are added only where
# numbers are numbers.
_PLAIN = (torch.bfloat16, torch.float16, torch.float32)


@dataclass(frozen=True)
class States:
    """The three states of one tensor, each a sha256, or nothing: its own file."""

    shared: str | None
    ours: str | None
    theirs: str | None


@dataclass(frozen=True)
class Combining:
    """One tensor to combine, by its name in the model and its three states; a weight stored
    as fp8 with its scales' three states, by their name (nothing: its own file's in all)."""

    name: str
    states: States
    scales: tuple[str, States] | None = None


def _unlike(name: str) -> Refused:
    return Refused(
        f"{name} has a different shape or number format on the two sides, so the two "
        "changes to it cannot be added."
    )


def _power_of_two(folder: Path) -> bool:
    """Whether the model's fp8 scales must each be a power of two (`scale_fmt` "ue8m0")."""
    path = folder / "config.json"
    if not path.is_file():
        return False
    config = cast(dict[str, Any], json.loads(path.read_text()))
    found = quantized.method_of(config)
    return found is not None and found[1].get("scale_fmt") == "ue8m0"


def combined(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    wanted: Sequence[Combining],
    telling: Telling | None = None,
) -> list[Changed]:
    """Each tensor made from its three states, as it is to be staged: only those that differ
    from `ours`, a weight stored as fp8 by its numbers and its scales where they changed."""
    power_of_two = _power_of_two(folder)
    made: list[Changed] = []
    for each in wanted:
        if telling is not None:
            telling.go_on()
        made.extend(_one(store, folder, files, each, power_of_two=power_of_two))
    return made


def _read(
    store: LocalStore, folder: Path, files: Sequence[FileRecord], name: str, state: States
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The three states of one tensor as they are stored, checked alike."""

    def one(named: str | None) -> torch.Tensor:
        return (
            tensors.original(folder, files, name) if named is None else tensors.fetch(store, named)
        )

    was, here, there = one(state.shared), one(state.ours), one(state.theirs)
    if any(t.dtype != here.dtype or t.shape != here.shape for t in (was, there)):
        raise _unlike(name)
    return was, here, there


def _kept(store: LocalStore, name: str, tensor: torch.Tensor) -> Changed:
    return Changed(
        name=name,
        after=tensors.keep(store, tensor),
        dtype=tensors.name_of_format(tensor.dtype),
        shape=tuple(int(side) for side in tensor.shape),
    )


def _one(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    each: Combining,
    *,
    power_of_two: bool,
) -> list[Changed]:
    states = each.states
    was, here, there = _read(store, folder, files, each.name, states)
    if quantized.is_numbers(here):
        return _one_fp8(store, folder, files, each, (was, here, there), power_of_two=power_of_two)
    if each.scales is not None:
        raise Refused(f"{each.name} is not stored as fp8, so it has no scales to combine.")
    if here.dtype not in _PLAIN:
        raise Refused(
            f"{each.name} is kept as {tensors.name_of_format(here.dtype)}, in which two "
            "changes cannot be added."
        )
    # Where one side did not change it, the other's is the sum, byte for byte.
    if states.theirs in (states.shared, states.ours):
        return []
    if states.ours == states.shared:
        return [_kept(store, each.name, there)]
    summed = here.double() + (there.double() - was.double())
    result = summed.to(here.dtype)
    if torch.equal(result, here):
        return []
    return [_kept(store, each.name, result)]


def _one_fp8(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    each: Combining,
    numbers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    power_of_two: bool,
) -> list[Changed]:
    """A weight stored as fp8: each state read with its scales, the sum stored back as fp8
    with this model's own scales wherever the new numbers fit under them."""
    name = each.name
    scale_name, scale_states = (
        each.scales
        if each.scales is not None
        else (quantized.scales_of(name), States(None, None, None))
    )
    if scale_name != quantized.scales_of(name):
        raise Refused(f"The scales of {name} are kept under {quantized.scales_of(name)} only.")
    scales = _read(store, folder, files, scale_name, scale_states)
    if scales[1].dtype not in _PLAIN:
        raise Refused(f"The scales of {name} are kept in a format they cannot be stored back in.")
    pair = (
        (each.states.shared, scale_states.shared),
        (each.states.ours, scale_states.ours),
        (each.states.theirs, scale_states.theirs),
    )
    was_n, here_n, there_n = numbers
    was_s, here_s, there_s = scales
    # Where one side did not change it, the other's is the sum, byte for byte.
    if pair[2] in (pair[0], pair[1]):
        return []
    if pair[1] == pair[0]:
        result_n, result_s = there_n, there_s
    else:
        was, here, there = (
            quantized.read(n, s).double()
            for n, s in ((was_n, was_s), (here_n, here_s), (there_n, there_s))
        )
        result_n, result_s = quantized.stored(
            here + (there - was), here_s, power_of_two=power_of_two
        )
    made: list[Changed] = []
    # Compared as their stored bytes: float8 numbers are compared as the bytes they are.
    if not torch.equal(result_n.view(torch.uint8), here_n.view(torch.uint8)):
        made.append(_kept(store, name, result_n))
    if not torch.equal(result_s, here_s):
        made.append(_kept(store, scale_name, result_s))
    return made
