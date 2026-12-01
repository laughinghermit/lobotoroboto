"""A staged change laid over an open model, and how far each staged tensor moved.

"Before" is the model as its history has it. "After" is the same model with the staged
tensors laid over it, each in the place of the tensor of the same name. Both are read on one
open model: the staged tensors are laid over it for the "after", and the model's own are put
back when that is done. The same for every kind of model: a recipe's `show` runs on both
sides (recipe.py), and how far each tensor moved is told beside what it gave.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import torch

from lobotoroboto_engine.language import quantized, tensors
from lobotoroboto_engine.language.opening import Opened, own_tensors, read_over
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore


@dataclass(frozen=True)
class State:
    """The state of one side: a model's files with some changed tensors laid over them."""

    repo: str
    revision: str
    files: tuple[FileRecord, ...]
    overlays: tuple[Overlay, ...]

    def with_staged(self, staged: Sequence[Overlay]) -> State:
        """This state with the staged tensors laid over on top."""
        replaced = {each.name for each in staged}
        kept = tuple(each for each in self.overlays if each.name not in replaced)
        return State(self.repo, self.revision, self.files, kept + tuple(staged))

    def name(self) -> dict[str, object]:
        """What tells this state from any other, as plain data."""
        return {
            "repo": self.repo,
            "revision": self.revision,
            "files": sorted([file.path, file.sha256] for file in self.files),
            "overlays": sorted([each.name, each.sha256] for each in self.overlays),
        }


def _refuse_twice_staged(staged: Sequence[Overlay]) -> None:
    names = [each.name for each in staged]
    if len(set(names)) != len(names):
        raise Refused("A tensor is staged twice. Each tensor is staged once.")


@contextmanager
def staged_over(opened: Opened, store: LocalStore, staged: Sequence[Overlay]) -> Generator[None]:
    """While the block lasts, the open model has the staged tensors in place of its own.
    Afterwards it is exactly what it was."""
    _refuse_twice_staged(staged)
    own = own_tensors(opened.model, opened.file_names, opened.pieces)
    fetched = {each.name: tensors.fetch(store, each.sha256) for each in staged}
    laid: list[tuple[torch.Tensor, torch.Tensor]] = []
    for name, changed in read_over(store, fetched, opened.stored_as, opened.storage).items():
        target = own.get(name)
        if target is None:
            raise Refused(f"A staged tensor is not one the model has: {name}.")
        if tuple(changed.shape) != tuple(target.shape):
            raise Refused(f"A staged tensor does not have the shape of {name}.")
        laid.append((target, changed))
    put_back = [(target, target.detach().clone()) for target, _changed in laid]
    try:
        with torch.no_grad():
            for target, changed in laid:
                target.copy_(changed.to(target.dtype))
        yield
    finally:
        with torch.no_grad():
            for target, was in put_back:
                target.copy_(was)


# ---------------------------------------------------------------------------------------
# What changed in the tensors


@dataclass(frozen=True)
class Changed:
    """How much one staged tensor differs from the tensor it would replace."""

    tensor: str
    relative_change: float  # the size of the difference, relative to the tensor before
    stable_rank: float  # in how many directions it changed: 1 for a single edit


def relative_change(before: torch.Tensor, after: torch.Tensor) -> float:
    """The size of the change, relative to the tensor it started as. When that is all
    zeros there is nothing to be relative to, and the change's own size is given."""
    was, moved = before.to(torch.float64), after.to(torch.float64) - before.to(torch.float64)
    change, base = float((moved * moved).sum()), float((was * was).sum())
    return math.sqrt(change / base) if base else math.sqrt(change)


def stable_rank(before: torch.Tensor, after: torch.Tensor) -> float:
    """The stable rank of the change: the sum of its squared singular values over the
    largest of them squared. Between 1, for a change in one direction,
    and the change's rank. A tensor of more than two dimensions is read as its first
    dimension by the rest; one of fewer has 1. A change of nothing has 0."""
    if before.dim() < 2:
        return 1.0
    moved = (after.to(torch.float64) - before.to(torch.float64)).reshape(before.shape[0], -1)
    if moved.numel() == 0:
        return 0.0
    squared = float((moved * moved).sum())
    if squared == 0.0:
        return 0.0
    largest = float(cast(torch.Tensor, torch.linalg.matrix_norm(moved, ord=2)))
    return squared / (largest * largest)


def changed_of(store: LocalStore, state: State, staged: Sequence[Overlay]) -> list[Changed]:
    """How much each staged tensor differs from what it would replace: the tensor a kept
    change gave the model, or else the model's own."""
    folder = store.originals(state.repo, state.revision)
    kept = {each.name: each.sha256 for each in state.overlays}
    coming = {each.name: each.sha256 for each in staged}

    def before(name: str) -> torch.Tensor:
        was_named = kept.get(name)
        if was_named is None:
            return tensors.original(folder, state.files, name)
        return tensors.fetch(store, was_named)

    def after(name: str) -> torch.Tensor:
        now_named = coming.get(name)
        return before(name) if now_named is None else tensors.fetch(store, now_named)

    found: list[Changed] = []
    for each in staged:
        weight = quantized.weight_of_scale(each.name)
        if weight is not None and weight in coming:
            continue  # told with its weight, as the numbers they mean together
        was, now = before(each.name), after(each.name)
        if was.shape != now.shape:
            raise Refused(f"A staged tensor does not have the shape of {each.name}.")
        if quantized.is_numbers(now):
            # A weight stored as fp8 is told apart as the numbers it means.
            scale = quantized.scales_of(each.name)
            was, now = quantized.read(was, before(scale)), quantized.read(now, after(scale))
        found.append(Changed(each.name, relative_change(was, now), stable_rank(was, now)))
    return found
