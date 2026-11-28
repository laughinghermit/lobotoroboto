"""A layer whose MLP is a mixture of experts: a router, and experts of which a few are used
for each token. Found from the model itself and checked by what it does, never by a name.

The standard library keeps a mixture's experts in one tensor of three sides,
`[experts, outputs, inputs]` (or `[experts, inputs, outputs]` where it says it keeps them
the other way round), while a model's files may hold each expert's matrix on its own. What
the files call each piece is read from the library's own way of saving the model, one
tensor at a time, and kept only where the piece is a view of the open tensor: then a change
written to a piece by its name in the files is written into the open model too.

An expert's key, the vector its writer turns into what it adds to the stream, is internal
to the library's code and is never computed again here by a copy of that code. It is read
from what the layer's MLP does, by the one property a writer has: what the MLP hands on is
linear in the writer's matrix. With every writer silent but one, and that one's matrix a
column of ones on its diagonal (`selector`), what the MLP hands on is that writer's key,
times whatever the router gave it: the key that counts (`keys`). Where an expert was not
chosen for a token, its key there is zero.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, cast

import torch

# How close two readings of the same numbers must be to count as the same.
_CLOSE = 1e-3


@dataclass(frozen=True)
class Piece:
    """One tensor of a model's files that is a piece of one of the open model's tensors:
    the matrix of one expert."""

    name: str  # in the files
    index: int  # which expert, along the open tensor's first side


@dataclass(frozen=True)
class Mixture:
    """The experts of one layer, and where each one writes into the stream from."""

    block: str  # the module whose output is all that the layer's MLP writes
    router: str  # the open model's name of the router's weight, `[experts, width]`
    experts: str  # the module of the experts
    count: int  # how many experts there are
    writer: str  # the open model's name of the tensor every expert writes through
    transposed: bool  # kept as `[experts, inputs, outputs]`
    inputs: int  # how wide an expert's key is
    bias: str | None  # the open model's name of the experts' biases, where they have them
    # For each expert, where the files keep its writer's matrix: the tensor's name, and the
    # expert's place along that tensor's first side, or nothing where it is that
    # expert's alone. The same for the biases, where there are any.
    stored: tuple[tuple[str, int | None], ...]
    stored_biases: tuple[tuple[str, int | None], ...] = ()
    # Where the library does not say which way round the experts' matrices are kept and
    # either way leaves one writer: the reading the other way round, until what the
    # experts do settles it (`settle`).
    other_way: Mixture | None = None

    @property
    def tensors(self) -> tuple[str, ...]:
        """Every tensor of the files through which the experts write, each once."""
        seen: list[str] = []
        for name, _index in (*self.stored, *self.stored_biases):
            if name not in seen:
                seen.append(name)
        return tuple(seen)


# ---------------------------------------------------------------------------------------
# By structure


def has_experts(model: Any) -> bool:
    """Whether a model keeps any tensor of three sides, as the library keeps a mixture's
    experts. Only such a model's names are read from the library's way of saving it: every
    other model's are found as they always were."""
    return any(tensor.dim() == 3 for _name, tensor in model.named_parameters())


def converted(
    model: Any, held: Sequence[str], names: Mapping[str, str]
) -> tuple[dict[str, str], dict[str, tuple[Piece, ...]]]:
    """For each of the model's own tensors that has no name in the files yet: its name
    there, where the library saves it under another name, or its pieces, where the library
    saves it as many tensors and each is a view of it. One the library saves otherwise is
    left as it is: nothing is ever written to it by its name in the files."""
    from transformers.core_model_loading import (  # noqa: PLC0415  (heavy)
        revert_weight_conversion,
    )

    there = set(held)
    renamed: dict[str, str] = {}
    pieces: dict[str, tuple[Piece, ...]] = {}
    for own, tensor in model.named_parameters():
        if own in names:
            continue
        try:
            saved = cast(dict[str, torch.Tensor], revert_weight_conversion(model, {own: tensor}))
        except Exception:  # noqa: S112  (a tensor the library cannot say is left as it is)
            continue
        if not saved or not set(saved) <= there:
            continue
        if len(saved) == 1:
            ((name, each),) = saved.items()
            if tuple(each.shape) == tuple(tensor.shape) and _same_numbers(each, tensor, None):
                renamed[own] = name
            continue
        found = [_piece_of(name, each, tensor) for name, each in saved.items()]
        kept = [each for each in found if each is not None]
        if len(kept) == len(found) and sorted(each.index for each in kept) == list(
            range(int(tensor.shape[0]))
        ):
            pieces[own] = tuple(sorted(kept, key=lambda each: each.index))
    return renamed, pieces


def _same_numbers(each: torch.Tensor, tensor: torch.Tensor, index: int | None) -> bool:
    """Whether a saved tensor is the open one, or one expert of it, as a view: the same
    storage, at the same place, with the same steps."""
    on_meta = each.device.type == "meta" or tensor.device.type == "meta"
    if not on_meta and each.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
        return False
    steps = [int(step) for step in tensor.stride()]
    offset = int(tensor.storage_offset()) + (0 if index is None else index * steps[0])
    wanted = steps if index is None else steps[1:]
    return int(each.storage_offset()) == offset and [int(step) for step in each.stride()] == wanted


def _piece_of(name: str, each: torch.Tensor, tensor: torch.Tensor) -> Piece | None:
    if tensor.dim() < 2 or tuple(each.shape) != tuple(tensor.shape[1:]):
        return None
    step = int(tensor.stride(0))
    if step == 0:
        return None
    index, rest = divmod(int(each.storage_offset()) - int(tensor.storage_offset()), step)
    if rest != 0 or not 0 <= index < int(tensor.shape[0]):
        return None
    return Piece(name, index) if _same_numbers(each, tensor, index) else None


def views(model: Any, pieces: Mapping[str, tuple[Piece, ...]]) -> dict[str, torch.Tensor]:
    """Each piece, by its name in the files, as a view of the open tensor: what is
    written to it is written into the model."""
    found: dict[str, torch.Tensor] = {}
    for own, held in pieces.items():
        tensor = cast(torch.Tensor, model.get_parameter(own))
        for piece in held:
            found[piece.name] = tensor[piece.index]
    return found


def find(
    path: str,
    layer: Any,
    width: int,
    *,
    names: Mapping[str, str],
    pieces: Mapping[str, tuple[Piece, ...]],
    refused: Callable[[str], Exception],
) -> Mixture | None:
    """The mixture of experts in a layer, or nothing where the layer has none: a module
    that keeps several experts' matrices in tensors of three sides, one of whose sides is
    as wide as the stream."""
    found: list[tuple[str, Any]] = []
    for relative, module in layer.named_modules():
        own = [
            tensor
            for _name, tensor in module.named_parameters(recurse=False)
            if tensor.dim() == 3 and int(tensor.shape[0]) >= 2 and width in tensor.shape[1:]
        ]
        if relative and own:
            found.append((relative, module))
    if not found:
        return None
    if len(found) != 1:
        raise refused("This model's layers hold more than one set of experts.")
    relative, module = found[0]
    # Which way round the experts' matrices are kept: as the library says, where it says
    # so; otherwise each way that leaves one writer, the other settled by what they do
    # (`settle`).
    said = getattr(module, "is_transposed", None)
    ways = [bool(said)] if isinstance(said, bool) else [False, True]
    three = [
        (name, tensor)
        for name, tensor in module.named_parameters(recurse=False)
        if tensor.dim() == 3
    ]
    readings: list[Mixture] = []
    for transposed in ways:
        side, other = (2, 1) if transposed else (1, 2)
        writing = [
            (name, tensor)
            for name, tensor in three
            if int(tensor.shape[side]) == width and int(tensor.shape[other]) != width
        ]
        if len(writing) == 1:
            readings.append(
                _reading(
                    path,
                    layer,
                    width,
                    found=(relative, module, writing[0], transposed),
                    names=names,
                    pieces=pieces,
                    refused=refused,
                )
            )
    if not readings:
        raise refused("This model's experts' writers into the stream could not be told apart.")
    if len(readings) == 1:
        return readings[0]
    return replace(readings[0], other_way=readings[1])


def _reading(
    path: str,
    layer: Any,
    width: int,
    *,
    found: tuple[str, Any, tuple[str, torch.Tensor], bool],
    names: Mapping[str, str],
    pieces: Mapping[str, tuple[Piece, ...]],
    refused: Callable[[str], Exception],
) -> Mixture:
    """One reading of a layer's experts: with this tensor as the one they write through,
    kept this way round."""
    relative, module, (writer_name, writer), transposed = found
    other = 1 if transposed else 2
    count = int(writer.shape[0])
    biases = [
        name
        for name, tensor in module.named_parameters(recurse=False)
        if tensor.dim() == 2 and tuple(int(side) for side in tensor.shape) == (count, width)
    ]
    bias_name = biases[0] if len(biases) == 1 and "bias" in biases[0] else None
    experts = f"{path}.{relative}"
    if "." not in relative:
        raise refused("This model's experts are not in a part of their own in its layers.")
    inside, leaf = relative.rsplit(".", 1)
    block = f"{path}.{inside}"
    routers = [
        name
        for name, tensor in layer.get_submodule(inside).named_parameters()
        if not name.startswith(f"{leaf}.")
        and tuple(int(side) for side in tensor.shape) == (count, width)
    ]
    if len(routers) != 1:
        raise refused("This model's router among its experts could not be found.")
    own_writer = f"{experts}.{writer_name}"
    stored = _stored(own_writer, count, names, pieces, refused)
    own_bias = None if bias_name is None else f"{experts}.{bias_name}"
    return Mixture(
        block=block,
        router=f"{block}.{routers[0]}",
        experts=experts,
        count=count,
        writer=own_writer,
        transposed=transposed,
        inputs=int(writer.shape[other]),
        bias=own_bias,
        stored=stored,
        stored_biases=() if own_bias is None else _stored(own_bias, count, names, pieces, refused),
    )


def _stored(
    own: str,
    count: int,
    names: Mapping[str, str],
    pieces: Mapping[str, tuple[Piece, ...]],
    refused: Callable[[str], Exception],
) -> tuple[tuple[str, int | None], ...]:
    """Where the files keep each expert's matrix of one of the open model's tensors."""
    held = pieces.get(own)
    if held is not None and len(held) == count:
        return tuple((piece.name, None) for piece in held)
    name = names.get(own)
    if name is not None:
        return tuple((name, index) for index in range(count))
    raise refused("The experts' tensors are not in the model's files under any name.")


# ---------------------------------------------------------------------------------------
# By what they do


def matrices(model: Any, mixture: Mixture) -> list[torch.Tensor]:
    """Each expert's writer matrix, as `[width, inputs]`: a view of the open tensor."""
    tensor = cast(torch.Tensor, model.get_parameter(mixture.writer))
    return [
        tensor[index].T if mixture.transposed else tensor[index] for index in range(mixture.count)
    ]


def _out(out: Any) -> torch.Tensor:
    found = cast(Any, out)[0] if isinstance(out, tuple) else out
    return cast(torch.Tensor, found)


class Inputs:
    """What one module was given in a run, to give it again."""

    def __init__(self) -> None:
        self.args: tuple[Any, ...] = ()
        self.kwargs: dict[str, Any] = {}

    def again(self, module: Any) -> torch.Tensor:
        with torch.no_grad():
            return _out(module(*self.args, **self.kwargs))


def given(stack: ExitStack, module: Any, into: list[Inputs]) -> None:
    """Keeps what a module is given, each time it runs, while the stack lasts."""

    def keep(_module: Any, args: Any, kwargs: Any) -> None:
        kept = Inputs()
        kept.args = tuple(
            each.detach() if isinstance(each, torch.Tensor) else each for each in args
        )
        kept.kwargs = {
            key: each.detach() if isinstance(each, torch.Tensor) else each
            for key, each in kwargs.items()
        }
        into.append(kept)

    handle = module.register_forward_pre_hook(keep, with_kwargs=True)
    stack.callback(handle.remove)


class _Silenced:
    """Every one of some matrices is zeros for as long as the block lasts, and is put back
    as it was afterwards."""

    def __init__(self, held: Sequence[torch.Tensor]) -> None:
        self.held = list(held)
        self.was = [each.detach().clone() for each in self.held]

    def __enter__(self) -> _Silenced:
        with torch.no_grad():
            for each in self.held:
                each.zero_()
        return self

    def __exit__(self, *_: object) -> None:
        with torch.no_grad():
            for each, was in zip(self.held, self.was, strict=True):
                each.copy_(was)


def keys(block: Any, inputs: Inputs, held: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """The key of each of some writer matrices `[width, inputs]` at every token the block
    was given, `[tokens, inputs]`: what the matrix is multiplied with, times what the
    router gave its expert. Read from what the block does: with every matrix silent, and
    then with selectors of some inputs of a few matrices at a time, each selector writing
    into rows of the stream of its own, so that one run reads several keys apart."""
    found: list[torch.Tensor] = []
    with _Silenced(held):
        base = inputs.again(block)
        width = int(base.shape[-1])
        base = base.reshape(-1, width).float()
        found = [
            torch.zeros(
                (base.shape[0], int(each.shape[1])), dtype=torch.float32, device=base.device
            )
            for each in held
        ]
        # Each piece: which matrix, its first input, how many, and the first row it uses.
        pieces = [
            (which, start, min(width, int(matrix.shape[1]) - start))
            for which, matrix in enumerate(held)
            for start in range(0, int(matrix.shape[1]), width)
        ]
        runs: list[list[tuple[int, int, int, int]]] = [[]]
        used_rows = 0
        for which, start, many in pieces:
            if used_rows + many > width:
                runs.append([])
                used_rows = 0
            runs[-1].append((which, start, many, used_rows))
            used_rows += many
        for run in runs:
            with torch.no_grad():
                for which, start, many, row in run:
                    steps = torch.arange(many, device=held[which].device)
                    held[which][row + steps, start + steps] = 1.0
            try:
                out = inputs.again(block).reshape(-1, width).float() - base
            finally:
                with torch.no_grad():
                    for which, _start, _many, _row in run:
                        held[which].zero_()
            for which, start, many, row in run:
                found[which][:, start : start + many] = out[:, row : row + many]
    return found


def used(block: Any, inputs: Inputs, held: Sequence[torch.Tensor]) -> torch.Tensor:
    """Which of some writer matrices each token's output depends on, `[tokens, matrices]`:
    a matrix silenced on its own changes what the block hands on at the token."""
    whole = inputs.again(block)
    width = int(whole.shape[-1])
    whole = whole.reshape(-1, width).float()
    # Each token against its own scale: a first token often writes far more than the rest.
    scale = whole.abs().amax(dim=-1).clamp_min(1e-6).cpu()
    marks = torch.zeros((whole.shape[0], len(held)), dtype=torch.bool)
    for index, matrix in enumerate(held):
        with _Silenced([matrix]):
            out = inputs.again(block).reshape(-1, width).float()
        moved = (out - whole).abs().amax(dim=-1).cpu()
        marks[:, index] = moved > _CLOSE * scale
    return marks


def check(
    model: Any,
    mixtures: Sequence[Mixture | None],
    shared: Sequence[torch.Tensor | None],
    run: Callable[[], None],
) -> bool:
    """Whether what was found as each layer's mixture is one, by what it does, on one run
    of the model (`run`):

    - the experts' outputs have nothing along a direction once every expert's writer
      matrix has had what it writes along it taken out: those are the writers;
    - what the block hands on is the sum of each writer matrix times its key, as the keys
      were read: the keys are what the writers are multiplied with;
    - at every token some expert is chosen (its key there is not zero) and at some token
      some expert is not, and an expert that was not chosen for a token, silenced, changes
      nothing the block hands on at it;
    - what was found as the router chooses: with two of its rows swapped, of an expert
      chosen at the last token and one that was not, the experts that count there change."""
    blocks = [None if each is None else model.get_submodule(each.block) for each in mixtures]
    kept: list[list[Inputs]] = [[] for _each in mixtures]
    with ExitStack() as stack:
        for index, block in enumerate(blocks):
            if block is not None:
                given(stack, block, kept[index])
        run()
    for index, mixture in enumerate(mixtures):
        block = blocks[index]
        if mixture is None or block is None:
            continue
        if len(kept[index]) != 1:
            return False
        if not _one(model, mixture, block, kept[index][0], shared[index]):
            return False
    return True


def _one(
    model: Any, mixture: Mixture, block: Any, inputs: Inputs, extra: torch.Tensor | None
) -> bool:
    """The checks of `check`, on one layer's mixture."""
    experts = matrices(model, mixture)
    if not _writes_through(model, mixture, inputs, experts):
        return False
    every = [*experts, *([] if extra is None else [extra])]
    found = keys(block, inputs, every)
    if not _rebuilt(block, inputs, every, found):
        return False
    chosen = torch.stack(
        [key.abs().amax(dim=-1).cpu() > 0 for key in found[: mixture.count]], dim=1
    )
    moved = used(block, inputs, experts)
    if bool((moved & ~chosen).any()) or not bool(moved.any(dim=1).all()) or bool(chosen.all()):
        return False
    return _router_chooses(model, mixture, block, inputs, (experts, moved))


def settle(
    model: Any, mixtures: Sequence[Mixture | None], run: Callable[[], None]
) -> list[Mixture | None]:
    """Each layer's mixture, with which way round its experts are kept settled where the
    library left it open: the reading whose writer, made to write nothing along a
    direction, makes the experts write nothing along it. Where neither or both do, the
    first reading is kept, and the checks refuse it (`check`)."""
    blocks = [
        None if each is None or each.other_way is None else model.get_submodule(each.block)
        for each in mixtures
    ]
    if all(block is None for block in blocks):
        return list(mixtures)
    kept: list[list[Inputs]] = [[] for _each in mixtures]
    with ExitStack() as stack:
        for index, block in enumerate(blocks):
            if block is not None:
                given(stack, block, kept[index])
        run()
    settled: list[Mixture | None] = []
    for index, mixture in enumerate(mixtures):
        if mixture is None or mixture.other_way is None or len(kept[index]) != 1:
            settled.append(mixture)
            continue
        first = replace(mixture, other_way=None)
        second = replace(mixture.other_way, other_way=None)
        holds = [
            _writes_through(model, each, kept[index][0], matrices(model, each))
            for each in (first, second)
        ]
        settled.append(second if holds == [False, True] else first)
    return settled


def _writes_through(
    model: Any, mixture: Mixture, inputs: Inputs, experts: Sequence[torch.Tensor]
) -> bool:
    """With what every expert's writer matrix (and bias) writes along a direction taken
    out, the experts write nothing along it."""
    module = model.get_submodule(mixture.experts)
    seen: list[Inputs] = []
    with ExitStack() as stack:
        given(stack, module, seen)
        inputs.again(model.get_submodule(mixture.block))
    if not seen:
        return False
    width = int(experts[0].shape[0])
    drawn = torch.randn(width, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    unit = drawn / float(cast(torch.Tensor, torch.linalg.vector_norm(drawn)))
    bias = None if mixture.bias is None else cast(torch.Tensor, model.get_parameter(mixture.bias))
    held = [*experts, *([] if bias is None else [bias])]
    was = [each.detach().clone() for each in held]
    try:
        with torch.no_grad():
            for matrix in experts:
                toward = unit.to(device=matrix.device, dtype=matrix.dtype)
                matrix.sub_(torch.outer(toward, toward @ matrix))
            if bias is not None:
                toward = unit.to(device=bias.device, dtype=bias.dtype)
                bias.sub_((bias @ toward).unsqueeze(-1) * toward)
        out = seen[0].again(module).float()
    finally:
        with torch.no_grad():
            for each, before in zip(held, was, strict=True):
                each.copy_(before)
    whole = seen[0].again(module).float()
    along = float((out @ unit.to(out.device)).abs().max())
    return along <= _CLOSE * max(float(whole.abs().max()), 1e-6)


def _rebuilt(
    block: Any, inputs: Inputs, every: Sequence[torch.Tensor], found: Sequence[torch.Tensor]
) -> bool:
    """Whether the block hands on, beside what it hands on with every writer silent, the
    sum of each writer matrix times its key as the keys were read."""
    with _Silenced(every):
        base = inputs.again(block)
    width = int(base.shape[-1])
    rebuilt = base.reshape(-1, width).float()
    for matrix, key in zip(every, found, strict=True):
        rebuilt = rebuilt + key @ matrix.detach().float().T
    whole = inputs.again(block).reshape(-1, width).float()
    scale = max(float(whole.abs().max()), 1e-6)
    return float((rebuilt - whole).abs().max()) <= _CLOSE * scale


def _router_chooses(
    model: Any,
    mixture: Mixture,
    block: Any,
    inputs: Inputs,
    seen: tuple[Sequence[torch.Tensor], torch.Tensor],
) -> bool:
    """With the router's rows of an expert used at the last token and of one that was not
    swapped, the experts used there change: for one such pair at least, since a router
    may add a bias of each expert's own to what it chooses by. `seen` is the experts'
    writer matrices, and which of them each token used."""
    experts, marks = seen
    last = marks[-1]
    chosen = [index for index in range(mixture.count) if bool(last[index])]
    left = [index for index in range(mixture.count) if not bool(last[index])]
    if not chosen or not left:
        return False
    router = cast(torch.Tensor, model.get_parameter(mixture.router))
    was = router.detach().clone()
    one = chosen[0]
    try:
        for other in left:
            with torch.no_grad():
                router.copy_(was)
                router[one] = was[other]
                router[other] = was[one]
            if not torch.equal(used(block, inputs, experts)[-1], last):
                return True
    finally:
        with torch.no_grad():
            router.copy_(was)
    return False
