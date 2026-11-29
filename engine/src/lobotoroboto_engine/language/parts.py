"""Where a language model's parts are, found from the model itself and checked by what they do.

No list of names says where a family keeps its layers. They are read off the open model's
own structure, the same way for every family:

- The layers: the one list of modules, as long as the model says it has layers, whose
  members hold projections.
- In a layer, its attention: the part of the layer that holds the most projections that
  read the stream. What it writes into the stream goes through its last projection whose
  outputs are as wide as the stream. What the MLP writes goes through the layer's last
  such projection outside the attention: the last projection of the MLP.
- The tables that write into the stream before the first layer: the word table, and a
  table of positions where the model has one.
- The adapter's places: the attention's projections that read the stream, the query and
  the value where it has them apart, and otherwise its one projection that makes all three.
- In a hybrid whose other layers mix their tokens by linear attention (`linear_layers`),
  such a layer's linear attention is its token mixer, in place of an attention: its writer
  is the projection whose output it hands on, and an adapter sits on its query and value,
  or on the one projection that makes its query, key and value together.

A projection is a linear layer, stored as `[outputs, inputs]`, or GPT-2's `Conv1D`, stored
the other way round. Every tensor is named as it is named in the model's own files.

That is a guess about structure, and each thing that is built on it is checked once, on a
few tokens, by what it does (`Checked`): that each layer reads what the one before handed
on; that silencing a layer's two writers leaves the stream unchanged across it; that once
the two write nothing along a direction, the layer adds nothing along it; that what was
taken for the attention's writer reads other tokens and what was taken for the MLP's reads
its own token alone (so the edit rewrites the MLP's matrix, whatever order a model
registers its parts in); that the stream
before the first layer is what the tables gave; that the answer is read from the last
stream through the final norm and the output table; and that a later token changes nothing
any layer hands on at an earlier one. A change that rests on a check that
failed is refused in a sentence, never made on a wrong guess.

None of this decides whether a model opens. A model opens where LoRA attaches to it
(`trainable`), and is fine-tuned there; these parts and checks decide only whether the
direct changes (refusing less or more, shrinking) are offered on it.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import Any, cast

import torch
from transformers.pytorch_utils import Conv1D

from lobotoroboto_engine.language import mixture as mixtures
from lobotoroboto_engine.language.mixture import Mixture, Piece
from lobotoroboto_engine.refusal import Refused

# How close two readings of the same numbers must be to count as the same: float32, and
# a GPU's own way of adding up.
_CLOSE = 1e-3
# How many tokens the checks read.
_PROBE = 8


@dataclass(frozen=True)
class Projection:
    """One projection of a layer."""

    module: str  # its path in the open model
    weight: str  # its weight's name in the model's files
    bias: str | None  # its bias's name there, where it has one
    transposed: bool  # stored `[inputs, outputs]`, as GPT-2's Conv1D is
    inputs: int
    outputs: int

    @property
    def leaf(self) -> str:
        """Its own name within its parent, such as `q_proj`."""
        return self.module.rsplit(".", 1)[-1]

    @property
    def tensors(self) -> list[str]:
        """Its weight, and its bias where it has one."""
        return [self.weight] if self.bias is None else [self.weight, self.bias]


@dataclass(frozen=True)
class Layer:
    """One layer: where it is, and its parts."""

    module: str
    # What the layer's token mixer writes into the stream goes through it: its attention,
    # or, in a hybrid's layer of linear attention, its linear attention.
    attention: Projection
    # What the MLP writes into the stream: the last projection of the MLP. In a layer
    # with a mixture of experts, the projection of an expert every token uses, where there
    # is one, and otherwise nothing.
    mlp: Projection | None
    adapted: tuple[Projection, ...]  # where an adapter sits
    mixture: Mixture | None = None  # the layer's experts, where its MLP is a mixture
    # Whether the layer mixes its tokens by linear attention (`linear_layers`), not by
    # attention over every earlier token.
    linear: bool = False

    @property
    def writers(self) -> tuple[Projection, ...]:
        """The projections through which the layer writes into the stream."""
        return (self.attention,) if self.mlp is None else (self.attention, self.mlp)

    @property
    def hooked(self) -> tuple[str, ...]:
        """The module of each of the layer's writers into the stream: the attention's
        first, and its experts' last, where it has them."""
        paths = tuple(writer.module for writer in self.writers)
        return paths if self.mixture is None else (*paths, self.mixture.experts)

    @property
    def writing(self) -> tuple[str, ...]:
        """Every tensor of the files through which the layer writes into the stream."""
        names = tuple(name for writer in self.writers for name in writer.tensors)
        return names if self.mixture is None else (*names, *self.mixture.tensors)


@dataclass(frozen=True)
class Parts:
    """Where a model's parts are, by its structure."""

    width: int  # how wide the stream is
    layers: tuple[Layer, ...]
    layer_list: str  # what every layer's tensors begin with in the files, before the number
    words: str  # the word table's name in the files
    tables: tuple[str, ...]  # every table that writes into the stream, the word table first
    table_modules: tuple[str, ...]
    tied: bool  # whether the answer is read through the word table itself
    names: Mapping[str, str] = field(repr=False)  # a tensor's name in the files, by its own

    def layer_of(self, name: str) -> int | None:
        """The layer a tensor of the files belongs to, or nothing."""
        found = re.match(rf"^{re.escape(self.layer_list)}(\d+)\.", name)
        return None if found is None else int(found.group(1))

    @property
    def hybrid(self) -> bool:
        """Whether some of the model's layers mix their tokens by linear attention and the
        rest by attention."""
        return any(layer.linear for layer in self.layers)

    def mixing(self, layers: Sequence[int]) -> tuple[str, ...] | None:
        """For a hybrid, how each of some layers mixes its tokens, in the words an answer
        gives: "full attention" or "linear attention". Nothing for any other model."""
        if not self.hybrid:
            return None
        return tuple(MIXING[self.layers[index].linear] for index in layers)


# How an answer names the way a hybrid's layer mixes its tokens.
MIXING = {False: "full attention", True: "linear attention"}


# ---------------------------------------------------------------------------------------
# By structure


def _projection(module: Any) -> tuple[int, int, bool] | None:
    """A module's inputs, outputs and orientation, where it is a projection."""
    if isinstance(module, torch.nn.Linear):
        return int(module.in_features), int(module.out_features), False
    if isinstance(module, Conv1D):
        inputs, outputs = (int(side) for side in module.weight.shape)
        return inputs, outputs, True
    return None


def trainable(
    model: Any, names: Mapping[str, str], held: Collection[str] | None = None
) -> tuple[Projection, ...]:
    """Every projection LoRA can attach to, found as PEFT finds them for "all-linear": each
    linear layer of the model (and GPT-2's Conv1D), but the output table. No list of names,
    and no check of structure: what a fine-tuning needs is only these. One whose weight is
    not a tensor of the model's files (the library made it from others as it opened the
    model) is left out: a merge into it could not be stored. With no files named (`held`),
    every name is taken as its own."""
    head = model.get_output_embeddings()
    there = None if held is None else set(held)
    found: list[Projection] = []
    for path, module in model.named_modules():
        shape = _projection(module)
        if not path or shape is None or module is head:
            continue
        weight = names.get(f"{path}.weight", f"{path}.weight")
        if there is not None and weight not in there:
            continue
        bias = getattr(module, "bias", None)
        found.append(
            Projection(
                module=path,
                weight=weight,
                bias=None if bias is None else names.get(f"{path}.bias", f"{path}.bias"),
                transposed=shape[2],
                inputs=shape[0],
                outputs=shape[1],
            )
        )
    return tuple(found)


_CALLED: weakref.WeakKeyDictionary[Any, frozenset[str]] = weakref.WeakKeyDictionary()


def called(model: Any, projections: Sequence[Projection]) -> tuple[Projection, ...]:
    """Of these projections, those whose output an adapter can train: once the model reads
    a few tokens, each is run as a module, given a stream as wide as its inputs and making
    one as wide as its outputs, and what it makes reaches the answer by a gradient. A model
    may read a projection's weight in its own way (Mamba's reference path reads
    `dt_proj.weight` itself), or only pick by what it makes (an indexer that chooses
    tokens), and an adapter there would learn nothing. Found once for each open model."""
    known = _CALLED.get(model)
    if known is None:
        modules = dict(model.named_modules())
        wrong: set[str] = set()
        weight = model.get_input_embeddings().weight
        nudges = {
            each.module: torch.zeros(
                (), device=weight.device, dtype=weight.dtype, requires_grad=True
            )
            for each in projections
        }

        def watching(projection: Projection) -> _Hook:
            def hook(_module: Any, inputs: Any, out: Any) -> Any:
                given = inputs[0] if inputs else None
                if not (
                    isinstance(given, torch.Tensor)
                    and isinstance(out, torch.Tensor)
                    and given.shape[-1] == projection.inputs
                    and out.shape[-1] == projection.outputs
                ):
                    wrong.add(projection.module)
                    return None
                return out + nudges[projection.module]

            return hook

        with ExitStack() as stack, torch.enable_grad():
            for projection in projections:
                _hook(stack, modules[projection.module], watching(projection))
            logits = model(input_ids=_probe(model), use_cache=False).logits
            cast(torch.Tensor, logits).float().sum().backward()
        known = frozenset(
            path for path, nudge in nudges.items() if nudge.grad is not None and path not in wrong
        )
        _CALLED[model] = known
    return tuple(each for each in projections if each.module in known)


# What is said of a model LoRA cannot attach to.
NOTHING_TO_TRAIN = (
    "This model has no linear layer whose weights are in its files for LoRA to attach to, so "
    "it cannot be fine-tuned. LobotoRoboto opens the language models LoRA fine-tunes."
)


def file_names(model: Any, held: Sequence[str] | None) -> dict[str, str]:
    """Each of the model's own tensors by the name it has in the files. A library may keep
    a model's base under a prefix its files leave out, as GPT-2's does: the name is then
    found without it, or with it. With no files to look at, a name is its own."""
    own = [name for name, _tensor in model.named_parameters()]
    if held is None:
        return {name: name for name in own}
    there = set(held)
    prefix = f"{getattr(model, 'base_model_prefix', '')}."
    names: dict[str, str] = {}
    for name in own:
        if name in there:
            names[name] = name
        elif prefix != "." and name.startswith(prefix) and name[len(prefix) :] in there:
            names[name] = name[len(prefix) :]
        elif prefix != "." and f"{prefix}{name}" in there:
            names[name] = f"{prefix}{name}"
    return names


def _cannot(what: str) -> Refused:
    return Refused(
        f"{what} LobotoRoboto cannot reach inside this model to change it directly: it is "
        "fine-tuned only."
    )


def find(
    model: Any, names: Mapping[str, str], pieces: Mapping[str, tuple[Piece, ...]] | None = None
) -> Parts:
    """Finds a model's parts by its structure: on an open model or on its bare skeleton.
    Refuses a model whose parts cannot be told apart. `pieces` are what the files call
    each expert's matrix, where they keep them apart (`mixture.converted`)."""
    refuse_what_is_not_a_transformer(model)
    count = getattr(model.config, "num_hidden_layers", None)
    if not isinstance(count, int) or count < 1:
        raise _cannot("This model does not say how many layers it has.")
    embedding = model.get_input_embeddings()
    weight = getattr(embedding, "weight", None)
    if not isinstance(embedding, torch.nn.Embedding) or weight is None:
        raise _cannot("This model's word table could not be found.")
    width = int(weight.shape[1])
    modules = dict(model.named_modules())
    lists = [
        path
        for path, module in modules.items()
        if isinstance(module, torch.nn.ModuleList)
        and len(module) == count
        and all(any(_projection(each) for each in member.modules()) for member in module)
    ]
    if len(lists) != 1:
        raise _cannot("This model's layers could not be told apart in it.")
    path = lists[0]
    linear = linear_layers(model) or {}
    layers = tuple(
        _layer(
            f"{path}.{index}",
            modules[f"{path}.{index}"],
            width,
            names,
            pieces or {},
            mixer=linear.get(index),
        )
        for index in range(count)
    )
    layer_list = _layer_list(layers, names)

    words_path = next(path for path, module in modules.items() if module is embedding)
    tables = [words_path]
    for each, module in modules.items():
        inside_layers = each == path or each.startswith(f"{path}.")
        if (
            module is not embedding
            and isinstance(module, torch.nn.Embedding)
            and int(module.weight.shape[1]) == width
            and not inside_layers
        ):
            tables.append(each)
    head = model.get_output_embeddings()
    if head is None or getattr(head, "weight", None) is None:
        raise _cannot("This model's output table could not be found.")
    return Parts(
        width=width,
        layers=layers,
        layer_list=layer_list,
        words=_named(names, f"{words_path}.weight"),
        tables=tuple(_named(names, f"{each}.weight") for each in tables),
        table_modules=tuple(tables),
        tied=head.weight is weight,
        names=dict(names),
    )


# What a model's configuration may call the kind of each of its layers.
_LAYER_KINDS = ("layer_types", "layers_block_type")
# How a configuration says how many heads its attention has.
_HEADS = ("num_attention_heads", "n_head", "num_heads")
# The words by which a configuration names a layer that mixes its tokens otherwise than
# by attention.
_OTHER_KINDS = ("linear", "mamba", "conv", "recurrent", "ssm", "rwkv", "deltanet")


def _said(config: Any, key: str) -> object:
    """What a configuration says under a key, or nothing. A configuration that may say a
    different thing for each layer refuses to say one thing for all: that is nothing."""
    try:
        return cast(object, getattr(config, key, None))
    except Exception:
        return None


def _has_heads(config: Any, depth: int = 0) -> bool:
    """Whether a configuration says its attention has heads: itself, layer by layer (then
    it is taken to), or in a configuration of a part of the model that it holds."""
    for each in _HEADS:
        try:
            if getattr(config, each, None):
                return True
        except Exception:
            return True
    if depth > 1:
        return False
    try:
        held = list(cast(dict[str, object], vars(config)).values())
    except TypeError:
        return False
    return any(hasattr(each, "to_dict") and _has_heads(each, depth + 1) for each in held)


# What the standard library calls, in the name of a layer's part, a token mixer of linear
# attention: a gated delta net (Qwen 3.5's, OLMo Hybrid's), delta attention (Kimi Linear's,
# Ling's), lightning attention (MiniMax's). The library's configurations name a state-space
# block "linear_attention" too (Jamba's, Bamba's, Granite 4's, Nemotron-H's Mamba layers), and
# such a block is built much as a gated delta net is: a short convolution, a decay, a gated
# norm. Nothing in the numbers tells the two apart, so the library's own word for the part
# is what does. Every part it calls otherwise (a Mamba mixer, a recurrent block, a short
# convolution) is refused as before.
_LINEAR_MIXERS = ("DeltaNet", "DeltaAttention", "LightningAttention")
# What the library calls, in the name of a part, a recurrent or state-space block.
_RECURRENT_PARTS = ("LSTM", "Mamba", "Rwkv", "Rglru")


def _layer_list_of(model: Any) -> tuple[str, Any] | None:
    """The one list of the model's layers, by its path: as `find` finds it."""
    count = getattr(model.config, "num_hidden_layers", None)
    if not isinstance(count, int) or count < 1:
        return None
    lists = [
        (path, module)
        for path, module in model.named_modules()
        if isinstance(module, torch.nn.ModuleList)
        and len(module) == count
        and all(any(_projection(each) for each in member.modules()) for member in module)
    ]
    return lists[0] if len(lists) == 1 else None


def linear_layers(model: Any) -> dict[int, str] | None:
    """Where a model is a hybrid of attention and linear attention that the engine reads:
    for each layer of linear attention, the name of its token mixer within the layer.
    Nothing for any other model.

    A hybrid is read only where everything agrees. Its configuration names each layer's
    kind; every layer it calls "linear_attention" holds one part the library calls a
    linear attention (`_LINEAR_MIXERS`), and every other layer is one of attention and
    holds none; some layers are of each kind; and each convolution in the model is a
    short one, a channel at a time, inside a linear attention. What the layers then do is
    checked (`check`): among others, that what a later token gives changes nothing earlier."""
    config = model.config
    said = _said(config, "layer_types")
    found = _layer_list_of(model)
    if not isinstance(said, list | tuple) or found is None:
        return None
    kinds = [str(each) for each in cast(Sequence[object], said)]
    path, layers = found
    if len(kinds) != len(layers):
        return None
    linear: dict[int, str] = {}
    for index, (kind, layer) in enumerate(zip(kinds, layers, strict=True)):
        mixers = [
            name
            for name, child in layer.named_children()
            if any(word in type(child).__name__ for word in _LINEAR_MIXERS)
        ]
        if kind == "linear_attention" and len(mixers) == 1:
            linear[index] = mixers[0]
        elif mixers or "attention" not in kind or any(word in kind for word in _OTHER_KINDS):
            return None
    if not 0 < len(linear) < len(kinds):
        return None
    inside_mixers = tuple(f"{path}.{index}.{name}." for index, name in linear.items())
    for each, module in model.named_modules():
        if isinstance(module, torch.nn.Conv1d) and not (
            each.startswith(inside_mixers)
            and module.groups == module.in_channels == module.out_channels
        ):
            return None
    return linear


def refuse_what_is_not_a_transformer(model: Any) -> None:
    """Refuses, in a sentence that says what kind of model it is, a model that is not a
    transformer in every layer: one that says it has no attention heads at all (a
    state-space or recurrent model, such as Mamba or RWKV), one that says some of its
    layers are of another kind than attention (linear attention, a state-space block, a
    hybrid of the two), and one whose layers mix their tokens by a convolution. The edits
    and checks here are made for layers that mix tokens by attention, and for a hybrid
    whose other layers mix them by linear attention (`linear_layers`): that one is
    opened."""
    config = model.config
    kind = str(_said(config, "model_type") or "of no named kind")
    why: str | None = None
    hybrid = linear_layers(model) is not None
    if not _has_heads(config):
        why = "its layers mix their tokens by a state-space or recurrent rule, not by attention"
    elif not hybrid:
        for key in _LAYER_KINDS:
            said = _said(config, key)
            if isinstance(said, list | tuple):
                kinds = {str(each) for each in cast(Sequence[object], said)}
                other = sorted(each for each in kinds if any(word in each for word in _OTHER_KINDS))
                if other:
                    named = ", ".join(each.replace("_", " ") for each in other)
                    why = (
                        f"its configuration says some of its layers are of another kind than "
                        f"attention ({named}), such as linear attention, a state-space block or "
                        "a convolution"
                    )
                    break
    if (
        why is None
        and not hybrid
        and any(isinstance(each, torch.nn.Conv1d) for each in model.modules())
    ):
        why = "its layers mix their tokens by a convolution as well as by attention"
    if why is None and any(
        any(word in type(each).__name__ for word in _RECURRENT_PARTS) for each in model.modules()
    ):
        # A recurrent model whose configuration counts heads and names no kinds of layer,
        # as xLSTM's does: the library's own word for its parts says what it is.
        why = "its layers mix their tokens by a state-space or recurrent rule, not by attention"
    if why is not None:
        raise Refused(
            f"This model ({kind}) is not a transformer throughout: {why}. LobotoRoboto "
            "fine-tunes it, and changes how a model refuses or shrinks it only on "
            "transformers, whose every layer mixes its tokens by attention."
        )


def _named(names: Mapping[str, str], own: str) -> str:
    found = names.get(own)
    if found is None:
        raise _cannot(f"The tensor {own} is not in the model's files under any name.")
    return found


def _layer_list(layers: Sequence[Layer], names: Mapping[str, str]) -> str:
    """What every layer's tensors begin with in the files, before the layer's number."""
    first = layers[0]
    own = f"{first.attention.module}.weight"
    relative = own[len(first.module) :]  # such as ".self_attn.o_proj.weight"
    stored = first.attention.weight
    if not stored.endswith(relative) or not stored[: -len(relative)].endswith(".0"):
        raise _cannot("The layers' tensors are not numbered in the model's files.")
    return stored[: -len(relative) - 1]


def _handed_on(mixer: Any, width: int) -> Any:
    """The projection whose output is the very output a linear attention hands on, where
    one is: read by running the linear attention alone on a few tokens of nothing, and
    seeing which tensor each of its projections hands on. It needs nothing but the stream,
    so this runs on a bare skeleton too, with no numbers: the open model and its skeleton
    find the same writer. Nothing where it cannot be run alone."""
    made: list[tuple[Any, Any]] = []

    def keep(module: Any, _inputs: Any, out: Any) -> None:
        made.append((module, out))

    weight = next(iter(mixer.parameters()))
    try:
        with ExitStack() as stack, torch.no_grad():
            for each in mixer.modules():
                if _projection(each) is not None:
                    _hook(stack, each, keep)
            given = torch.zeros((1, _PROBE, width), device=weight.device, dtype=weight.dtype)
            out = _stream(mixer(given))
    except Exception:  # a part that needs more than the stream to run is read by structure
        return None
    return next((module for module, each in made if each is out), None)


def _projections_in(
    path: str, layer: Any, names: Mapping[str, str]
) -> list[tuple[str, Projection]]:
    """Every projection of a layer, beside the name of the part of the layer it is in."""
    found: list[tuple[str, Projection]] = []
    for relative, module in layer.named_modules():
        shape = _projection(module)
        if shape is None or not relative:
            continue
        full = f"{path}.{relative}"
        bias = getattr(module, "bias", None)
        found.append(
            (
                relative.split(".", 1)[0],
                Projection(
                    module=full,
                    weight=_named(names, f"{full}.weight"),
                    bias=None if bias is None else _named(names, f"{full}.bias"),
                    transposed=shape[2],
                    inputs=shape[0],
                    outputs=shape[1],
                ),
            )
        )
    return found


def _adapted(readers: Sequence[Projection], *, linear: bool) -> tuple[Projection, ...]:
    """Where an adapter sits in a token mixer, of the projections that read the stream: the
    query and the value where it has them apart, and otherwise the one projection that
    makes all three, or every one that reads the stream."""
    query = [each for each in readers if each.leaf.startswith("q")]
    value = [each for each in readers if each.leaf.startswith("v")]
    adapted = (query[0], value[0]) if len(query) == 1 and len(value) == 1 else tuple(readers)
    if linear and len(adapted) > 1 and adapted == tuple(readers):
        # A linear attention without a query and a value of their own: the one projection
        # that makes its query, key and value together, the widest of those that read the
        # stream (beside it, gates of a few numbers a head).
        widest = max(each.outputs for each in readers)
        made = [each for each in readers if each.outputs == widest]
        adapted = tuple(made) if len(made) == 1 else adapted
    return adapted


def _layer(
    path: str,
    layer: Any,
    width: int,
    names: Mapping[str, str],
    pieces: Mapping[str, tuple[Piece, ...]],
    *,
    mixer: str | None = None,
) -> Layer:
    """One layer's parts. In a hybrid, `mixer` names the layer's linear attention where it
    has one."""
    mixed = mixtures.find(path, layer, width, names=names, pieces=pieces, refused=_cannot)
    # The part of the layer that holds its experts is its MLP, never its attention.
    mixed_group = None if mixed is None else mixed.experts[len(path) + 1 :].split(".", 1)[0]
    found = _projections_in(path, layer, names)
    reading: dict[str, int] = {}
    for group, projection in found:
        if projection.inputs == width and group != mixed_group:
            reading[group] = reading.get(group, 0) + 1
    if not reading:
        raise _cannot("This model's layers read nothing from the stream by a projection.")
    most = max(reading.values())
    attention_groups = [group for group, many in reading.items() if many == most]
    if mixer is not None:
        # A hybrid's layer of linear attention: its linear attention is its token mixer.
        attention_groups = [mixer] if mixer in reading else []
    if len(attention_groups) != 1:
        raise _cannot("This model's attention could not be told apart from its MLP.")
    attention_group = attention_groups[0]
    in_attention = [each for group, each in found if group == attention_group]
    outside = [each for group, each in found if group != attention_group]
    writes = [each for each in in_attention if each.outputs == width]
    mlp = [each for each in outside if each.outputs == width]
    if not writes:
        raise _cannot("This model's attention has no projection that writes into the stream.")
    if not mlp and mixed is None:
        raise _cannot(
            "This model's layers have no one MLP projection that writes into the stream: "
            "it may share its MLP among experts."
        )
    attention = writes[-1]
    if mixer is not None and len(writes) > 1:
        # A linear attention may hold more than one projection as wide as the stream, such
        # as the gate of its output beside its writer: the writer is the one whose output
        # it hands on.
        handing = _handed_on(layer.get_submodule(mixer), width)
        attention = next(
            (
                each
                for each in writes
                if layer.get_submodule(each.module[len(path) + 1 :]) is handing
            ),
            attention,
        )
    readers = [each for each in in_attention if each is not attention and each.inputs == width]
    adapted = _adapted(readers, linear=mixer is not None)
    if not adapted:
        raise _cannot("This model's attention has no projection that reads the stream.")
    return Layer(
        module=path,
        attention=attention,
        mlp=mlp[-1] if mlp else None,
        adapted=adapted,
        mixture=mixed,
        linear=mixer is not None,
    )


# ---------------------------------------------------------------------------------------
# By what they do


@dataclass(frozen=True)
class Checked:
    """What the checks found, each on its own."""

    chained: bool  # each layer reads what the one before handed on
    silences: bool  # with its two writers silent, a layer leaves the stream as it was
    projects: bool  # with its two writers writing nothing along a direction, nor does it
    embeds: bool  # the stream before the first layer is what the tables gave, scaled
    reads: bool  # the answer is the output table's reading of the normed last stream
    # What was found as the attention's writer reads other tokens, and what was found as
    # the MLP's does not: the two are told apart by what they do, not only where they are.
    apart: bool
    final_norm: str | None  # the module that norms the last stream, where it was found
    # For each layer and each of its writers (`Layer.hooked`), the norm's gain that what
    # it writes goes through before it is added to the stream; nothing where it is added
    # as it is.
    gains: tuple[tuple[torch.Tensor | None, ...], ...] = field(repr=False)
    # What was found as each layer's mixture of experts is one, by what it does
    # (`mixture.check`). True where a model has none.
    routes: bool = True
    # What a later token gives changes nothing any layer's writers wrote at an earlier one.
    causal: bool = True


@dataclass
class _Known:
    parts: Parts | Refused
    checked: Checked | None = None


_KNOWN: weakref.WeakKeyDictionary[Any, _Known] = weakref.WeakKeyDictionary()


def parts_of(
    model: Any,
    names: Mapping[str, str] | None = None,
    pieces: Mapping[str, tuple[Piece, ...]] | None = None,
) -> Parts:
    """A model's parts, found once for each open model. Refuses where they cannot be."""
    known = _KNOWN.get(model)
    if known is None:
        try:
            found: Parts | Refused = _settled(
                model, find(model, names or file_names(model, None), pieces)
            )
        except Refused as refusal:
            found = refusal
        known = _Known(found)
        _KNOWN[model] = known
    if isinstance(known.parts, Refused):
        raise Refused(known.parts.reason)
    return known.parts


def _settled(model: Any, found: Parts) -> Parts:
    """The parts, with which way round each mixture's experts are kept settled by what
    they do, where the library left it open (`mixture.settle`)."""
    if all(layer.mixture is None or layer.mixture.other_way is None for layer in found.layers):
        return found
    modules = dict(model.named_modules())
    layers = [modules[layer.module] for layer in found.layers]

    def run() -> None:
        _run(model, layers)

    settled = mixtures.settle(model, [layer.mixture for layer in found.layers], run)
    return replace(
        found,
        layers=tuple(
            replace(layer, mixture=mixture)
            for layer, mixture in zip(found.layers, settled, strict=True)
        ),
    )


def checked_of(
    model: Any,
    names: Mapping[str, str] | None = None,
    pieces: Mapping[str, tuple[Piece, ...]] | None = None,
) -> Checked:
    """What the checks found on a model, made once for each open model."""
    parts = parts_of(model, names, pieces)
    known = _KNOWN[model]
    if known.checked is None:
        known.checked = _check(model, parts)
    return known.checked


def _stream(out: Any) -> torch.Tensor:
    return cast(torch.Tensor, out[0] if isinstance(out, tuple) else out)


def _given(args: Any, kwargs: Any) -> torch.Tensor:
    found = args[0] if args else kwargs.get("hidden_states")
    return cast(torch.Tensor, found)


def _close(one: torch.Tensor, other: torch.Tensor) -> bool:
    if one.shape != other.shape:
        return False
    scale = max(float(other.float().abs().max()), float(one.float().abs().max()), 1e-6)
    return float((one.float() - other.float()).abs().max()) <= _CLOSE * scale


def _probe(model: Any) -> torch.Tensor:
    vocabulary = int(model.get_input_embeddings().weight.shape[0])
    device = model.get_input_embeddings().weight.device
    return torch.tensor([[(7 * index + 3) % vocabulary for index in range(_PROBE)]], device=device)


type _Hook = Callable[..., Any]


def _hook(stack: ExitStack, module: Any, hook: _Hook, *, before: bool = False) -> None:
    handle = (
        module.register_forward_pre_hook(hook, with_kwargs=True)
        if before
        else module.register_forward_hook(hook)
    )
    stack.callback(handle.remove)


class _Run:
    """One run of the model on the probe: what each layer was given and handed on, and
    what it answered."""

    def __init__(self) -> None:
        self.given: list[torch.Tensor] = []
        self.handed: list[torch.Tensor] = []
        self.logits: torch.Tensor | None = None


def _run(
    model: Any,
    layers: Sequence[Any],
    hooks: Callable[[ExitStack], None] = lambda _stack: None,
) -> _Run:
    """Runs the model on the probe, keeping what each layer was given and handed on."""
    run = _Run()

    def before(_module: Any, args: Any, kwargs: Any) -> None:
        run.given.append(_given(args, kwargs))

    def after(_module: Any, _inputs: Any, out: Any) -> None:
        run.handed.append(_stream(out))

    with ExitStack() as stack, torch.no_grad():
        for layer in layers:
            _hook(stack, layer, before, before=True)
            _hook(stack, layer, after)
        hooks(stack)
        run.logits = cast(torch.Tensor, model(input_ids=_probe(model), use_cache=False).logits)
    if len(run.given) != len(layers) or len(run.handed) != len(layers):
        raise _cannot("This model's layers are not each run once.")
    return run


def _unit(width: int) -> torch.Tensor:
    """A direction of the stream, the same on every computer."""
    drawn = torch.randn(width, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    return drawn / cast(torch.Tensor, torch.linalg.vector_norm(drawn))


class _Seen:
    """What the first run kept beside the layers' streams."""

    def __init__(self) -> None:
        self.written: dict[tuple[int, int], torch.Tensor] = {}
        self.consumers: dict[int, list[tuple[Any, torch.Tensor]]] = {}
        self.tables: list[torch.Tensor] = []
        self.head_given: list[torch.Tensor] = []
        self.outside: list[tuple[str, int, torch.Tensor]] = []


def _seeing(
    model: Any, parts: Parts, modules: Mapping[str, Any], seen: _Seen
) -> Callable[[ExitStack], None]:
    """The hooks of the first run: what the writers write and who reads it, what the
    tables give, what the output table reads, and what each module outside the layers is
    given and makes."""
    list_path = parts.layers[0].module.rsplit(".", 1)[0]
    head = model.get_output_embeddings()

    def keeping(key: tuple[int, int]) -> _Hook:
        def keep(_module: Any, _inputs: Any, out: Any) -> None:
            seen.written[key] = out

        return keep

    def reader(module: Any, args: Any, _kwargs: Any) -> None:
        if args and isinstance(args[0], torch.Tensor):
            seen.consumers.setdefault(id(args[0]), []).append((module, args[0]))

    def table(_module: Any, _inputs: Any, out: Any) -> None:
        seen.tables.append(out)

    def reading(_module: Any, args: Any, kwargs: Any) -> None:
        seen.head_given.append(_given(args, kwargs))

    def making(name: str) -> _Hook:
        def made(_module: Any, args: Any, out: Any) -> None:
            if args and isinstance(args[0], torch.Tensor) and isinstance(out, torch.Tensor):
                seen.outside.append((name, id(args[0]), out))

        return made

    def hooks(stack: ExitStack) -> None:
        for index, layer in enumerate(parts.layers):
            for which, path in enumerate(layer.hooked):
                _hook(stack, modules[path], keeping((index, which)))
            for relative, module in modules[layer.module].named_modules():
                if relative:
                    _hook(stack, module, reader, before=True)
        for path in parts.table_modules:
            _hook(stack, modules[path], table)
        _hook(stack, head, reading, before=True)
        for path, module in modules.items():
            inside_layers = path == list_path or path.startswith(f"{list_path}.")
            if path and not inside_layers and module is not head and not list(module.children()):
                _hook(stack, module, making(path))

    return hooks


def _final_norm(model: Any, modules: Mapping[str, Any], run: _Run, seen: _Seen) -> str | None:
    """The module outside the layers that is given the last stream and hands on what the
    output table reads."""
    if not seen.head_given:
        return None
    last = run.handed[-1]
    read = seen.head_given[0]
    for name, given, out in seen.outside:
        if given == id(last) and out.shape == read.shape and torch.equal(out, read):
            return name
    del model, modules
    return None


def _reads(model: Any, modules: Mapping[str, Any], run: _Run, norm: str | None) -> bool:
    """Whether the output table's reading of the normed last stream is the answer."""
    if norm is None or run.logits is None:
        return False
    with torch.no_grad():
        again = cast(torch.Tensor, model.get_output_embeddings()(modules[norm](run.handed[-1])))
    return _close(again.float(), run.logits.float())


def _silences(parts: Parts, modules: Mapping[str, Any], layers: Sequence[Any], model: Any) -> bool:
    """Whether every layer hands on what it was given, with its two writers writing zeros."""

    def nothing(_module: Any, _inputs: Any, out: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(out)

    def hooks(stack: ExitStack) -> None:
        for layer in parts.layers:
            for path in layer.hooked:
                _hook(stack, modules[path], nothing)

    run = _run(model, layers, hooks)
    return all(_close(out, given) for out, given in zip(run.handed, run.given, strict=True))


def _projects(
    parts: Parts,
    modules: Mapping[str, Any],
    layers: Sequence[Any],
    model: Any,
    gains: Sequence[tuple[torch.Tensor | None, ...]],
) -> bool:
    """Whether every layer adds nothing along a direction once its two writers write
    nothing along it (along it scaled by a norm's gain, where one comes after them)."""
    direction = _unit(parts.width)

    def away(unit: torch.Tensor) -> _Hook:
        def hook(_module: Any, _inputs: Any, out: torch.Tensor) -> torch.Tensor:
            toward = unit.to(device=out.device, dtype=out.dtype)
            return out - (out @ toward).unsqueeze(-1) * toward

        return hook

    def hooks(stack: ExitStack) -> None:
        for index, layer in enumerate(parts.layers):
            for which, path in enumerate(layer.hooked):
                unit = along_gain(direction, gains[index][which])
                _hook(stack, modules[path], away(unit))

    run = _run(model, layers, hooks)
    for out, given in zip(run.handed, run.given, strict=True):
        added = (out - given).float()
        along = float((added @ direction.to(added.device)).abs().max())
        if along > _CLOSE * max(float(added.abs().max()), 1e-6):
            return False
    return True


def _embeds(run: _Run, seen: _Seen) -> bool:
    """Whether what the first layer is given is what the tables gave, at one scale."""
    if not seen.tables:
        return False
    summed = seen.tables[0].float()
    for each in seen.tables[1:]:
        summed = summed + each.float()
    first = run.given[0].float()
    if summed.shape != first.shape:
        return False
    scale = float((summed * first).sum()) / max(float((summed * summed).sum()), 1e-12)
    return _close(first, summed * scale)


def _last(tensor: torch.Tensor) -> torch.Tensor:
    """What a module wrote at the last token. OPT runs its MLP on every token at once, as
    `[tokens, width]`: that is the same numbers."""
    return tensor.reshape(1, -1, tensor.shape[-1])[0, -1].float()


def _apart(
    parts: Parts, modules: Mapping[str, Any], layers: Sequence[Any], model: Any, seen: _Seen
) -> bool:
    """Whether the attention's writer and the MLP's are what they were taken to be.

    Every layer is given what it was given before, but for its first token (a layer of
    linear attention: for every token before its last). Then what the
    attention's writer writes at the last token must change: an attention reads other
    tokens. And with the attention's writer made to write what it wrote before, what the
    MLP's writer writes at the last token must not change: an MLP reads its own token."""
    first = _run(model, layers)  # what each layer is given, on the probe
    other = [given.clone() for given in first.given]
    for layer, each in zip(parts.layers, other, strict=True):
        # A layer of linear attention may forget a token far back, as its decay wills:
        # there every earlier token is given otherwise.
        each[:, : -1 if layer.linear else 1] = each[:, -1:] * 2.0 + 1.0

    def given_again(index: int) -> _Hook:
        def hook(_module: Any, args: Any, kwargs: Any) -> Any:
            if args:
                return (other[index], *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": other[index]}

        return hook

    def keeping(store: dict[tuple[int, int], torch.Tensor], key: tuple[int, int]) -> _Hook:
        def keep(_module: Any, _inputs: Any, out: Any) -> None:
            store[key] = out

        return keep

    def held(was: torch.Tensor) -> _Hook:
        def hook(_module: Any, _inputs: Any, out: torch.Tensor) -> torch.Tensor:
            return was.to(out.dtype).reshape(out.shape)

        return hook

    def changed(*, hold: bool) -> dict[tuple[int, int], torch.Tensor]:
        written: dict[tuple[int, int], torch.Tensor] = {}

        def hooks(stack: ExitStack) -> None:
            for index, layer in enumerate(parts.layers):
                _hook(stack, layers[index], given_again(index), before=True)
                if hold:
                    _hook(stack, modules[layer.attention.module], held(seen.written[(index, 0)]))
                for which, path in enumerate(layer.hooked):
                    _hook(stack, modules[path], keeping(written, (index, which)))

        _run(model, layers, hooks)
        return written

    loose, holding = changed(hold=False), changed(hold=True)
    for index in range(len(layers)):
        attention_was = _last(seen.written[(index, 0)])
        attention_now = _last(loose[(index, 0)])
        size = max(float(attention_was.abs().max()), 1e-6)
        if float((attention_now - attention_was).abs().max()) <= _CLOSE * size:
            return False
        for which in range(1, len(parts.layers[index].hooked)):
            if not _close(_last(holding[(index, which)]), _last(seen.written[(index, which)])):
                return False
    return True


def _check(model: Any, parts: Parts) -> Checked:
    modules = dict(model.named_modules())
    layers = [modules[layer.module] for layer in parts.layers]
    seen = _Seen()
    run = _run(model, layers, _seeing(model, parts, modules, seen))
    chained = all(
        torch.equal(run.given[index + 1], run.handed[index]) for index in range(len(layers) - 1)
    )
    norm = _final_norm(model, modules, run, seen)
    gains = tuple(
        tuple(
            _gain_after(seen.written[(index, which)], seen.consumers, parts.width)
            for which in range(len(layer.hooked))
        )
        for index, layer in enumerate(parts.layers)
    )
    return Checked(
        chained=chained,
        silences=_silences(parts, modules, layers, model),
        projects=_projects(parts, modules, layers, model, gains),
        embeds=_embeds(run, seen),
        reads=_reads(model, modules, run, norm),
        apart=_apart(parts, modules, layers, model, seen),
        final_norm=norm,
        gains=gains,
        routes=_routes(model, parts, layers),
        causal=_causal(layers, model),
    )


def _causal(layers: Sequence[Any], model: Any) -> bool:
    """Whether a later token changes nothing earlier: every layer is given what it was
    given before, but for its last token, and what it hands on at every earlier token must
    stay as it was. A layer of linear attention carries what it read forward in a state,
    and its short convolution reads tokens on either side unless it is padded on one:
    this is where that would show."""
    first = _run(model, layers)
    other = [given.clone() for given in first.given]
    for each in other:
        each[:, -1] = each[:, 0] * 2.0 + 1.0

    def given_again(index: int) -> _Hook:
        def hook(_module: Any, args: Any, kwargs: Any) -> Any:
            if args:
                return (other[index], *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": other[index]}

        return hook

    def hooks(stack: ExitStack) -> None:
        for index, layer in enumerate(layers):
            _hook(stack, layer, given_again(index), before=True)

    again = _run(model, layers, hooks)
    return all(
        _close(now[:, :-1].float(), was[:, :-1].float())
        for now, was in zip(again.handed, first.handed, strict=True)
    )


def _routes(model: Any, parts: Parts, layers: Sequence[Any]) -> bool:
    """Whether each layer's mixture of experts, where it has one, is what it was taken to
    be (`mixture.check`)."""
    mixed = [layer.mixture for layer in parts.layers]
    if all(each is None for each in mixed):
        return True
    shared = [
        None
        if layer.mixture is None or layer.mlp is None
        else oriented(cast(torch.Tensor, model.get_submodule(layer.mlp.module).weight), layer.mlp)
        for layer in parts.layers
    ]

    def run() -> None:
        _run(model, layers)

    return mixtures.check(model, mixed, shared, run)


def check(model: Any, parts: Parts) -> Checked:
    """Checks these parts of a model afresh, by what they do: what `checked_of` keeps."""
    return _check(model, parts)


def _gain_after(
    out: torch.Tensor,
    consumers: Mapping[int, list[tuple[Any, torch.Tensor]]],
    width: int,
) -> torch.Tensor | None:
    """The gain of the norm what a writer writes goes through, or nothing where it goes on
    as it is. A dropout, at rest, changes nothing and is gone through."""
    seen = out
    for _step in range(4):
        taken = [each for each in consumers.get(id(seen), []) if each[1] is seen]
        if not taken:
            return None
        module = taken[0][0]
        if isinstance(module, torch.nn.Dropout | torch.nn.Identity):
            with torch.no_grad():
                seen = cast(torch.Tensor, module(seen))
            if id(seen) not in consumers:
                return None
            continue
        # A norm: what it makes of a long vector of ones is its gain.
        weight = getattr(module, "weight", None)
        if weight is None:
            return None
        ones = torch.full((1, 1, width), 1000.0, device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            return cast(torch.Tensor, module(ones)).reshape(width).float().detach().cpu()
    return None


def along_gain(direction: torch.Tensor, gain: torch.Tensor | None) -> torch.Tensor:
    """The direction a writer must write nothing along, so that the stream gets nothing
    along `direction`: the direction itself, or, where a norm with a gain comes after the
    writer, the direction scaled by the gain, made a unit again."""
    if gain is None:
        return direction
    scaled = direction.float() * gain.to(direction.device).float()
    length = float(cast(torch.Tensor, torch.linalg.vector_norm(scaled)))
    return scaled / length if length > 0 else direction


def oriented(weight: torch.Tensor, projection: Projection) -> torch.Tensor:
    """A projection's weight as `[outputs, inputs]`, whichever way it is stored: a view of
    the same numbers."""
    return weight.T if projection.transposed else weight
