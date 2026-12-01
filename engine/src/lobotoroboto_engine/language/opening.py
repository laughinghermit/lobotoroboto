"""Opening a language model from the store.

The weights are read from safetensors only, by the standard library's own class for the
model's family. Where the library has no class of its own for a model and the model names
code of its own, that code opens it: only where its code files are among the records, which
`hub.fetch` fetches with the model's other files. Every file is first checked,
byte for byte, against the records.

An open model computes on a GPU where this computer has one, and on its processor
otherwise. What is kept of it is the same either way: plain numbers, in the format the
model is stored in.
"""

from __future__ import annotations

import json
import os
import struct
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaForCausalLM,
    Qwen2ForCausalLM,
)
from transformers.utils import logging as library_logging

from lobotoroboto_engine.language import mixture, parts, quantized, tensors, whole
from lobotoroboto_engine.language.families import (
    NO_OWN_CODE,
    family_of,
    layers_of,
    needs_own_code,
    read_config,
)
from lobotoroboto_engine.language.mixture import Piece
from lobotoroboto_engine.language.quantized import Storage
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files

# The two families first measured keep their own classes. Every other family is opened by
# the class the library itself names for its kind, or, where it has none, by the model's own.
_CLASSES: dict[str, Any] = {"llama": LlamaForCausalLM, "qwen2": Qwen2ForCausalLM}
_ANY: Any = AutoModelForCausalLM
_TOKENIZERS: Any = AutoTokenizer

# The engine reports its own progress, as lines. The library's bars stay off.
library_logging.disable_progress_bar()

# The safetensors format: eight bytes that give the length of a JSON header, then the
# header, then the numbers. Its own specification caps the header at 100 MB.
_LARGEST_HEADER = 100 * 1024 * 1024


Attention = Literal["eager", "sdpa"]
"""The library's own names for how attention is computed: its plain one, written out
(`eager`), and PyTorch's fused one (`sdpa`). Nothing named: whichever the library picks."""

# The one the engine turns to by itself where a model its own code opens fails in a way it
# recognises: the library's plain attention (`Ran`).
SAFER: Attention = "eager"


@dataclass(frozen=True)
class Ran:
    """How a model was run: the standard library's version, the number format it computed
    in, and how its attention was computed, by the library's own names. Written down with
    each training, so that its log says exactly what ran."""

    library: str
    precision: str
    attention: str


@dataclass(frozen=True)
class Opened:
    """A model that is open: ready to be asked, with nothing in it able to learn."""

    repo: str
    revision: str
    family: str
    stored_as: str  # the number format of the weights in their file, such as "BF16"
    layers: int
    parameters: int
    longest: int  # the most tokens the model reads at once
    model: Any
    tokenizer: Any
    # The tensors that kept changes gave the model, laid over its own files.
    overlays: tuple[Overlay, ...] = ()
    # Where its numbers are computed: this computer's processor, or a GPU.
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    # Each of the model's own tensors by its name in the model's files, where the two
    # differ. Nothing here: every name is the same in both.
    file_names: Mapping[str, str] | None = None
    # Each of the model's own tensors that its files keep as many, one for each expert,
    # with what the files call each: nothing here where there is none.
    pieces: Mapping[str, tuple[Piece, ...]] | None = None
    # Whether this is the language model of a model that also reads images, opened alone.
    in_whole: bool = False
    # How a model stored quantized keeps its tensors: nothing for one stored plainly.
    storage: Storage | None = None
    # Every tensor of the model's files, by its name there: nothing where it was not read.
    held: frozenset[str] | None = None
    # How some of its weights are stored quantized in a way a change cannot be stored back
    # into (`quantized.NOT_STORED_BACK`): it is then fine-tuned only, on its other weights.
    frozen: str | None = None
    # How it was run (`Ran`). Nothing for a model opened before it was written down.
    ran: Ran | None = None
    # Whether only its own code opens it.
    own_code: bool = False


def device_to_use() -> torch.device:
    """Where an open model computes: on a GPU of NVIDIA's when this computer has one that
    PyTorch can use, and on its processor otherwise. `LOBOTOROBOTO_DEVICE` says otherwise:
    `cpu` leaves a GPU alone, and `cuda` refuses to do without one."""
    said = os.environ.get("LOBOTOROBOTO_DEVICE", "").strip().lower()
    there = torch.cuda.is_available()
    if said == "":
        return torch.device("cuda" if there else "cpu")
    if said == "cpu":
        return torch.device("cpu")
    if said == "cuda":
        if not there:
            raise Refused(
                "LOBOTOROBOTO_DEVICE asks for a GPU, and this computer has none that "
                "PyTorch can use."
            )
        return torch.device("cuda")
    raise Refused(f"LOBOTOROBOTO_DEVICE is `cpu` or `cuda`. It is {said!r}.")


def open_model(
    store: LocalStore,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    *,
    overlays: Sequence[Overlay] = (),
    compute: torch.dtype | None = None,
    device: torch.device | None = None,
    attention: Attention | None = None,
) -> Opened:
    """Opens one revision of a model from the store, as its history has it.

    `files` is what the records say the model is made of. A folder that holds anything
    else, or the same names with other bytes, is refused. `overlays` are the tensors that
    kept changes gave the model: each is laid over the model's own, and each is first
    checked against its name, byte for byte. With no `device` named, it computes where
    `device_to_use` says, in the number format `computes_in` says unless `compute` names
    one. `attention` is the library's own setting of that name; with none
    named, the library picks, and a model its own code opens that fails to load is opened
    once more with the library's plain attention (`SAFER`). How it ran is in `ran`.
    """
    refuse_code(files)
    where = device if device is not None else device_to_use()
    folder = store.originals(repo, revision)
    if not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    if store.is_mounted(repo, revision):
        # A mounted repository holds more than the model. The library is shown the files
        # the records name, and nothing else of it.
        folder = store.view(repo, revision, files)
    else:
        refuse_strangers(folder, files)
    check_files(folder, files)
    said = read_config(folder)
    family = family_of(said)
    own_code = _own_code(said, files)
    headers = _headers(folder, files)
    storage = quantized.storage_of(
        folder, files, said, headers, lambda names: tensors.originals(folder, files, names)
    )
    stored_as = stored_format(folder, files, storage)
    if compute is None:
        compute = computes_in(stored_as, where)

    model, loading, in_whole, whole_opened = _loaded(
        folder, said, family, own_code, compute, attention=attention
    )
    _refuse_unloaded(loading)
    _refuse_still_quantized(model)
    held = list(headers)
    names = parts.file_names(model, held)
    pieces: dict[str, tuple[Piece, ...]] = {}
    if in_whole or whole_opened or mixture.has_experts(model):
        # The library keeps some tensors under other names than the files, or as one where
        # the files hold many, as it does a mixture's experts.
        renamed, pieces = mixture.converted(model, held, names)
        names = {**names, **renamed}
    # A model opens where LoRA attaches to it: whether its structure also lets it be changed
    # directly is judged only when such a change is asked (`parts.py`).
    if not parts.trainable(model, names, held):
        raise Refused(parts.NOTHING_TO_TRAIN)
    _lay_over(model, store, overlays, stored_as, storage, names=names, pieces=pieces)
    if storage is not None and overlays:
        storage = quantized.as_kept(
            storage,
            {overlay.name: overlay.sha256 for overlay in overlays},
            {
                overlay.name: tensors.fetch(store, overlay.sha256)
                for overlay in overlays
                if storage.is_scale(overlay.name) is not None
            },
        )
    try:
        model.to(where)
    except torch.OutOfMemoryError as error:
        raise Refused(
            f"{repo} needs more memory than this GPU has. A larger GPU can open it."
        ) from error
    model.eval()
    model.requires_grad_(False)
    tokenizer = _tokenizer_of(folder, own_code=own_code)
    longest = _longest(model, tokenizer)
    return Opened(
        repo=repo,
        revision=revision,
        family=family,
        stored_as=stored_as,
        layers=_layers(model, said),
        parameters=sum(int(tensor.numel()) for tensor in model.parameters()),
        longest=longest,
        model=model,
        tokenizer=tokenizer,
        overlays=tuple(overlays),
        device=where,
        file_names=(
            None if not pieces and all(own == there for own, there in names.items()) else names
        ),
        pieces=pieces or None,
        in_whole=in_whole,
        storage=storage,
        held=frozenset(held),
        frozen=quantized.not_stored_back(said),
        ran=ran_of(model, compute),
        own_code=own_code,
    )


def computes_in(stored_as: str, where: torch.device) -> torch.dtype:
    """The number format a model computes in: on a GPU, exactly the half precision it is
    stored in (bfloat16 where the GPU computes in it itself, from NVIDIA's Ampere on;
    float16), so that what is computed is what is stored; everywhere else, 32 bits."""
    if where.type != "cuda":
        return torch.float32
    if stored_as == "BF16" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    if stored_as == "F16":
        return torch.float16
    return torch.float32


def ran_of(model: Any, compute: torch.dtype) -> Ran:
    """How an open model runs, as the library itself says it."""
    how = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return Ran(
        library=f"transformers {transformers.__version__}",
        precision=str(compute).removeprefix("torch."),
        attention=how if isinstance(how, str) and how else "the library's own",
    )


def _loaded(
    folder: Path,
    said: Mapping[str, object],
    family: str,
    own_code: bool,
    compute: torch.dtype,
    *,
    attention: Attention | None = None,
) -> tuple[Any, Any, bool, bool]:
    """The model as the library opens it, what it says of the loading, and whether it is the
    language model of a model that also reads images opened alone, or such a model opened
    whole. A model its own code opens is opened whole by that code, whatever else it reads.
    `attention`, where it is named, is the library's own setting of that name."""
    quantization = quantized.loading(said)
    if (
        not own_code
        and attention is not None
        and (whole.opened_whole(said) or whole.text_kind(said) is not None)
    ):
        raise Refused(NO_ATTENTION_HERE)
    if not own_code and whole.opened_whole(said):
        # A model that also reads images whose language model the library cannot open
        # alone: the whole model, by the library's own class for it, fine-tuned on text.
        model, loading = whole.load_whole(folder, compute, quantization)
        return model, loading, False, True
    if not own_code and whole.text_kind(said) is not None:
        # A model that also reads images: its language model alone, and nothing else of it;
        # or, where the library cannot read that alone out of its files, the whole model.
        try:
            model, loading = whole.load(folder, whole.inside(folder), compute, quantization)
            whole.refuse_unread(loading)
        except Refused:
            if not whole.reads_whole(said):
                raise
            model, loading = whole.load_whole(folder, compute, quantization)
            return model, loading, False, True
        return model, loading, True, False
    loader = _ANY if own_code else _CLASSES.get(family, _ANY)

    def load(how: Attention | None) -> tuple[Any, Any]:
        return loader.from_pretrained(
            folder,
            # Said every time: left unsaid, the library may stop to ask. True only for a
            # model only its own code opens, as the rules of use the person agreed to say.
            trust_remote_code=own_code,
            use_safetensors=True,
            local_files_only=True,
            dtype=compute,
            output_loading_info=True,
            # A model stored quantized is unpacked into plain numbers as it opens.
            quantization_config=quantization,
            # The library's own setting, where one is named; its own choice otherwise.
            **({} if how is None else {"attn_implementation": how}),
        )

    if not own_code or attention is not None:
        model, loading = load(attention)
        return model, loading, False, False
    try:
        model, loading = load(None)
    except (Refused, torch.OutOfMemoryError):
        raise
    except Exception:
        # A model its own code opens that fails to load is opened once more, by itself, with
        # the library's plain attention. What its code said is not repeated: it is text
        # from outside.
        try:
            model, loading = load(SAFER)
        except (Refused, torch.OutOfMemoryError):
            raise
        except Exception as error:
            raise Refused(OWN_CODE_FAILED) from error
    return model, loading, False, False


# What is said where a model's own code fails to open it, with the library's own choice of
# attention and with its plain one.
OWN_CODE_FAILED = (
    "This model's own code failed to open it, with the library's own attention and with its "
    "plain one (`eager`), so it is not opened."
)

# What is said where an attention is named for a model whose language model is opened out
# of a model that also reads images, or opened whole: it is set only on a model opened by
# its own class or its own code.
NO_ATTENTION_HERE = (
    "An attention is named only for a model opened by its own class or its own code, and "
    "this one also reads images: train it without `attention`."
)


# The most tokens the engine reads at once into a model that names no limit of its own.
MOST_TOKENS = 4096
# What the library's tokenizers say when their files name no limit.
_NO_LIMIT = 10**12


def _longest(model: Any, tokenizer: Any) -> int:
    """The most tokens a model reads at once, as its configuration says it, or its
    tokenizer. A model that mixes its tokens by a state (Mamba, xLSTM) may name no limit,
    for it has none: the engine then reads at most `MOST_TOKENS` into it at once."""
    for longest in (
        getattr(model.config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(longest, int) and 1 <= longest < _NO_LIMIT:
            return longest
    return MOST_TOKENS


def _layers(model: Any, said: Mapping[str, object]) -> int:
    """How many layers the open model says it has, or its configuration where the library's
    own leaves it unsaid. Nothing is guessed."""
    count = getattr(model.config, "num_hidden_layers", None)
    if isinstance(count, int) and count > 0:
        return count
    found = layers_of(said)
    if found is None:
        raise Refused("This model does not say how many layers it has.")
    return found


def own_tensors(
    model: Any,
    names: Mapping[str, str] | None,
    pieces: Mapping[str, tuple[Piece, ...]] | None = None,
) -> dict[str, torch.Tensor]:
    """A model's own tensors, each by its name in the model's files. A tensor the files
    keep as many is handed on as its pieces, each a view of it under its own name."""
    found = cast(dict[str, torch.Tensor], dict(model.named_parameters()))
    if names is None and not pieces:
        return found
    named = {
        (name if names is None else names.get(name, name)): tensor
        for name, tensor in found.items()
        if not pieces or name not in pieces
    }
    if pieces:
        named.update(mixture.views(model, pieces))
    return named


def _headers(folder: Path, files: Sequence[FileRecord]) -> dict[str, dict[str, object]]:
    """Each tensor of the model's files, by its name, with its format and shape."""
    return {
        name: entry
        for record in files
        if record.path.endswith(".safetensors")
        for name, entry in read_header(folder / record.path).items()
    }


def _refuse_unloaded(loading: Any) -> None:
    """Refuses a model the library opened with tensors its files did not give it: those
    would hold made-up numbers, and the model would answer nonsense."""
    said = cast(dict[str, Any], loading) if isinstance(loading, dict) else {}
    missing = sorted(str(name) for name in cast(list[object], said.get("missing_keys") or []))
    mismatched = cast(list[object], said.get("mismatched_keys") or [])
    if missing:
        raise Refused(
            f"This model's files do not hold {len(missing)} of the tensors its kind has, "
            f"such as {missing[0]}: opened, it would answer with made-up numbers."
        )
    if mismatched:
        raise Refused(
            "Some tensors in this model's files do not have the shape its kind has, so it "
            "is not opened."
        )


def _refuse_still_quantized(model: Any) -> None:
    """Refuses a model the library left with weights still in fp8 after unpacking the rest,
    as it leaves a table it would not unpack: the engine computes on plain numbers only."""
    for name, tensor in cast(dict[str, torch.Tensor], dict(model.named_parameters())).items():
        if tensor.dtype.itemsize == 1 and tensor.dtype.is_floating_point:
            raise Refused(
                f"The library opens this model with {name} still in fp8, so LobotoRoboto "
                "cannot compute on it as plain numbers. It is not opened."
            )


def _lay_over(
    model: Any,
    store: LocalStore,
    overlays: Sequence[Overlay],
    stored_as: str,
    storage: Storage | None,
    *,
    names: Mapping[str, str] | None = None,
    pieces: Mapping[str, tuple[Piece, ...]] | None = None,
) -> None:
    """Puts each changed tensor in the place of the model's own."""
    own = own_tensors(model, names, pieces)
    seen: set[str] = set()
    for overlay in overlays:
        if overlay.name in seen:
            raise Refused(
                f"The records name a changed tensor the model does not have: {overlay.name}."
            )
        seen.add(overlay.name)
    fetched = {overlay.name: tensors.fetch(store, overlay.sha256) for overlay in overlays}
    for name, changed in read_over(store, fetched, stored_as, storage).items():
        target = own.get(name)
        if target is None:
            raise Refused(f"The records name a changed tensor the model does not have: {name}.")
        if tuple(changed.shape) != tuple(target.shape):
            raise Refused(f"A changed tensor does not have the shape of {name}.")
        with torch.no_grad():
            target.copy_(changed.to(target.dtype))


def read_over(
    store: LocalStore,
    fetched: Mapping[str, torch.Tensor],
    stored_as: str,
    storage: Storage | None,
) -> dict[str, torch.Tensor]:
    """What the model reads, tensor by tensor, with these tensors of its files in the place
    of what it has now: each one as it is, or, for a model stored quantized, each weight
    read from its numbers and scales, either of them new or as the model has it. Each is
    checked against the format the model keeps it in."""
    if storage is not None:

        def now(name: str) -> torch.Tensor:
            held = storage.numbers.get(name)
            if held is not None:
                return tensors.fetch(store, held)
            return tensors.original(storage.folder, storage.files, name)

        return quantized.laid(storage, fetched, now)
    if any(tensors.name_of_format(each.dtype) != stored_as for each in fetched.values()):
        raise Refused(f"A changed tensor is not stored in the model's own format, {stored_as}.")
    return dict(fetched)


def rounded(opened: Opened, name: str, values: torch.Tensor) -> torch.Tensor:
    """A tensor's new numbers as the model would read them once kept: rounded to the format
    the model is stored in, or for a weight stored quantized, stored so and read back. What
    is measured of a change is always this."""
    if opened.storage is not None:
        return quantized.rounded(opened.storage, name, values)
    return values.detach().to(tensors.format_named(opened.stored_as))


def kept(store: LocalStore, opened: Opened, name: str, values: torch.Tensor) -> list[Changed]:
    """Keeps a changed tensor in the store, as `rounded` gave it: the tensors of the files it
    makes, each under its name. A weight stored quantized makes its numbers, and its scales
    where they changed."""
    made = (
        quantized.to_keep(opened.storage, name, values)
        if opened.storage is not None
        else [(name, values)]
    )
    return [
        Changed(
            name=each,
            after=tensors.keep(store, tensor),
            dtype=tensors.name_of_format(tensor.dtype),
            shape=tuple(int(side) for side in tensor.shape),
        )
        for each, tensor in made
    ]


def read_header(path: Path) -> dict[str, dict[str, object]]:
    """The header of a safetensors file: each tensor's number format and shape, read
    without reading the numbers themselves."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        if not 0 < length <= _LARGEST_HEADER:
            raise Refused(f"{path.name} is not a safetensors file.")
        try:
            loaded: object = json.loads(file.read(length))
        except ValueError as error:
            raise Refused(f"{path.name} is not a safetensors file.") from error
    if not isinstance(loaded, dict):
        raise Refused(f"{path.name} is not a safetensors file.")
    header = cast(dict[str, dict[str, object]], loaded)
    header.pop("__metadata__", None)
    return header


def stored_format(folder: Path, files: Sequence[FileRecord], storage: Storage | None = None) -> str:
    """The number format a model's weights are stored in. It is the format a changed tensor
    is stored in too, so that what is checked is what is kept. For a model stored
    quantized, it is the format of the tensors that are not."""
    formats: Counter[str] = Counter()
    for record in files:
        if record.path.endswith(".safetensors"):
            for name, entry in read_header(folder / record.path).items():
                if storage is not None and (
                    name in storage.scales
                    or storage.is_scale(name) is not None
                    # The scales of an expert packed in four bits (`quantized.four_bit_experts`).
                    or str(storage.formats.get(name.removesuffix("_scale_inv"))).startswith("I")
                ):
                    continue
                kind = str(entry.get("dtype"))
                # Whole numbers are not weights the model computes with: mxfp4's packed
                # blocks and their scales are kept as bytes.
                if kind.startswith(("U", "I", "BOOL")):
                    continue
                formats[kind] += 1
    if not formats:
        raise Refused("This model has no safetensors weights in its folder.")
    return formats.most_common(1)[0][0]


def _tokenizer_of(folder: Path, *, own_code: bool = False) -> Any:
    """The model's tokenizer, by the library's own class for it, or by the model's own code
    for a model that code opens. One that only code of the model's own could build, of a
    model the library opens itself, is refused: no code of that model was fetched."""
    try:
        return _TOKENIZERS.from_pretrained(
            folder, local_files_only=True, trust_remote_code=own_code
        )
    except ValueError as error:
        if "trust_remote_code" in str(error):
            raise Refused(
                "This model's tokenizer needs code from its own repository, and the model "
                "itself does not: LobotoRoboto runs a model's own code only where the "
                "model needs it to open."
            ) from error
        raise


def names_code(files: Sequence[FileRecord]) -> bool:
    """Whether the records name a file of the model's own code."""
    return any(record.path.endswith(".py") for record in files)


def _own_code(said: Mapping[str, object], files: Sequence[FileRecord]) -> bool:
    """Whether the model is opened by its own code: where only that code opens it, and its
    code files are among the records. A model only its own code opens, with none of it in
    the records, is refused; records that name code of a
    model the library opens itself are refused as code that is not needed."""
    needed = needs_own_code(said)
    named = names_code(files)
    if needed and not named:
        raise Refused(NO_OWN_CODE)
    if named and not needed:
        raise Refused(
            "The records name a file of code, and the standard library opens this model "
            "with a class of its own: a model's own code is run only where it needs it."
        )
    return needed


def refuse_code(files: Sequence[FileRecord]) -> None:
    """Refuses records that name compiled code: nothing compiled is ever put where the
    library could read it. A model's own code is in Python only (`_own_code`)."""
    for record in files:
        if record.path.endswith((".pyc", ".so")):
            raise Refused(
                f"The records name {record.path}, compiled code. LobotoRoboto never opens "
                "compiled code from a model's repository."
            )


def refuse_strangers(folder: Path, files: Sequence[FileRecord]) -> None:
    """Refuses a folder that holds a file the records do not name.

    What the library might read is then exactly what was checked. Names that start with a
    dot are the fetching library's own notes, and are never read as part of a model.
    """
    known = {record.path for record in files}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts) or path.is_dir():
            continue
        if relative.as_posix() not in known:
            raise Refused(
                f"The model's folder holds {relative.as_posix()}, which the records do not "
                "name. Nothing that was not checked is opened."
            )
