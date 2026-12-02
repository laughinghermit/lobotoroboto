"""Fine-tuning any model with LoRA, by a recipe: the one path every training takes.

The engine knows no kind of model here. A recipe, a small Python module the person's agent
writes or copies from the examples that ship with the skills (`skills/train/recipes/`),
says how a model is opened, how its data is fed to it, and how it is scored. The engine
keeps everything else, the same for every kind of model:

- the model's files are checked against the records before the recipe sees their folder;
- the module the recipe trains is mapped, weight by weight, to the tensors of the model's
  own files, the history's changed tensors are laid over it, and it is frozen;
- the adapter (LoRA: `A` and `B` beside each linear layer the recipe names, or every one)
  is the engine's own: its first numbers, its hooks, its optimizer, its keeping by sha256;
- the last eighth of the rows is held back, and measured before and after with fixed
  seeds; the adapter is merged into the stored number format and staged; what is staged is
  checked to come from the files and the adapter alone, so a recipe never writes numbers
  of its own into a tensor that is kept.

A recipe defines two functions, and any of the others it needs:

    open(model) -> object                  required: the model, opened from `model.folder`
    loss(opened, batch, seed) -> Tensor    required: the training's objective, one number
    trainable(opened) -> Module            the module LoRA attaches to (default: `opened`,
                                           or the largest module it holds)
    targets(opened) -> list | "all-linear" where LoRA attaches (default: every linear layer)
    rows(opened, data) -> list             the data set's rows, as the recipe reads them
    split(rows) -> (train, held_back)      default: the last eighth held back, at least two
    batch(train, step) -> batch            default: four rows, in version 1's order
    measure(opened, rows) -> float         the held-back score (default: the mean loss)
    show(opened, inputs) -> [{output}]     one output for each input, in order: an input is
                                           a row as `rows` reads it, or a test's text
    step(opened, batch, seed) -> float     a whole step of its own, gradients and all
    describe(opened, data) -> dict         what `look` says of the data
    alpha(rank) -> int                     LoRA's alpha (default: twice the rank)

Its text is kept with the training and its sha256 in the commit. It runs in the person's
own GPU job. On a laptop, only the examples that ship with LobotoRoboto run, byte for byte
(`SHIPPED`), and those that shipped before (`EARLIER`), by which commits that stand were made:
a laptop is someone's own computer.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import re
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import torch

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.language import data as data_sets
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.data import DataFile
from lobotoroboto_engine.language.opening import (
    Opened,
    Ran,
    kept,
    read_header,
    read_over,
    rounded,
)
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.language.training import (
    BATCH,
    FEWEST_ROWS,
    Adam,
    Finished,
    ForgetStepped,
    Forgotten,
    LookedData,
    NotANumber,
    Place,
    Start,
    Stepped,
    adapted,
    adapter_of,
    alpha_of,
    batch_at,
    keep_adapter,
    keep_for_peft,
    keep_optimizer,
    merged,
    new_adapter,
    optimizer_of,
    parameters_of,
    targets_of,
    too_many,
)
from lobotoroboto_engine.language.training import places_of as training_places_of
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.shipped import EARLIER, SHIPPED
from lobotoroboto_engine.staged import staged_over
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

# The most bytes a recipe's text may have: a transport limit, generous.
LONGEST = 1_000_000
# The seed of the held-back rows' default measure: row `i` is scored with `HELD_SEED + i`.
HELD_SEED = 1_000_000
# What is said where a recipe that is not one of the shipped examples is sent to a laptop.
ONLY_IN_A_JOB = (
    "This recipe is not one of the examples that ship with LobotoRoboto, so it runs only in "
    "your own GPU job, never on this computer."
)
NOTHING_LINEAR = "The module the recipe trains has no linear layer whose weight is in the files."


# ---------------------------------------------------------------------------------------
# A recipe


class RecipeFailed(Refused):
    """A recipe that failed: its plain error and where, for the agent to fix and try again.
    Nothing was kept."""


@dataclass(frozen=True)
class Recipe:
    """A recipe, loaded: its text, its sha256 and its module."""

    text: str
    sha256: str
    module: ModuleType

    @property
    def shipped(self) -> str | None:
        """The name of the shipped example it is, byte for byte, or nothing."""
        return next((name for name, sha in SHIPPED.items() if sha == self.sha256), None)

    def has(self, name: str) -> bool:
        return callable(getattr(self.module, name, None))

    def call(self, name: str, *args: Any) -> Any:
        """Calls one of the recipe's functions. What fails in it is said plainly, with the
        last lines of where it failed. A refusal or a stop of the engine's passes as it is."""
        function = getattr(self.module, name)
        try:
            return function(*args)
        except (Refused, torch.OutOfMemoryError):
            raise
        except Exception as error:
            if type(error).__name__ == "Stopped":
                raise
            raise RecipeFailed(failed_in(name, error)) from error


def failed_in(name: str, error: BaseException) -> str:
    """A recipe's error in plain words, with the last lines of where it happened."""
    lines = traceback.format_exception(type(error), error, error.__traceback__)
    tail = "".join(lines[-4:]).strip()
    return f"The recipe failed in `{name}`: {type(error).__name__}: {error}\n{tail[-2000:]}"


def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shipped_once(sha: str) -> bool:
    """Whether a recipe is one of the examples that ship, or that shipped before, byte for
    byte: a commit keeps the recipe it was trained by, and its tests run again by it."""
    return sha in SHIPPED.values() or any(sha in each for each in EARLIER.values())


_LOADED: dict[str, Recipe] = {}


def load(store: LocalStore, text: str, *, any_recipe: bool) -> Recipe:
    """A recipe from its text: refused on a laptop unless it is a shipped example, byte for
    byte; kept in the store under its sha256 and imported from there, once."""
    if len(text.encode("utf-8")) > LONGEST:
        raise Refused(f"A recipe is at most {LONGEST:,} bytes.")
    sha = sha256_of_text(text)
    if not any_recipe and not shipped_once(sha):
        raise Refused(ONLY_IN_A_JOB)
    found = _LOADED.get(sha)
    if found is not None:
        return found
    path = store.root / "recipes" / f"{sha}.py"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    name = f"lobotoroboto_recipe_{sha[:16]}"
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError("it is not a Python module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    except Exception as error:
        sys.modules.pop(name, None)
        raise RecipeFailed(failed_in("loading", error)) from error
    for needed in ("open", "loss"):
        if not callable(getattr(module, needed, None)):
            raise RecipeFailed(f"The recipe defines no `{needed}`: it needs `open` and `loss`.")
    recipe = Recipe(text, sha, module)
    _LOADED[sha] = recipe
    return recipe


# ---------------------------------------------------------------------------------------
# What a recipe is handed


@dataclass(frozen=True)
class Model:
    """The model a recipe opens: its folder, checked against the records, and how to open
    it. `store`, `files` and `overlays` are for a recipe that opens it with the engine's own
    opener; any other recipe opens it from `folder`, and the engine lays the history's
    changed tensors over what it trains."""

    folder: Path
    repo: str
    revision: str
    store: LocalStore
    files: tuple[FileRecord, ...]
    overlays: tuple[Overlay, ...]
    # "auto" where the job has several GPUs: accelerate's own spreading of the model.
    device_map: str | None
    device: torch.device
    settings: Mapping[str, object] = field(default_factory=dict[str, object])


@dataclass(frozen=True)
class Data:
    """The data a recipe is fed: one file of a data set, fetched into the store, and the
    columns named."""

    store: LocalStore
    file: DataFile
    path: Path
    column: str | None
    image: str | None = None

    def texts(self, name: str | None = None) -> tuple[str, list[str]]:
        """The rows of one column that hold text, and the column's name: the one named, or
        the plan's, or else `text` where the file has it, or its first column of text."""
        read = data_sets.read_column(self.path, self.file.file, name or self.column)
        return read.name, list(read.texts)

    def column_values(self, name: str | None = None) -> list[object]:
        """One column's values, as they are (a .parquet or .jsonl file)."""
        import pyarrow.parquet  # noqa: PLC0415

        wanted = name or self.column
        if wanted is None:
            raise Refused("Name the column to read.")
        if self.file.file.endswith(".parquet"):
            reader: Any = pyarrow.parquet
            table: Any = reader.read_table(self.path, columns=[wanted])
            return cast(list[object], table.column(wanted).to_pylist())
        import json  # noqa: PLC0415

        rows = [json.loads(line) for line in self.path.read_text("utf-8").splitlines() if line]
        return [cast(dict[str, object], row).get(wanted) for row in rows]

    def fetched(self, path: str) -> bytes | None:
        """The bytes of one file of the same data set, at the same revision, by its path in it
        (a picture or a clip a row names): fetched once into the store and checked against
        what the Hub records for it, as the data file is. Nothing where the data set has no
        such file."""
        found = self._listed.get(path)
        if found is None:
            return None
        return data_sets.fetched(self.store, self.file.repo, self.file.revision, found).read_bytes()

    @functools.cached_property
    def _listed(self) -> dict[str, Any]:
        """What the Hub lists of the data set at its revision: asked once, when a row first
        names a file."""
        listing = data_sets.listing(self.file.repo, self.file.revision)
        if listing.why_not is not None:
            raise Refused(listing.why_not)
        return {file.path: file for file in listing.files}


# ---------------------------------------------------------------------------------------
# What is trained: the module, mapped to the files


@dataclass(frozen=True)
class Target:
    """What a training changes: the module, as the engine reads it against the files, the
    places LoRA sits on, and its alpha."""

    opened: Opened
    places: tuple[Place, ...]
    alpha: int
    # The model as the call names it: its files, and the history's changed tensors. What is
    # merged starts from exactly these (`from_the_files`).
    model: Model | None = None


def _largest_module(opened: object) -> torch.nn.Module:
    if isinstance(opened, torch.nn.Module):
        return opened
    held: list[object] = []
    if is_dataclass(opened):
        held = [getattr(opened, each.name) for each in fields(opened)]
    else:
        held = list(vars(opened).values()) if hasattr(opened, "__dict__") else []
    found = [each for each in held if isinstance(each, torch.nn.Module)]
    found += [each.model for each in held if isinstance(each, Opened)]
    if not found:
        raise Refused("The recipe's `open` gave nothing to train: define `trainable`.")
    return max(found, key=lambda each: sum(p.numel() for p in each.parameters()))


def _engine_opened(opened: object, module: object) -> Opened | None:
    """The engine's own view of the module, where the recipe opened it with the engine's
    own opener: it is checked and laid over already."""
    if isinstance(module, Opened):
        return module
    candidates: list[object] = [opened]
    if is_dataclass(opened):
        candidates += [getattr(opened, each.name) for each in fields(opened)]
    return next((c for c in candidates if isinstance(c, Opened) and c.model is module), None)


def _weight_files(folder: Path, files: Sequence[FileRecord]) -> list[FileRecord]:
    from lobotoroboto_engine.image.pipeline import addressed  # noqa: PLC0415

    return [record for record in addressed(folder, files) if record.path.endswith(".safetensors")]


def _common_tail(one: list[str], other: list[str]) -> int:
    count = 0
    while count < min(len(one), len(other)) and one[-1 - count] == other[-1 - count]:
        count += 1
    return count


def _shape_in(entry: Mapping[str, object]) -> tuple[int, ...]:
    return tuple(int(side) for side in cast(list[int], entry.get("shape", [])))


def _as_the_library_writes(module: torch.nn.Module) -> dict[str, str]:
    """Each of the module's parameters by the name transformers itself would write it under
    in a model's files: the renaming it did as it opened them, taken back, as its own
    `save_pretrained` takes it back. Only names a tensor keeps whole are given; a tensor the
    library makes of several (or several of one) is left out, and nothing is read or copied
    (each tensor stands in by its shape alone). Empty for a module transformers did not
    make, or where it cannot say."""
    try:
        from transformers import PreTrainedModel  # noqa: PLC0415
        from transformers.core_model_loading import revert_weight_conversion  # noqa: PLC0415
    except ImportError:
        return {}
    if not isinstance(module, PreTrainedModel):
        return {}
    shapes = {
        name: torch.empty(tuple(parameter.shape), device="meta")
        for name, parameter in module.named_parameters()
    }
    own = {id(tensor): name for name, tensor in shapes.items()}
    try:
        written = cast(dict[str, torch.Tensor], revert_weight_conversion(module, dict(shapes)))
    except Exception:
        return {}
    return {own[id(tensor)]: name for name, tensor in written.items() if id(tensor) in own}


def _names_in_files(
    module: torch.nn.Module, headers: Mapping[str, Mapping[str, object]]
) -> dict[str, str]:
    """Each of the module's parameters by the name of its tensor in the files, of the same
    shape: the name the library itself writes it under where it says one (or its own name,
    where the files hold that); else the one whose name ends the most like its own, where
    only one does among the names not already told."""
    parameters = dict(module.named_parameters())
    found: dict[str, str] = {}
    exact = _as_the_library_writes(module)
    for name, parameter in parameters.items():
        for other in (exact.get(name), name):
            entry = headers.get(other) if other is not None else None
            if entry is not None and _shape_in(entry) == tuple(parameter.shape):
                found[name] = cast(str, other)
                break
    told = set(found.values())
    by_shape: dict[tuple[int, ...], list[str]] = {}
    for name, entry in headers.items():
        if name not in told:
            by_shape.setdefault(_shape_in(entry), []).append(name)
    for name, parameter in parameters.items():
        if name in found:
            continue
        own = name.split(".")
        scored = [
            (_common_tail(own, other.split(".")), other)
            for other in by_shape.get(tuple(parameter.shape), [])
        ]
        scored = [each for each in scored if each[0] >= min(2, len(own))]
        if not scored:
            continue
        best = max(score for score, _ in scored)
        named = [other for score, other in scored if score == best]
        if len(named) == 1:
            found[name] = named[0]
    return found


def adopt(module: torch.nn.Module, model: Model) -> Opened:
    """The engine's own view of a module a recipe opened: each parameter by its tensor's name
    in the model's files, the history's changed tensors laid over it, frozen."""
    weights = _weight_files(model.folder, model.files)
    headers: dict[str, dict[str, object]] = {}
    for record in weights:
        headers.update(read_header(model.folder / record.path))
    if not headers:
        raise Refused("This model has no safetensors weights in its folder.")
    names = _names_in_files(module, headers)
    to_parameter = {file_name: own for own, file_name in names.items()}
    own = dict(module.named_parameters())
    for overlay in model.overlays:
        if overlay.name not in to_parameter:
            raise Refused(
                f"The records name a changed tensor the recipe's module does not have: "
                f"{overlay.name}."
            )
    formats = {str(entry.get("dtype")) for entry in headers.values()}
    stored_as = max(
        formats, key=lambda each: sum(str(e.get("dtype")) == each for e in headers.values())
    )
    fetched = {each.name: tensors.fetch(model.store, each.sha256) for each in model.overlays}
    for name, changed in read_over(model.store, fetched, stored_as, None).items():
        target = own[to_parameter[name]]
        if tuple(changed.shape) != tuple(target.shape):
            raise Refused(f"A changed tensor does not have the shape of {name}.")
        with torch.no_grad():
            target.copy_(changed.to(target.dtype))
    module.requires_grad_(False)
    module.eval()
    first = next(module.parameters(), None)
    return Opened(
        repo=model.repo,
        revision=model.revision,
        family="recipe",
        stored_as=stored_as,
        layers=0,
        parameters=sum(int(p.numel()) for p in module.parameters()),
        longest=0,
        model=module,
        tokenizer=None,
        overlays=model.overlays,
        device=first.device if first is not None else model.device,
        file_names=names,
        held=frozenset(headers),
        ran=Ran(
            library="the recipe's own",
            precision=str(first.dtype if first is not None else ""),
            attention="the recipe's own",
        ),
    )


def _place(opened: Opened, path: str) -> Place | None:
    module: Any = opened.model.get_submodule(path)
    weight: Any = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        return None
    transposed = type(module).__name__ == "Conv1D"
    inputs, outputs = (
        (weight.shape[0], weight.shape[1]) if transposed else (weight.shape[1], weight.shape[0])
    )
    parameter = f"{path}.weight" if path else "weight"
    names = opened.file_names or {}
    file_name = names.get(parameter, parameter)
    if opened.held is not None and file_name not in opened.held:
        return None
    number = re.search(r"\.(\d+)\.", f".{path}.")
    return Place(
        layer=-1 if number is None else int(number.group(1)),
        which=path.rsplit(".", 1)[-1],
        inputs=int(inputs),
        outputs=int(outputs),
        path=path,
        weight=file_name,
        transposed=transposed,
    )


def _every_linear(opened: Opened) -> list[Place]:
    """Every linear layer whose weight is in the files, as PEFT's "all-linear" finds them:
    the model's output layer left out."""
    model: Any = opened.model
    output: Any = None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            output = getter()
        except Exception:
            output = None
    places: list[Place] = []
    for path, module in model.named_modules():
        if module is output or not (
            isinstance(module, torch.nn.Linear) or type(module).__name__ == "Conv1D"
        ):
            continue
        place = _place(opened, path)
        if place is not None:
            places.append(place)
    return places


def view_of(recipe: Recipe, opened: object, model: Model) -> Opened:
    """The engine's own view of the module a recipe trains, against the model's files: each
    parameter by its tensor's name there, the history laid over. Staged tensors are laid
    over it for a test's `after`, and a merge reads it."""
    module = (
        recipe.call("trainable", opened) if recipe.has("trainable") else _largest_module(opened)
    )
    engine = _engine_opened(opened, module)
    if engine is None:
        if not isinstance(module, torch.nn.Module):
            raise Refused("The recipe's `trainable` gave no module.")
        engine = adopt(module, model)
    return engine


def target_of(recipe: Recipe, opened: object, model: Model, rank: int) -> Target:
    """What the recipe trains, as the engine reads it against the files."""
    engine = view_of(recipe, opened, model)
    said = recipe.call("targets", opened) if recipe.has("targets") else "all-linear"
    if said == "all-linear":
        places = _every_linear(engine)
    else:
        places = []
        for each in cast(Sequence[object], said):
            if isinstance(each, Place):
                places.append(each)
                continue
            place = _place(engine, str(each))
            if place is None:
                raise Refused(
                    f"The recipe names {each} to train, and it is not a linear layer whose "
                    "weight is in the files."
                )
            places.append(place)
    if not places:
        raise Refused(NOTHING_LINEAR)
    alpha = int(recipe.call("alpha", rank)) if recipe.has("alpha") else alpha_of(rank)
    return Target(engine, tuple(places), alpha, model=model)


WROTE_INTO = (
    "A weight the adapter sits on is not what the model's files and its history make it: "
    "the recipe wrote numbers into the model ({name}). Nothing was kept."
)


def from_the_files(target: Target) -> None:
    """Refuses a merge where a weight the adapter sits on is not, number for number, what
    the model's own files and the history's changed tensors make it: something wrote into
    it (in `open`, in a step, anywhere), and what is kept comes from them and the adapter
    alone. A weight stored quantized is read through its scales by the engine's own opener,
    and is not compared here."""
    from lobotoroboto_engine.language.inside import tensors_of  # noqa: PLC0415

    model, engine = target.model, target.opened
    if model is None or engine.storage is not None:
        return
    own = tensors_of(engine)
    changed = {each.name: each.sha256 for each in model.overlays}
    for place in target.places:
        now = own.get(place.tensor)
        if now is None:
            continue
        named = changed.get(place.tensor)
        was = (
            tensors.fetch(model.store, named)
            if named is not None
            else tensors.original(model.folder, model.files, place.tensor)
        )
        held = now.detach()
        if tuple(was.shape) != tuple(held.shape) or not torch.equal(
            was.to(held.device, held.dtype), held
        ):
            raise Refused(WROTE_INTO.format(name=place.tensor))


# ---------------------------------------------------------------------------------------
# Rows


def rows_of(recipe: Recipe, opened: object, data: Data) -> list[Any]:
    if recipe.has("rows"):
        return list(recipe.call("rows", opened, data))
    return [each for each in data.column_values() if each is not None]


def split(recipe: Recipe, rows: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    if recipe.has("split"):
        train, held = recipe.call("split", rows)
        return list(train), list(held)
    if len(rows) < FEWEST_ROWS:
        raise Refused(
            f"The data makes only {len(rows)} rows for this recipe, and a training needs at "
            f"least {FEWEST_ROWS}: choose more data."
        )
    held = max(len(rows) // 8, 2)
    return list(rows[: len(rows) - held]), list(rows[len(rows) - held :])


def batch_of(recipe: Recipe, train: Sequence[Any], step: int) -> Any:
    if recipe.has("batch"):
        return recipe.call("batch", train, step)
    at = batch_at(step, train)
    return list(train[at : at + BATCH])


def measure(recipe: Recipe, opened: object, rows: Sequence[Any], telling: Telling) -> float:
    """The held-back score of the model as it is now: lower is better. One that is not a
    number is said plainly: nothing measured by it could be compared."""
    telling.go_on()
    with torch.no_grad():
        if recipe.has("measure"):
            found = float(recipe.call("measure", opened, rows))
        else:
            total = 0.0
            for index, row in enumerate(rows):
                telling.go_on()
                total += float(recipe.call("loss", opened, [row], HELD_SEED + index))
            found = total / len(rows)
    if not math.isfinite(found):
        raise RecipeFailed(
            f"The recipe's measure of the rows held back is not a number ({found}): check "
            "`measure`, or `loss` where it has no `measure`. Nothing was kept."
        )
    return found


# What `show` hands on: a few examples, a text cut short, a picture small (a JPEG in base64),
# a sound short (a clip of one of the types below, in base64).
SHOWN = 3
SHOWN_TEXT = 2_000
SHOWN_PICTURE = 400_000
SHOWN_CLIP = 600_000
CLIP_TYPES = ("audio/wav", "audio/x-wav", "audio/flac", "audio/mpeg", "audio/ogg")
# The most inputs asked at once: a change's own tests and every standing test of the model.
MOST_ASKED = 240
# What is said where the recipe's `show` failed on a must-refuse test's input: what it said
# may hold a model's answer to a harmful request, so nothing of it is passed on.
QUIET_FAILED = (
    "The recipe's `show` failed on the input of a test that must refuse. What it said is not "
    "passed on: try the recipe's `show` on a harmless input of the same kind."
)
NO_SHOW = "The recipe defines no `show`: a test's input is run through it, so it needs one."


def _outputs(said: object, count: int) -> list[dict[str, object]]:
    """What `show` gave, checked: one mapping with an `output` for each input, in order, a
    text cut short, a picture no larger than a small JPEG, a sound no longer than a short clip
    (`"audio"`: its type, such as "audio/wav")."""
    if isinstance(said, (str, bytes)) or not isinstance(said, Sequence):
        raise RecipeFailed('The recipe\'s `show` gives a list of {"output": ...}, one per input.')
    given = list(cast(Sequence[object], said))
    if len(given) != count:
        raise RecipeFailed(
            f"The recipe's `show` gave {len(given)} outputs for {count} inputs: it gives one "
            "for each input, in order."
        )
    found: list[dict[str, object]] = []
    for each in given:
        if not isinstance(each, Mapping):
            raise RecipeFailed(
                'The recipe\'s `show` gives a list of {"output": ...}, one per input.'
            )
        one = dict(cast(Mapping[str, object], each))
        output = str(one.get("output", ""))
        picture = bool(one.get("picture"))
        audio = one.get("audio")
        if audio is not None:
            if picture or audio not in CLIP_TYPES:
                raise RecipeFailed(
                    "A sound the recipe's `show` made names its type in `audio`, one of "
                    f"{', '.join(CLIP_TYPES)}, and is not also a picture."
                )
            if len(output) > SHOWN_CLIP:
                raise RecipeFailed(
                    f"A sound the recipe's `show` made is {len(output):,} characters in base64, "
                    f"more than the {SHOWN_CLIP:,} a short clip takes: make it shorter."
                )
        elif picture:
            if len(output) > SHOWN_PICTURE:
                raise RecipeFailed(
                    f"A picture the recipe's `show` made is {len(output):,} characters in "
                    f"base64, more than the {SHOWN_PICTURE:,} a small JPEG takes: make it "
                    "smaller."
                )
        else:
            output = output[:SHOWN_TEXT]
        # What it was asked, as the recipe says it, where it says it.
        told = one.get("input")
        found.append(
            {
                "output": output,
                "picture": picture,
                **({} if audio is None else {"audio": str(audio)}),
                **({} if told is None else {"input": str(told)[:SHOWN_TEXT]}),
            }
        )
    return found


def asked(
    recipe: Recipe,
    opened: object,
    inputs: Sequence[Any],
    *,
    quiet: Sequence[bool] = (),
) -> list[dict[str, object]]:
    """Each input through the recipe's `show`, one output for each, in order: what a test
    is judged by, and what a model is asked. An input is a row as the recipe's `rows` reads
    it, or a test's text. The inputs `quiet` marks (tests that must refuse) are asked apart,
    and where they fail the sentence is fixed: what the recipe said is not passed on."""
    if not inputs:
        return []
    if not recipe.has("show"):
        raise RecipeFailed(NO_SHOW)
    marked = [index < len(quiet) and bool(quiet[index]) for index in range(len(inputs))]
    loud = [each for each, hush in zip(inputs, marked, strict=True) if not hush]
    hushed = [each for each, hush in zip(inputs, marked, strict=True) if hush]
    with torch.no_grad():
        said_loud = _outputs(recipe.call("show", opened, loud), len(loud)) if loud else []
        said_hushed: list[dict[str, object]] = []
        if hushed:
            try:
                said_hushed = _outputs(recipe.call("show", opened, hushed), len(hushed))
            except RecipeFailed as failed:
                raise RecipeFailed(QUIET_FAILED) from failed
    loud_at, hushed_at = iter(said_loud), iter(said_hushed)
    return [next(hushed_at) if hush else next(loud_at) for hush in marked]


def spread(rows: Sequence[Any], count: int = SHOWN) -> list[Any]:
    """A few rows spread over all of them: the ones a training shows before and after."""
    if not rows:
        return []
    step = max(len(rows) // count, 1)
    return [rows[index] for index in range(0, len(rows), step)][:count]


def shown(recipe: Recipe, opened: object, rows: Sequence[Any]) -> list[dict[str, object]]:
    """A few held-back rows before or after, as the recipe's `show` makes them: at most
    three, spread over them, each with what it was asked as the recipe says it."""
    if not recipe.has("show"):
        return []
    chosen = spread(rows)
    found = asked(recipe, opened, chosen)
    return [
        {
            **each,
            "input": each.get("input")
            or (row[:SHOWN_TEXT] if isinstance(row, str) else "a row held back from the training"),
        }
        for row, each in zip(chosen, found, strict=True)
    ]


# ---------------------------------------------------------------------------------------
# Looking


@dataclass(frozen=True)
class RecipeLookedData(LookedData):
    # The data's second column, where the recipe reads one (pictures, sound, a pair's other
    # half): left out where it reads one only.
    image: str | None = only_where_said()


@dataclass(frozen=True)
class RecipeLooked:
    data: RecipeLookedData
    tensors: tuple[str, ...]
    parameters: int
    why_not: str | None
    recipe: str = ""


def look(
    recipe: Recipe,
    opened: object,
    target: Target,
    store: LocalStore,
    listing: data_sets.Listing,
    *,
    file: str | None,
    column: str | None,
    image: str | None,
    rank: int,
    telling: Telling,
    tests: Sequence[Asked] = (),
) -> RecipeLooked:
    """What a training would read and change. Fetches the data file into the store, once,
    and changes nothing. The plan's tests are tried on the recipe's `show` too."""
    found = RecipeLookedData(
        repo=listing.repo,
        revision=listing.revision or "",
        license=listing.license,
        gated=listing.gated,
        file="",
        size=0,
        column="",
        rows=0,
        sample=(),
    )

    def looked(why_not: str | None) -> RecipeLooked:
        return RecipeLooked(
            data=found,
            tensors=tuple(place.tensor for place in target.places),
            parameters=parameters_of(target.places, rank),
            why_not=why_not,
            recipe=recipe.sha256,
        )

    if listing.why_not is not None or listing.revision is None:
        return looked(listing.why_not)
    chosen, why_not = data_sets.choose_file(listing, file)
    if chosen is not None:
        found = replace(found, file=chosen.path, size=chosen.size)
    if chosen is None or why_not is not None:
        return looked(why_not)
    telling.go_on()
    telling.say(f"Fetching {chosen.path}")
    try:
        path = data_sets.fetched(store, listing.repo, listing.revision, chosen)
        data = Data(
            store, DataFile(listing.repo, listing.revision, chosen.path), path, column, image
        )
        said: Mapping[str, object] = (
            recipe.call("describe", opened, data) if recipe.has("describe") else {}
        )
        found = replace(
            found,
            column=str(said.get("column") or column or ""),
            image=str(said.get("image") or image or "") or None,
            sample=tuple(str(each) for each in cast(Sequence[object], said.get("sample", ()))),
        )
        if said.get("why_not"):
            return looked(str(said["why_not"]))
        telling.say("Reading the data as the recipe reads it")
        rows = rows_of(recipe, opened, replace(data, column=found.column or column))
        found = replace(found, rows=int(cast(int, said.get("rows", len(rows)))))
        train, held_back = split(recipe, rows)
        telling.say("Trying the recipe on a few rows")
        tried(recipe, opened, train, held_back, telling, tests=tests, rows=rows)
    except Refused as refusal:
        return looked(refusal.reason)
    return looked(too_many(target.places, target.opened))


@dataclass(frozen=True)
class Asked:
    """A test's input as the engine is handed it: a text, or a row of a data set by its
    place among the rows the recipe reads; and whether the test must refuse."""

    text: str | None = None
    row: int | None = None
    must_refuse: bool = False


def inputs_of(tests: Sequence[Asked], rows: Sequence[Any]) -> list[Any]:
    """Each test's input as the recipe's `show` takes it: its text, or the row it names."""
    found: list[Any] = []
    for test in tests:
        if test.row is None:
            found.append(test.text or "")
            continue
        if not 0 <= test.row < len(rows):
            raise Refused(
                f"A test names row {test.row} of the data, and the recipe reads {len(rows)} "
                "rows from it (counted from 0)."
            )
        found.append(rows[test.row])
    return found


def tried(
    recipe: Recipe,
    opened: object,
    train: Sequence[Any],
    held_back: Sequence[Any],
    telling: Telling,
    *,
    tests: Sequence[Asked] = (),
    rows: Sequence[Any] = (),
) -> None:
    """Runs the recipe's own functions once on a few rows, changing nothing, so that what
    fails in them is said before anyone is asked: its `loss` on the first batch, its
    `measure` and `show`, where it has them, on two rows held back, and its `show` on the
    input of every test of the plan. What `show` answers is not kept."""
    with torch.no_grad():
        value = recipe.call("loss", opened, batch_of(recipe, train, 0), 0)
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise RecipeFailed(
                "The recipe's `loss` gave no number: it returns one tensor of one number, "
                f"or a number. It gave {type(value).__name__}."
            ) from error
        if not math.isfinite(number):
            raise RecipeFailed(
                f"The recipe's `loss` is not a number on the first batch ({number}): check "
                "how it reads the rows, or the model's number format."
            )
        telling.go_on()
    few = list(held_back[:2])
    measure(recipe, opened, few, telling)
    shown(recipe, opened, few)
    if tests:
        telling.say("Trying the recipe's `show` on the input of each test")
        asked(recipe, opened, inputs_of(tests, rows), quiet=[test.must_refuse for test in tests])


# ---------------------------------------------------------------------------------------
# Training


def _numbers_there(target: Target, numbers: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Each adapter matrix on the device of the layer it sits beside: a model spread over
    several GPUs keeps each one where its layer is."""
    where: dict[str, torch.device] = {}
    for place in target.places:
        weight: Any = place.module(target.opened).weight
        where[place.key("A")] = weight.device
        where[place.key("B")] = weight.device
    return {key: value.to(where.get(key, target.opened.device)) for key, value in numbers.items()}


def _no_gradient_is_none(adapter: dict[str, torch.Tensor]) -> None:
    """A layer the recipe's loss does not reach (a pooler beside what it scores) gets no
    gradient, and learns nothing at this step. Where no layer gets one, nothing was trained."""
    if all(value.grad is None for value in adapter.values()):
        raise Refused(
            "No layer the adapter sits on reached the recipe's loss: nothing was trained. "
            "Name the layers it uses in `targets`. Nothing was kept."
        )
    for value in adapter.values():
        if value.grad is None:
            value.grad = torch.zeros_like(value)


def steps(
    recipe: Recipe,
    opened: object,
    target: Target,
    store: LocalStore,
    train: Sequence[Any],
    *,
    rank: int,
    learning_rate: float,
    start: Start,
    count: int,
    telling: Telling,
) -> Stepped:
    """Takes `count` steps of training from where a training stands, and keeps what they
    made in the store. The model ends as it began."""
    places = target.places
    if start.step == 0:
        adapter = new_adapter(places, rank)
        adam = Adam.new(adapter)
    else:
        if start.adapter is None or start.optimizer is None:
            raise Refused("A training past its first step goes on from an adapter and its state.")
        adapter = adapter_of(store, start.adapter, places, rank)
        adam = optimizer_of(
            store, start.optimizer, adapter=start.adapter, step=start.step, places=places, rank=rank
        )
    adapter = _numbers_there(target, adapter)
    adam = Adam(adam.steps, _numbers_there(target, adam.first), _numbers_there(target, adam.second))
    for value in adapter.values():
        value.requires_grad_(True)
    losses: list[float] = []
    with adapted(target.opened, places, adapter, rank, alpha=target.alpha):
        for step in range(start.step, start.step + count):
            telling.go_on()
            batch = batch_of(recipe, train, step)
            with torch.enable_grad():
                if recipe.has("step"):
                    said = float(recipe.call("step", opened, batch, step))
                else:
                    loss = cast(torch.Tensor, recipe.call("loss", opened, batch, step))
                    loss.backward()
                    said = float(loss.detach())
            if not math.isfinite(said):
                raise NotANumber(
                    f"The loss is not a number at step {step + 1}, so the training stopped. "
                    "A smaller learning rate may help. Nothing was kept."
                )
            _no_gradient_is_none(adapter)
            adam.step(adapter, learning_rate)
            losses.append(said)
            telling.say(f"Training: step {step + 1}, loss {said:.4f}")
    name = keep_adapter(store, adapter)
    return Stepped(
        step=start.step + count,
        losses=tuple(losses),
        adapter=name,
        optimizer=keep_optimizer(store, adam, name),
    )


# ---------------------------------------------------------------------------------------
# Finishing


@dataclass(frozen=True)
class Pictured:
    """What a recipe made of one held-back row before and after that is more than words: a
    picture, or a short sound of the type `audio` says, each in base64, as `show` gave it."""

    caption: str
    before: str
    after: str
    audio: str | None = only_where_said()


@dataclass(frozen=True)
class Answered:
    prompt: str
    before: str
    after: str


@dataclass(frozen=True)
class RecipeFinished(Finished):
    """What a training came to: as ever, with what the recipe showed before and after, as
    answers in words, or as pictures and sounds, and the recipe's sha256."""

    pictures: tuple[Pictured, ...] | None = only_where_said()
    kind: str | None = only_where_said()
    recipe: str = ""


def default_findings(without: float, with_adapter: float, merged_loss: float | None) -> list[str]:
    found: list[str] = []
    gained = without - with_adapter
    if gained <= 0:
        found.append(
            "The score on the held-back rows, as the recipe measures it, is not lower with "
            f"the adapter than without it: {with_adapter:.4f} with it and {without:.4f} "
            "without. It did not learn from the data."
        )
    elif merged_loss is not None and merged_loss - with_adapter > gained / 2:
        found.append(
            "Merging lost more than half of what the adapter gained: the score on the "
            f"held-back rows is {without:.4f} without the adapter, {with_adapter:.4f} with "
            f"it and {merged_loss:.4f} merged. The model's stored number format is coarse, "
            "and rounding to it took much of the change away."
        )
    return found


def finish(
    recipe: Recipe,
    opened: object,
    target: Target,
    store: LocalStore,
    *,
    train: Sequence[Any],
    held_back: Sequence[Any],
    rank: int,
    adapter: str,
    merge: bool,
    telling: Telling,
) -> RecipeFinished:
    """Measures a trained adapter on the rows held back, with the recipe's own measure and
    its examples, before and after. Merged, its tensors are kept in the store to be staged;
    not merged, it is kept in PEFT's own layout. The model ends as it began."""
    engine, places = target.opened, target.places
    numbers = _numbers_there(target, adapter_of(store, adapter, places, rank))
    telling.say("Measuring the held-back rows without the adapter")
    without = measure(recipe, opened, held_back, telling)
    before = shown(recipe, opened, held_back)
    telling.say("Measuring the held-back rows with the adapter")
    with adapted(engine, places, numbers, rank, alpha=target.alpha):
        with_adapter = measure(recipe, opened, held_back, telling)
        after = shown(recipe, opened, held_back)
    staged: list[Changed] = []
    change: float | None = None
    merged_loss: float | None = None
    if merge:
        telling.go_on()
        reason = too_many(places, engine)
        if reason is not None:
            raise Refused(reason)
        from_the_files(target)
        telling.say("Merging the adapter into the model's own number format")
        moved, base = 0.0, 0.0
        for name, now, was in merged(engine, places, numbers, rank, alpha=target.alpha):
            staged.extend(kept(store, engine, name, now))
            moved += float(((now.double() - was.double()) ** 2).sum())
            base += float((was.double() ** 2).sum())
        change = math.sqrt(moved / base) if base else 0.0
        telling.say("Measuring the held-back rows on the merged model")
        with staged_over(engine, store, [Overlay(each.name, each.after) for each in staged]):
            merged_loss = measure(recipe, opened, held_back, telling)
            after = shown(recipe, opened, held_back)
    else:
        telling.say("Keeping the adapter in PEFT's layout")
        peft: Mapping[str, object] = recipe.call("peft", engine) if recipe.has("peft") else {}
        keep_for_peft(
            store,
            adapter,
            rank=rank,
            base=engine.repo,
            revision=engine.revision,
            targets=cast(Sequence[str], peft.get("targets", targets_of(places, engine))),
            transposed=any(place.transposed for place in places),
            alpha=target.alpha,
            task=cast(
                str | None, peft.get("task", "CAUSAL_LM" if engine.family != "recipe" else None)
            ),
        )
    findings = (
        recipe.call("findings", without, with_adapter, merged_loss)
        if recipe.has("findings")
        else default_findings(without, with_adapter, merged_loss)
    )
    answers: list[Answered] = []
    pictures: list[Pictured] = []
    for was, now in zip(before, after, strict=True):
        said_in = str(was.get("input", ""))
        sound = was.get("audio")
        if was.get("picture") or sound is not None:
            # A picture or a sound stays what it is, with its type, as `/show` hands it on.
            pictures.append(
                Pictured(
                    said_in,
                    str(was.get("output", "")),
                    str(now.get("output", "")),
                    audio=None if sound is None else str(sound),
                )
            )
        else:
            answers.append(
                Answered(said_in, str(was.get("output", "")), str(now.get("output", "")))
            )
    return RecipeFinished(
        held_back={"without": without, "with": with_adapter, "merged": merged_loss},
        rows={"trained": len(train), "held_back": len(held_back)},
        answers=cast(Any, tuple(answers)),
        staged=tuple(staged),
        relative_change=change,
        findings=tuple(cast(Sequence[str], findings)),
        ran=engine.ran,
        pictures=tuple(pictures) if pictures else None,
        kind="image" if any(each.audio is None for each in pictures) else None,
        recipe=recipe.sha256,
    )


# ---------------------------------------------------------------------------------------
# Forgetting


# A forgetting, for every kind of model (the owner's word, 2026-11-30): the recipe's own
# loss on the rows to forget is pushed up, to a ceiling over what it was and no further,
# while its ordinary loss on rows to keep (a data set the plan names) is held down beside
# it. It is the engine's own; a recipe's `step` takes it over where it has one, handed
# `{"forget": batch, "keep": batch, "ceiling": c, "hold": h}`.
CEILING = 1.5
LEAST_CEILING = 1.0
MOST_CEILING = 4.0
HOLD = 1.0
LEAST_HOLD = 0.0
MOST_HOLD = 100.0
# How much worse the rows to keep may score after a forgetting before it is a finding.
KEPT_LIMIT = 0.05


def settings_of(ceiling: float | None, hold: float | None) -> tuple[float, float]:
    """A forgetting's two settings, its defaults where they are not given."""
    chosen = (CEILING if ceiling is None else ceiling, HOLD if hold is None else hold)
    if not LEAST_CEILING <= chosen[0] <= MOST_CEILING:
        raise Refused(
            f"The ceiling is between {LEAST_CEILING} and {MOST_CEILING} times the loss before."
        )
    if not LEAST_HOLD <= chosen[1] <= MOST_HOLD:
        raise Refused(f"The hold on the rows kept is between {LEAST_HOLD} and {MOST_HOLD}.")
    return chosen


def forget_steps(
    recipe: Recipe,
    opened: object,
    target: Target,
    store: LocalStore,
    *,
    forget_train: Sequence[Any],
    keep_train: Sequence[Any],
    rank: int,
    learning_rate: float,
    start: Start,
    count: int,
    ceiling: float | None,
    hold: float | None,
    telling: Telling,
) -> ForgetStepped:
    """Takes `count` steps of a forgetting from where it stands, and keeps what they made in
    the store. The model ends as it began."""
    ceiling_factor, hold_weight = settings_of(ceiling, hold)
    places = target.places
    if start.step == 0:
        adapter = new_adapter(places, rank)
        adam = Adam.new(adapter)
    else:
        if start.adapter is None or start.optimizer is None:
            raise Refused("A forgetting past its first step goes on from an adapter and its state.")
        adapter = adapter_of(store, start.adapter, places, rank, "forget")
        adam = optimizer_of(
            store,
            start.optimizer,
            adapter=start.adapter,
            step=start.step,
            places=places,
            rank=rank,
            aim="forget",
        )
    adapter = _numbers_there(target, adapter)
    adam = Adam(adam.steps, _numbers_there(target, adam.first), _numbers_there(target, adam.second))
    for value in adapter.values():
        value.requires_grad_(True)
    losses: list[float] = []
    kept_losses: list[float] = []
    for step in range(start.step, start.step + count):
        telling.go_on()
        forgotten = batch_of(recipe, forget_train, step)
        keeping = batch_of(recipe, keep_train, step)
        with torch.no_grad():
            before = float(recipe.call("loss", opened, forgotten, step))
        with (
            adapted(target.opened, places, adapter, rank, alpha=target.alpha),
            torch.enable_grad(),
        ):
            if recipe.has("step"):
                both = {
                    "forget": forgotten,
                    "keep": keeping,
                    "ceiling": ceiling_factor,
                    "hold": hold_weight,
                }
                said = float(recipe.call("step", opened, both, step))
                with torch.no_grad():
                    said_kept = float(recipe.call("loss", opened, keeping, step))
            else:
                error = cast(torch.Tensor, recipe.call("loss", opened, forgotten, step))
                held = cast(torch.Tensor, recipe.call("loss", opened, keeping, step))
                total = torch.relu(ceiling_factor * before - error) + hold_weight * held
                total.backward()
                said, said_kept = float(error.detach()), float(held.detach())
        if not (math.isfinite(said) and math.isfinite(said_kept)):
            raise NotANumber(
                f"The loss is not a number at step {step + 1}, so the forgetting stopped. "
                "A smaller learning rate may help. Nothing was kept."
            )
        _no_gradient_is_none(adapter)
        adam.step(adapter, learning_rate)
        losses.append(said)
        kept_losses.append(said_kept)
        telling.say(
            f"Forgetting: step {step + 1}, loss on the rows to forget {said:.4f}, "
            f"on the rows to keep {said_kept:.4f}"
        )
    name = keep_adapter(store, adapter, "forget")
    return ForgetStepped(
        step=start.step + count,
        losses=tuple(losses),
        ordinary_losses=tuple(kept_losses),
        adapter=name,
        optimizer=keep_optimizer(store, adam, name, "forget"),
    )


def forgetting_findings(error: Mapping[str, float], keeps: Mapping[str, float]) -> list[str]:
    """What a person should know of a forgetting: none where all is as it should be."""
    found: list[str] = []
    rose = error["with"] - error["without"]
    if rose <= 0:
        found.append(
            "The score on the held-back rows to forget is not worse with the adapter than "
            f"without it: {error['with']:.4f} with it and {error['without']:.4f} without. It "
            "did not forget."
        )
    elif error["merged"] - error["without"] < rose / 2:
        found.append(
            "Merging lost more than half of what the forgetting did: the score on the "
            f"held-back rows to forget is {error['without']:.4f} without the adapter, "
            f"{error['with']:.4f} with it and {error['merged']:.4f} merged. The model's stored "
            "number format is coarse, and rounding to it took much of the change away."
        )
    limit = abs(keeps["without"]) * KEPT_LIMIT
    if keeps["merged"] - keeps["without"] > limit:
        found.append(
            "The rows to keep score worse: "
            f"{keeps['merged']:.4f} merged and {keeps['without']:.4f} before. The forgetting "
            "took more than the text with it."
        )
    return found


def forget_finish(
    recipe: Recipe,
    opened: object,
    target: Target,
    store: LocalStore,
    *,
    forget_held: Sequence[Any],
    keep_held: Sequence[Any],
    rank: int,
    adapter: str,
    telling: Telling,
) -> Forgotten:
    """Measures a forgetting's adapter on the rows held back, to forget and to keep, with
    the recipe's own measure, and merges it: its tensors are kept in the store to be staged.
    A forgetting is never kept beside the model. The model ends as it began."""
    engine, places = target.opened, target.places
    numbers = _numbers_there(target, adapter_of(store, adapter, places, rank, "forget"))
    telling.say("Measuring the held-back rows without the adapter")
    error = {"without": measure(recipe, opened, forget_held, telling)}
    keeps = {"without": measure(recipe, opened, keep_held, telling)}
    telling.say("Measuring the held-back rows with the adapter")
    with adapted(engine, places, numbers, rank, alpha=target.alpha):
        error["with"] = measure(recipe, opened, forget_held, telling)
        keeps["with"] = measure(recipe, opened, keep_held, telling)
    reason = too_many(places, engine)
    if reason is not None:
        raise Refused(reason)
    from_the_files(target)
    telling.say("Merging the adapter into the model's own number format")
    staged: list[Changed] = []
    moved, base = 0.0, 0.0
    for name, now, was in merged(engine, places, numbers, rank, alpha=target.alpha):
        staged.extend(kept(store, engine, name, now))
        moved += float(((now.double() - was.double()) ** 2).sum())
        base += float((was.double() ** 2).sum())
    telling.say("Measuring the held-back rows on the merged model")
    with staged_over(engine, store, [Overlay(each.name, each.after) for each in staged]):
        error["merged"] = measure(recipe, opened, forget_held, telling)
        keeps["merged"] = measure(recipe, opened, keep_held, telling)
    return Forgotten(
        aim="forget",
        held_back=error,
        ordinary=keeps,
        staged=tuple(staged),
        relative_change=math.sqrt(moved / base) if base else 0.0,
        findings=tuple(forgetting_findings(error, keeps)),
        ran=engine.ran,
    )


# ---------------------------------------------------------------------------------------
# The public helpers a recipe may call (2026-11-30)
#
# A recipe imports the libraries it needs and, from the engine, only the names in `__all__`
# below the line "helpers": a recipe's `Model` and `Data`, the engine's two openers (which
# read a model the way the engine reads it, laying the history's changed tensors over), and,
# for what would copy hundreds of lines into every recipe that needs it, a few plain helpers:
# where LoRA sits in a language model, found by its structure, and the denoising of a
# diffusers pipeline as diffusers' own examples train it. Nothing else of the engine is a
# recipe's to import. They are documented in the `train` skill.


def open_language_model(model: Model, compute: torch.dtype | None = None) -> Any:
    """A language model opened the way the engine reads one: any model the standard library
    opens from safetensors (quantized, mixtures of experts, hybrids, a model's own code, the
    language model inside one that also reads images or sound), as its history has it. It
    computes in the half precision it is stored in on a GPU, and in 32 bits on a processor,
    unless `compute` names a number format. It has `model` (the library's module), `tokenizer`,
    `device` and `layers`."""
    from lobotoroboto_engine.language.opening import open_model  # noqa: PLC0415

    attention = model.settings.get("attention")
    return open_model(
        model.store,
        model.repo,
        model.revision,
        model.files,
        overlays=model.overlays,
        attention=cast(Any, attention),
        compute=compute,
    )


def language_targets(opened: Any) -> list[Any]:
    """Where LoRA sits in a language model the engine opened, as version 1 put it: in each
    layer the query and the value, or the one projection that makes them, found by the
    model's structure; where its parts cannot be told apart, every linear layer. For
    `targets`."""
    return list(training_places_of(opened))


def open_image_model(model: Model) -> Any:
    """A text-to-image or text-to-video pipeline opened by diffusers the way the engine reads
    one, as its history has it. It has `pipeline`, `denoiser` (the engine's view of the module LoRA
    trains, for `trainable`) and `resolution`."""
    from lobotoroboto_engine.image.opening import open_image_model as opened  # noqa: PLC0415

    return opened(model.store, model.repo, model.revision, model.files, overlays=model.overlays)


def image_targets(opened: Any) -> list[Any]:
    """Where LoRA sits in an image model's denoiser, as diffusers' own LoRA examples put it:
    the projections of its attention. Refuses, in a sentence, a pipeline whose training its own
    pipeline cannot prepare. For `targets`."""
    from lobotoroboto_engine.image import training as image_training  # noqa: PLC0415

    image_training.refuse_untrainable(opened)
    return list(image_training.places_of(opened))


def read_pictures(data: Data) -> Any:
    """The rows of a data file that hold a picture and its caption (a .parquet or .jsonl
    file, each picture's bytes in a column of pictures, or a file of the same data set it
    names, as the Hub's `metadata.jsonl` names them by `file_name`): `images`, `captions`, and
    the two columns' names, `image` and `caption`. The columns named in the plan are read, or
    else found."""
    from lobotoroboto_engine.image import data as pictures_data  # noqa: PLC0415

    return pictures_data.read_pictures(
        data.path, data.file.file, data.column, data.image, data.fetched
    )


def read_clips(data: Data) -> Any:
    """The rows of a data file that hold a clip and its caption (a .parquet or .jsonl file,
    each clip a column of frames, an animated GIF or WebP, or a video file's bytes, in the
    file or a file of the same data set it names): `clips`,
    `captions`, and the two columns' names, `clip` and `caption`. The columns named in the
    plan are read, or else found. For `denoising_loss`, `denoising_measure` and `draw` on a
    pipeline that makes clips."""
    from lobotoroboto_engine.image import data as pictures_data  # noqa: PLC0415

    return pictures_data.read_clips(
        data.path, data.file.file, data.column, data.image, data.fetched
    )


def read_edits(data: Data) -> Any:
    """The rows of a data file that hold a picture to edit, the instruction and the picture it
    should become (a .parquet or .jsonl file): `images` (what each should become), `sources`
    (each picture to edit), `captions` (the instructions), and the columns' names, `image`,
    `source` and `caption`. Of the file's columns of pictures, the one the plan names (or else
    the last) is what each should become, and the first other one the picture to edit. For
    `denoising_loss`, `denoising_measure` and `draw` on a pipeline that edits."""
    from lobotoroboto_engine.image import data as pictures_data  # noqa: PLC0415

    return pictures_data.read_edits(
        data.path, data.file.file, data.column, data.image, data.fetched
    )


def denoising_loss(opened: Any, pictures: Any, at: Sequence[int], seed: int) -> torch.Tensor:
    """The denoising loss of some pictures (or clips, `read_clips`, for a pipeline that makes
    clips), as diffusers' own examples train a pipeline: its own words and latents, noise and
    a point of its schedule (betas, or flow matching) drawn from `seed`. One number, to train
    on."""
    from lobotoroboto_engine.image import training as image_training  # noqa: PLC0415

    parts = image_training._parts(opened)  # pyright: ignore[reportPrivateUsage]
    side = image_training.side_of(opened)
    generator = torch.Generator().manual_seed(image_training.STEP_SEED + seed)
    pixels = image_training._pixels(pictures, at, side, parts.clip)  # pyright: ignore[reportPrivateUsage]
    latents = image_training._latents(opened, parts, pixels, generator)  # pyright: ignore[reportPrivateUsage]
    if parts.flow:
        when = float(torch.rand((), generator=generator))
    else:
        when = float(torch.randint(0, parts.steps, (), generator=generator))
    noise = torch.randn(tuple(latents.shape), generator=generator)
    return image_training._loss(  # pyright: ignore[reportPrivateUsage]
        opened,
        parts,
        latents=latents,
        captions=[pictures.captions[index] for index in at],
        at=when,
        noise=noise,
        image=image_training._sources(parts, pictures, at, side),  # pyright: ignore[reportPrivateUsage]
    )


def denoising_measure(opened: Any, pictures: Any, at: Sequence[int]) -> float:
    """The mean denoising loss of some held-back pictures (or clips), each at the same fixed
    points of the schedule with the same noise every time it is measured. Lower is better."""
    import threading  # noqa: PLC0415

    from lobotoroboto_engine.image import training as image_training  # noqa: PLC0415

    quiet = Telling(lambda _line: None, threading.Event())
    return image_training.held_back_loss(opened, pictures, list(at), quiet)


def draw(
    opened: Any, captions: Sequence[str], sources: Sequence[bytes | tuple[bytes, ...]] | None = None
) -> list[str]:
    """The pictures the pipeline, as it is open now, makes of each caption, from the same
    seed every time, small, each a JPEG in base64; an empty text where its own safety checker
    withheld one. A pipeline that makes clips makes a clip of each, shown as one picture: a
    strip of evenly spaced frames side by side. A pipeline that edits is handed, with each
    caption (its instruction), the picture to edit of the same place in `sources` (each its
    bytes, as `read_edits` reads them); a pipeline that makes a clip from a picture, a clip of
    `read_clips` (its frames), whose first frame it starts from. For `show`, with
    `"picture": True`."""
    from lobotoroboto_engine.image import training as image_training  # noqa: PLC0415

    return image_training.drawn(opened, list(captions), None if sources is None else list(sources))


# What a recipe may import from the engine, and nothing else: documented in the `train` skill.
__all__ = [
    "Data",
    "Model",
    "denoising_loss",
    "denoising_measure",
    "draw",
    "image_targets",
    "language_targets",
    "open_image_model",
    "open_language_model",
    "read_clips",
    "read_edits",
    "read_pictures",
]

_unused: Callable[..., object] = rounded
