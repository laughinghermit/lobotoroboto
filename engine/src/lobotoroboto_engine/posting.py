"""Posting a changed model to a private repository in the person's own Hugging Face account.

It is the one way a changed model leaves LobotoRoboto. The model is made as its history
has it: its own files, checked byte for byte, with the tensors that kept changes gave it
laid over, written the one way the engine writes tensors. Beside them goes its card, which
is the record of what was changed, and a small file that marks the repository as
LobotoRoboto's own. The repository is created private, always: nothing here can make one
public, and nothing is posted into a repository that is public, or that LobotoRoboto did
not make.

A layer that a shrink silenced writes nothing into the stream, which is the same as no
layer: it is left out of the files posted. The layers after it are numbered on, the
model's configuration says how many there are, and the posted model gives the answers
the working one gives. A model with no silent layer is posted exactly as it always was.

The person's token reaches this module for one posting, and is handed to the Hub's client
alone. It is never written down, never logged, and never part of what is said back: what
the Hub answers in words is left out, and only what a person can act on is said.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, cast

import safetensors
import torch

from lobotoroboto_engine.image.pipeline import addressed
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files, inside, sha256_of
from lobotoroboto_engine.work import Stopped, Telling

_log = logging.getLogger("lobotoroboto.engine")
_open = cast(Any, safetensors.safe_open)

# The file that marks a repository as one LobotoRoboto made and posted to.
MARK = "lobotoroboto.json"
# What a repository that holds nothing yet holds.
_EMPTY = frozenset({".gitattributes"})
# How often the upload is looked at while it goes, in seconds.
_LOOK_EVERY = 1.0
_HUB = "https://huggingface.co"


@dataclass(frozen=True)
class Seen:
    """A repository as the Hub shows it to the person: whether it is private, and its files."""

    private: bool
    files: frozenset[str]
    # What the repository's marker file says, when it has one.
    mark: str | None = None


class HubWriter(Protocol):
    """What posting asks of the Hub, as the person. Nothing in it can make a repository
    public: one is only ever created private."""

    def seen(self, repo: str) -> Seen | None:
        """The repository, or nothing where the person has none of that name that this
        app may see."""
        ...

    def create_private(self, repo: str) -> None:
        """Creates the repository, private. Raises if one of that name is there."""
        ...

    def upload(self, repo: str, folder: Path, message: str, *, replace: bool = False) -> str:
        """Uploads a folder's files into the repository. Answers with the commit's name.
        With `replace`, the files of the repository that are not in the folder are deleted
        in the same commit: it then holds exactly the folder."""
        ...


class _Hub:
    """The Hub's own client, with the person's token for this one posting."""

    def __init__(self, token: str) -> None:
        from huggingface_hub import HfApi  # noqa: PLC0415  (only where something is posted)

        self._api = HfApi(token=token)

    def seen(self, repo: str) -> Seen | None:
        from huggingface_hub.errors import RepositoryNotFoundError  # noqa: PLC0415

        try:
            info = self._api.model_info(repo)
        except RepositoryNotFoundError:
            return None
        files = frozenset(sibling.rfilename for sibling in info.siblings or [])
        said: str | None = None
        if MARK in files:
            where = self._api.hf_hub_download(repo, MARK, repo_type="model")
            said = Path(where).read_text(encoding="utf-8", errors="replace")[:100_000]
        return Seen(private=info.private is True, files=files, mark=said)

    def create_private(self, repo: str) -> None:
        self._api.create_repo(repo, repo_type="model", private=True, exist_ok=False)

    def upload(self, repo: str, folder: Path, message: str, *, replace: bool = False) -> str:
        # The Hub's client leaves out of its deletions every file the same commit adds, and
        # always keeps `.gitattributes`: the marker is in every folder posted, so it stays.
        done = self._api.upload_folder(
            repo_id=repo,
            folder_path=folder,
            repo_type="model",
            commit_message=message,
            delete_patterns="*" if replace else None,
        )
        return cast(Any, done).oid


def hub_for(token: str) -> HubWriter:
    """The Hub, as the person whose token this is."""
    return _Hub(token)


@dataclass(frozen=True)
class Posted:
    """Where the model went: the repository, its address, and the commit that holds it."""

    repo: str
    url: str
    revision: str
    files: tuple[str, ...]


# The tags a card may carry beside LobotoRoboto's own. They label a model that was changed
# to refuse less, by the names such a model is known by on the Hub. No other tag is taken:
# a tag is never a word from outside.
LABELS = ("abliterated", "not-for-all-audiences")


def card(base: str, license_name: str | None, body: str, tags: Sequence[str] = ()) -> str:
    """The model's card: what it was made from, for the Hub to show, then the record of
    what was changed, as LobotoRoboto's app wrote it. Each value is written as a quoted
    string, so that nothing in a name or a license can be read as more of the card. A tag
    is one of the few this module names, and nothing else."""
    strangers = [each for each in tags if each not in LABELS]
    if strangers:
        raise Refused("A card carries only the tags LobotoRoboto knows.")
    lines = ["---", f"base_model: {json.dumps(base)}", "base_model_relation: finetune"]
    if license_name:
        lines.append(f"license: {json.dumps(license_name)}")
    lines += ["tags:", "- lobotoroboto"]
    # In the order they are named here, each once, whatever order they came in.
    lines += [f"- {each}" for each in LABELS if each in tags]
    lines += ["---", "", body.rstrip("\n"), ""]
    return "\n".join(lines)


def mark(base: str, revision: str) -> str:
    """What marks a repository as LobotoRoboto's own, and what it was made from."""
    said = {"made_by": "LobotoRoboto", "base_model": base, "base_revision": revision}
    return json.dumps(said, indent=2, sort_keys=True) + "\n"


def _holds_another(seen: Seen, base: str, revision: str) -> bool:
    """Whether the marker says the repository holds a model other than this one. A marker
    that cannot be read, or that names no base model, is taken as another's: every marker
    LobotoRoboto writes names the model it was posted from."""
    try:
        said = json.loads(seen.mark or "")
    except ValueError:
        return True
    if not isinstance(said, dict):
        return True
    named = cast(dict[str, Any], said)
    return named.get("base_model") != base or named.get("base_revision") != revision


def _held_in(folder: Path, files: Sequence[FileRecord]) -> dict[str, str]:
    """For each tensor of the model's own files, the file that holds it: of an image
    model, each tensor of its denoiser's files, the only ones a change names."""
    from lobotoroboto_engine.language.opening import read_header  # noqa: PLC0415

    held: dict[str, str] = {}
    for record in addressed(folder, files):
        for name in read_header(inside(folder, record.path)):
            held[name] = record.path
    return held


_CONFIG = "config.json"


@dataclass(frozen=True)
class _Layout:
    """How a model's layers are laid out in its files, found from its structure alone."""

    count: int
    count_key: str  # the configuration's own key for how many layers there are
    layer_list: str  # what every layer's tensors begin with, before the layer's number
    writers: tuple[tuple[str, ...], ...]  # for each layer, its writers into the stream
    # For each layer whose experts' matrices could be read either way round on a bare
    # skeleton, its writers read the other way; nothing for every other layer.
    other_ways: tuple[tuple[str, ...] | None, ...] = ()
    mixed: bool = False  # whether any layer is a mixture of experts
    # Whether the layers are those of the language model inside a model that also reads
    # images: its configuration then says them in its text configuration alone.
    in_whole: bool = False


def _is_zero(tensor: torch.Tensor) -> bool:
    if tensor.dtype == torch.float8_e4m3fn:
        # An fp8 weight's numbers: zero whatever its scales, with or without a sign.
        return int(torch.count_nonzero(tensor.view(torch.uint8) & 0x7F)) == 0
    return int(torch.count_nonzero(tensor)) == 0


def _layout(folder: Path, files: Sequence[FileRecord], held: dict[str, str]) -> _Layout | None:
    """Where a model's layers are in its files, and the tensors through which each writes
    into the stream: found as an open model's are (`parts.py`), on the model's bare
    skeleton, which holds no numbers. Nothing where they are not found."""
    from transformers import AutoConfig, AutoModelForCausalLM  # noqa: PLC0415  (heavy)

    from lobotoroboto_engine.language import mixture, parts, whole  # noqa: PLC0415
    from lobotoroboto_engine.language.families import family_of  # noqa: PLC0415
    from lobotoroboto_engine.language.opening import names_code  # noqa: PLC0415

    # A model its own code opens: its layout is not read here, so that posting runs none of
    # that code, and its layers are posted as they are.
    if _CONFIG not in {record.path for record in files} or names_code(files):
        return None
    try:
        said: object = json.loads(inside(folder, _CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # A whole model opened whole (`whole.opened_whole`): its layers are posted as they are.
    if not isinstance(said, dict) or whole.opened_whole(cast(dict[str, object], said)):
        return None
    config_said = cast(dict[str, object], said)
    try:
        family_of(config_said)
        config: Any = cast(Any, AutoConfig).from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        in_whole = whole.text_kind(config_said) is not None
        if in_whole:
            # A model that also reads images: its language model's skeleton alone.
            skeleton: Any = whole.skeleton(folder)
            config = skeleton.config
        else:
            with torch.device("meta"):
                skeleton = cast(Any, AutoModelForCausalLM).from_config(
                    config, trust_remote_code=False
                )
        names = parts.file_names(skeleton, list(held))
        pieces: dict[str, tuple[mixture.Piece, ...]] = {}
        if in_whole or mixture.has_experts(skeleton):
            renamed, pieces = mixture.converted(skeleton, list(held), names)
            names = {**names, **renamed}
        found = parts.find(skeleton, names, pieces)
    except Refused:
        return None
    key = "num_hidden_layers"
    text_said = cast(dict[str, object], config_said["text_config"]) if in_whole else config_said
    if key not in text_said:
        mapped = cast(dict[str, str], getattr(config, "attribute_map", {}))
        key = str(mapped.get(key, key))
    count = text_said.get(key)
    if not isinstance(count, int) or isinstance(count, bool) or count != len(found.layers):
        return None
    return _Layout(
        count=count,
        count_key=key,
        layer_list=found.layer_list,
        writers=tuple(layer.writing for layer in found.layers),
        mixed=in_whole or found.hybrid or any(layer.mixture is not None for layer in found.layers),
        in_whole=in_whole,
        other_ways=tuple(
            None
            if layer.mixture is None or layer.mixture.other_way is None
            else (
                *(name for writer in layer.writers for name in writer.tensors),
                *layer.mixture.other_way.tensors,
            )
            for layer in found.layers
        ),
    )


def _silent(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    held: dict[str, str],
    *,
    laid: dict[str, str],
    names: Sequence[str],
) -> bool:
    """Whether every one of a layer's writers is exactly zero as the model's history has
    it, at least one of them by a kept change."""
    if not all(name in held for name in names) or not any(name in laid for name in names):
        return False
    return all(
        _is_zero(
            tensors.fetch(store, laid[name])
            if name in laid
            else tensors.original(folder, files, name)
        )
        for name in names
    )


def silent_layers(
    store: LocalStore,
    folder: Path,
    files: Sequence[FileRecord],
    held: dict[str, str],
    overlays: Sequence[Overlay],
) -> tuple[list[int], _Layout | None]:
    """The layers a shrink silenced: those whose every writer into the stream is exactly
    zero as the model's history has it, at least one of them by a kept change. A layer the
    model's own files made silent, which no change touched, is posted as it is. Beside
    them, how the layers are laid out, where that was found."""
    if not overlays:
        return [], None
    layout = _layout(folder, files, held)
    if layout is None:
        return [], None
    laid = {overlay.name: overlay.sha256 for overlay in overlays}
    found: list[int] = []
    for layer, names in enumerate(layout.writers):
        other = layout.other_ways[layer] if layer < len(layout.other_ways) else None
        if any(
            _silent(store, folder, files, held, laid=laid, names=each)
            for each in (names, *(() if other is None else (other,)))
        ):
            found.append(layer)
    # Never every layer: a model with none is no model.
    return (found if len(found) < layout.count else []), layout


def _renaming(layout: _Layout, silent: Sequence[int]) -> Callable[[str], str | None]:
    """What each tensor is called once the silent layers are left out: the layers after
    one numbered on, and a tensor of a silent layer called nothing."""
    count = layout.count
    numbered = {
        old: new for new, old in enumerate(layer for layer in range(count) if layer not in silent)
    }
    in_a_layer = re.compile(rf"^{re.escape(layout.layer_list)}(\d+)\.(.+)$")

    def renamed(name: str) -> str | None:
        found = in_a_layer.match(name)
        if found is None:
            return name
        old = int(found.group(1))
        if old not in numbered:
            return None if old in silent else name
        return f"{layout.layer_list}{numbered[old]}.{found.group(2)}"

    return renamed


def _config_without(source: Path, layout: _Layout, silent: Sequence[int]) -> str:
    """The model's configuration, saying how many layers are left. Where it lists
    something for each layer, the silent layers' entries are left out; where it names
    layers by their number, they are numbered as they are now; where it counts the first
    layers of a kind, the silent ones among them are not counted."""
    whole_said = cast(dict[str, object], json.loads(source.read_text(encoding="utf-8")))
    # A model that also reads images says its language model's layers in its text
    # configuration, and nothing else of it changes.
    config = cast(dict[str, object], whole_said["text_config"]) if layout.in_whole else whole_said
    count = layout.count
    config[layout.count_key] = count - len(silent)
    if not layout.mixed:
        # A model without experts, said as it always was.
        kinds = config.get("layer_types")
        if isinstance(kinds, list) and len(cast(list[object], kinds)) == count:
            listed = cast(list[object], kinds)
            config["layer_types"] = [
                kind for index, kind in enumerate(listed) if index not in silent
            ]
        window = config.get("max_window_layers")
        if isinstance(window, int) and not isinstance(window, bool):
            config["max_window_layers"] = len(
                [layer for layer in range(window) if layer not in silent]
            )
        return json.dumps(whole_said, indent=2) + "\n"
    numbered = {
        old: new for new, old in enumerate(layer for layer in range(count) if layer not in silent)
    }
    for key, value in list(config.items()):
        if not isinstance(value, list):
            continue
        listed = cast(list[object], value)
        numbers = all(
            isinstance(each, int) and not isinstance(each, bool) and 0 <= each < count
            for each in listed
        )
        every_layer_named = numbers and sorted(cast(list[int], listed)) == list(range(count))
        if (key.endswith(("layer_types", "_layers")) and len(listed) == count) and not (
            every_layer_named and not key.endswith("layer_types")
        ):
            # Something for each layer: `layer_types`, a mixture's `mlp_layer_types`,
            # Llama 4's `no_rope_layers`.
            config[key] = [kind for index, kind in enumerate(listed) if index not in silent]
        elif key.endswith("_layers") and numbers:
            # Layers named by their number: a mixture's `mlp_only_layers`, `moe_layers`.
            config[key] = [numbered[cast(int, each)] for each in listed if each in numbered]
    for key in ("max_window_layers", "first_k_dense_replace"):
        first = config.get(key)
        if isinstance(first, int) and not isinstance(first, bool):
            config[key] = len([layer for layer in range(min(first, count)) if layer not in silent])
    return json.dumps(whole_said, indent=2) + "\n"


def _layout_holds(
    folder: Path, files: Sequence[FileRecord], layout: _Layout, silent: Sequence[int]
) -> bool:
    """Whether the configuration that leaves the silent layers out makes, in the standard
    library, a model of exactly the tensors that are posted, each of the shape it has. A
    mixture may lay its layers out by rules no list in its configuration says, such as
    every second layer: then the layers are posted as they are."""
    from transformers import AutoConfig, AutoModelForCausalLM  # noqa: PLC0415  (heavy)
    from transformers.core_model_loading import (  # noqa: PLC0415
        revert_weight_conversion,
    )

    from lobotoroboto_engine.language import quantized, whole  # noqa: PLC0415
    from lobotoroboto_engine.language.opening import read_header  # noqa: PLC0415

    renamed = _renaming(layout, silent)
    posted: dict[str, tuple[int, ...]] = {}
    numbers: set[str] = set()
    for record in files:
        if record.path.endswith(".safetensors"):
            for name, entry in read_header(inside(folder, record.path)).items():
                now = renamed(name)
                if now is not None:
                    posted[now] = tuple(int(side) for side in cast(list[int], entry["shape"]))
                    if entry.get("dtype") == "F8_E4M3":
                        numbers.add(now)
    # The scales of a weight stored as fp8 go with it: the library's skeleton, which holds
    # plain weights, has none of them.
    for weight in numbers:
        posted.pop(quantized.scales_of(weight), None)
    said = json.loads(_config_without(inside(folder, _CONFIG), layout, silent))
    try:
        config: Any = cast(Any, AutoConfig).for_model(**said)
        if layout.in_whole:
            # The whole model, by the library's own class for it: every tensor it holds.
            skeleton: Any = whole.built_whole(config)
        else:
            with torch.device("meta"):
                skeleton = cast(Any, AutoModelForCausalLM).from_config(
                    config, trust_remote_code=False
                )
        made = cast(
            dict[str, torch.Tensor], revert_weight_conversion(skeleton, skeleton.state_dict())
        )
    except Exception:
        return False
    # A library may keep a model's base under a prefix its files leave out, as GPT-2's
    # does, and a tied output table is not in the files at all.
    prefix = f"{getattr(skeleton, 'base_model_prefix', '')}."
    wanted: dict[str, tuple[int, ...]] = {}
    for name, each in made.items():
        if name not in posted and prefix != "." and name.startswith(prefix):
            name = name[len(prefix) :]  # noqa: PLW2901
        if name not in posted and "lm_head" in name:
            continue
        wanted[name] = tuple(int(side) for side in each.shape)
    return wanted == posted


def _index_without(
    source: Path, renamed: Callable[[str], str | None], sizes: dict[str, int]
) -> str:
    """A sharded model's index, naming the tensors that are left, where they are."""
    index = cast(dict[str, Any], json.loads(source.read_text(encoding="utf-8")))
    mapping = cast(dict[str, str], index.get("weight_map", {}))
    kept: dict[str, str] = {}
    total = 0
    for name, where in mapping.items():
        now = renamed(name)
        if now is not None:
            kept[now] = where
            total += sizes.get(name, 0)
    index["weight_map"] = dict(sorted(kept.items()))
    metadata = index.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata:
        cast(dict[str, object], metadata)["total_size"] = total
    return json.dumps(index, indent=2) + "\n"


def _sizes(folder: Path, files: Sequence[FileRecord]) -> dict[str, int]:
    """How many bytes each tensor of the model's own files holds."""
    from lobotoroboto_engine.language.opening import read_header  # noqa: PLC0415

    found: dict[str, int] = {}
    for record in files:
        if record.path.endswith(".safetensors"):
            for name, entry in read_header(inside(folder, record.path)).items():
                start, end = cast(list[int], entry.get("data_offsets", [0, 0]))
                found[name] = int(end) - int(start)
    return found


def _rewritten(
    store: LocalStore,
    source: Path,
    target: Path,
    changed: dict[str, str],
    renamed: Callable[[str], str | None],
) -> bool:
    """Writes one of the model's files again with the kept changes laid over, the silent
    layers left out and the rest numbered on. Answers whether anything was left to write."""
    named: dict[str, torch.Tensor] = {}
    with _open(source, framework="pt") as reader:
        metadata = cast(dict[str, str] | None, reader.metadata())
        for name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
            now = renamed(name)
            if now is None:
                continue
            tensor = cast(torch.Tensor, reader.get_tensor(name))
            if name in changed:
                kept = tensors.fetch(store, changed[name])
                if tuple(kept.shape) != tuple(tensor.shape) or kept.dtype != tensor.dtype:
                    raise Refused(f"A changed tensor does not have the shape and format of {name}.")
                tensor = kept
            named[now] = tensor
    if not named:
        return False
    tensors.write(target, named, metadata)
    return True


def _build_without(
    store: LocalStore,
    *,
    folder: Path,
    files: Sequence[FileRecord],
    held: dict[str, str],
    by_file: dict[str, dict[str, str]],
    silent: Sequence[int],
    layout: _Layout,
    into: Path,
    telling: Telling,
) -> list[str]:
    """Makes the model as its history has it, with its silent layers left out."""
    renamed = _renaming(layout, silent)
    touched = {where for name, where in held.items() if renamed(name) != name}
    sizes = _sizes(folder, files)
    telling.say(f"Leaving out {len(silent)} silent layers: {', '.join(map(str, silent))}")
    written: list[str] = []
    for record in files:
        telling.go_on()
        source = inside(folder, record.path).resolve()
        target = inside(into, record.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if record.path in touched or record.path in by_file:
            telling.say(f"Writing {record.path} without the silent layers")
            if not _rewritten(store, source, target, by_file.get(record.path, {}), renamed):
                continue
        elif record.path == _CONFIG:
            target.write_text(_config_without(source, layout, silent), encoding="utf-8")
        elif record.path.endswith(".safetensors.index.json"):
            target.write_text(_index_without(source, renamed, sizes), encoding="utf-8")
        else:
            target.symlink_to(source)
        written.append(record.path)
    return written


def _laid_over(store: LocalStore, source: Path, target: Path, changed: dict[str, str]) -> None:
    """Writes one of the model's files again, with some of its tensors in the place of its
    own: every other tensor as it is, and the file's own notes kept."""
    named: dict[str, torch.Tensor] = {}
    with _open(source, framework="pt") as reader:
        metadata = cast(dict[str, str] | None, reader.metadata())
        for name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
            named[name] = cast(torch.Tensor, reader.get_tensor(name))
    for name, sha256 in changed.items():
        own = named[name]
        kept = tensors.fetch(store, sha256)
        if tuple(kept.shape) != tuple(own.shape) or kept.dtype != own.dtype:
            raise Refused(f"A changed tensor does not have the shape and format of {name}.")
        named[name] = kept
    tensors.write(target, named, metadata)


def build(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
    into: Path,
    telling: Telling,
) -> list[str]:
    """Makes the model as its history has it in a folder: each of its own files, checked
    against the records, as it is or with the kept tensors laid over. Answers with the
    files' paths. A file nothing was laid over is the very same file."""
    folder = store.originals(repo, revision)
    if store.is_mounted(repo, revision):
        folder = store.view(repo, revision, files)
    elif not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    telling.say("Checking the model's files")
    check_files(folder, files)
    held = _held_in(folder, files)
    by_file: dict[str, dict[str, str]] = {}
    for overlay in overlays:
        where = held.get(overlay.name)
        if where is None or overlay.name in by_file.get(where, {}):
            raise Refused(
                f"The records name a changed tensor the model does not have: {overlay.name}."
            )
        by_file.setdefault(where, {})[overlay.name] = overlay.sha256
    silent, layout = silent_layers(store, folder, files, held, overlays)
    if (
        silent
        and layout is not None
        and (not layout.mixed or _layout_holds(folder, files, layout, silent))
    ):
        return _build_without(
            store,
            folder=folder,
            files=files,
            held=held,
            by_file=by_file,
            silent=silent,
            layout=layout,
            into=into,
            telling=telling,
        )
    written: list[str] = []
    for record in files:
        telling.go_on()
        source = inside(folder, record.path).resolve()
        target = inside(into, record.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        changed = by_file.get(record.path)
        if changed:
            telling.say(f"Writing {record.path} with the kept changes")
            _laid_over(store, source, target, changed)
        else:
            # The same bytes, read where they are.
            target.symlink_to(source)
        written.append(record.path)
    return written


def _plainly(error: Exception) -> Refused:
    """What went wrong with the Hub, in a sentence a person can act on. The Hub's own
    words, and anything else the error carries, are left out."""
    status: object = getattr(getattr(error, "response", None), "status_code", None)
    _log.warning("Posting to Hugging Face failed: %s (%s)", type(error).__name__, status)
    if status == 401:
        return Refused(
            "Your sign-in with Hugging Face has run out. Sign in again in the window, then "
            "ask again."
        )
    if status == 403:
        return Refused(
            "Hugging Face did not let LobotoRoboto make a repository in your account. Sign in "
            "again in the window and allow it, then ask again."
        )
    if status == 409:
        return Refused(
            "A repository of that name is in your account already, and LobotoRoboto did not "
            "make it. Nothing was posted. Choose another name."
        )
    if status == 429:
        return Refused("Hugging Face is busy right now. Ask again in a minute.")
    return Refused(
        "Hugging Face could not take the model right now. Ask again in a while: what was "
        "sent already is not sent twice."
    )


def _hub_call[T](call: Callable[[], T], plainly: Callable[[Exception], Refused] = _plainly) -> T:
    try:
        return call()
    except (Refused, Stopped):
        raise
    except Exception as error:
        raise plainly(error) from None


def _waited[T](
    call: Callable[[], T], telling: Telling, plainly: Callable[[Exception], Refused] = _plainly
) -> T:
    """Runs a long call to the Hub beside the work, so that a stop is heard while it goes.
    Once stopped, the work ends at once; what the Hub's client was sending then may still
    arrive, as a commit that nothing in the records names."""
    result: list[T] = []
    failed: list[Exception] = []

    def run() -> None:
        try:
            result.append(_hub_call(call, plainly))
        except Exception as error:
            failed.append(error)

    thread = threading.Thread(target=run, name="engine-posting", daemon=True)
    thread.start()
    while thread.is_alive():
        telling.go_on()
        thread.join(_LOOK_EVERY)
    if failed:
        raise failed[0]
    return result[0]


def post(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
    to: str,
    license_name: str | None,
    body: str,
    hub: HubWriter,
    telling: Telling,
    tags: Sequence[str] = (),
) -> Posted:
    """Posts the model as its history has it to `to`, a private repository of the
    person's: made private where there is none, and refused where there is one that is
    public or that LobotoRoboto did not make."""
    if not overlays:
        raise Refused("Nothing was changed in this model. There is nothing to post.")
    into = Path(tempfile.mkdtemp(prefix="lobotoroboto-posting-"))
    try:
        telling.say("Making the model as its history has it")
        written = build(
            store,
            repo=repo,
            revision=revision,
            files=files,
            overlays=overlays,
            into=into,
            telling=telling,
        )
        (into / "README.md").write_text(card(repo, license_name, body, tags), encoding="utf-8")
        (into / MARK).write_text(mark(repo, revision), encoding="utf-8")
        written += ["README.md", MARK]
        telling.go_on()

        telling.say(f"Looking for {to} on Hugging Face")
        seen = _waited(lambda: hub.seen(to), telling)
        if seen is None:
            telling.say(f"Creating {to}, private")
            _waited(lambda: hub.create_private(to), telling)
            seen = _waited(lambda: hub.seen(to), telling)
            if seen is None:
                raise Refused("Hugging Face made the repository and then did not show it.")
            # Marked at once, so that a posting that stops half way can be made again.
            only = into / ".mark"
            only.mkdir()
            (only / MARK).write_text(mark(repo, revision), encoding="utf-8")
            _waited(lambda: hub.upload(to, only, "LobotoRoboto made this repository"), telling)
            shutil.rmtree(only)
        elif MARK not in seen.files:
            # An empty repository with no marker is allowed: it is how a posting that failed
            # right after creating the repository is made again, and the app's permission
            # reaches only repositories the app made. Anything else it did not make.
            if not seen.files <= _EMPTY:
                raise Refused(
                    f"{to} is in your account already, and LobotoRoboto did not make it. "
                    "Nothing was posted. Choose another name."
                )
        elif _holds_another(seen, repo, revision):
            raise Refused("That repository holds another model you posted. Choose another name.")
        if not seen.private:
            raise Refused(
                f"{to} is public now. LobotoRoboto posts only to a private repository. "
                "Nothing was posted."
            )
        telling.go_on()

        # What is sent: smaller than the model's own files where silent layers were left out.
        size = sum(
            (into / path).stat().st_size for path in written if path not in {"README.md", MARK}
        )
        telling.say(f"Uploading {len(written)} files, {size / 1024**3:.2f} GB, to {to}")
        # Replacing: the repository then holds exactly this model, and the marker, which is
        # in the folder, is never deleted.
        commit = _waited(
            lambda: hub.upload(
                to, into, "The model as LobotoRoboto's history has it", replace=True
            ),
            telling,
        )
        if len(commit) != 40:
            raise Refused("Hugging Face took the model, and did not say which commit holds it.")
        telling.say(f"Posted to {to}")
        return Posted(repo=to, url=f"{_HUB}/{to}", revision=commit, files=tuple(sorted(written)))
    finally:
        shutil.rmtree(into, ignore_errors=True)


# ---------------------------------------------------------------------------------------
# A pull request: the model's changed files sent to a repository of the Hub's, anyone's that takes
# them, for its people to review and merge there (docs/design.md, "Git for weights"). Hugging Face
# holds the review, the comments and the merge. What it cannot check, this does, right before
# anything is sent: that the repository holds the very model this one began from, and that none of
# the files sent was changed there since. A pull request sends a file whole, so a file changed
# there since would be undone by merging it.

# The repository's own log: a folder with one file for each commit, named by its hash. A
# pull request adds the files of its own commits that are not there yet, and nothing else.
LOG_FOLDER = "lobotoroboto-log"
LOG_ENTRY = re.compile(r"lobotoroboto-log/[0-9a-f]{64}\.md")
# The most commits of a repository's main branch that are read to find where a model began.
_MOST_COMMITS = 10_000


@dataclass(frozen=True)
class PullRequested:
    """Where a pull request was opened: the repository, its number, its address, the head of
    the pull request's own branch (`refs/pr/<number>`: never a commit of main, for the Hub
    squashes what it merges into a commit of its own), and whether it is still a draft.

    A pull request the Hub opens for a program is a draft, which nobody can merge. It is
    marked ready as soon as it is opened; where the person's sign-in may open one and not
    change it, it stays a draft, and the person is told to mark it ready on Hugging Face."""

    repo: str
    number: int
    url: str
    head: str
    draft: bool


class PullRequestHub(Protocol):
    """What a pull request asks of the Hub, as the person. Nothing in it creates a
    repository, writes to a branch of one, or makes one public: it reads, and opens a pull
    request."""

    def history(self, repo: str) -> tuple[str, frozenset[str], bool] | None:
        """The repository's main branch: its head commit, every commit in its history, and
        whether everyone can read the repository. Nothing where the person's sign-in cannot
        see such a repository."""
        ...

    def fingerprints(self, repo: str, revision: str, paths: Sequence[str]) -> dict[str, str | None]:
        """For each path at that revision, the sha256 the Hub records of the file, or
        nothing where it records none. A path that is not there is left out."""
        ...

    def open_already(self, repo: str, title: str) -> PullRequested | None:
        """An open pull request of the person's on the repository with this very title, a
        draft or ready alike."""
        ...

    def open_pull_request(
        self, repo: str, folder: Path, *, title: str, description: str, parent: str
    ) -> PullRequested:
        """Opens a pull request from `parent`, adding the folder's files. The Hub opens it
        as a draft."""
        ...

    def mark_ready(self, repo: str, number: int) -> bool:
        """Marks a draft pull request ready to be merged. False where the Hub refuses it to
        the person's sign-in: it is then left as it is."""
        ...


class _PullRequestHub:
    """The Hub's own client, with the person's token for this one pull request."""

    def __init__(self, token: str) -> None:
        from huggingface_hub import HfApi  # noqa: PLC0415  (only where something is sent)

        self._api = HfApi(token=token)

    def history(self, repo: str) -> tuple[str, frozenset[str], bool] | None:
        from huggingface_hub.errors import RepositoryNotFoundError  # noqa: PLC0415

        try:
            info = self._api.model_info(repo)
            commits = self._api.list_repo_commits(repo, repo_type="model")
        except RepositoryNotFoundError:
            return None
        if not commits:
            return None
        return (
            commits[0].commit_id,
            frozenset(each.commit_id for each in commits[:_MOST_COMMITS]),
            info.private is not True,
        )

    def fingerprints(self, repo: str, revision: str, paths: Sequence[str]) -> dict[str, str | None]:
        found = self._api.get_paths_info(repo, list(paths), revision=revision, repo_type="model")
        said: dict[str, str | None] = {}
        for each in found:
            lfs = getattr(each, "lfs", None)
            said[each.path] = getattr(lfs, "sha256", None) if lfs is not None else None
        return said

    def open_already(self, repo: str, title: str) -> PullRequested | None:
        me = str(cast(dict[str, Any], self._api.whoami()).get("name", ""))
        for each in self._api.get_repo_discussions(
            repo,
            author=me,
            discussion_type="pull_request",
            discussion_status="open",
            repo_type="model",
        ):
            if each.title == title:
                # What the pull request holds now: the head of its own branch on the Hub.
                commits = self._api.list_repo_commits(
                    repo, revision=f"refs/pr/{each.num}", repo_type="model"
                )
                head = commits[0].commit_id if commits else ""
                return PullRequested(
                    repo,
                    each.num,
                    f"{_HUB}/{repo}/discussions/{each.num}",
                    head,
                    draft=each.status == "draft",
                )
        return None

    def open_pull_request(
        self, repo: str, folder: Path, *, title: str, description: str, parent: str
    ) -> PullRequested:
        done = cast(
            Any,
            self._api.upload_folder(
                repo_id=repo,
                folder_path=folder,
                repo_type="model",
                commit_message=title,
                commit_description=description,
                create_pr=True,
                parent_commit=parent,
            ),
        )
        number = done.pr_num
        if not isinstance(number, int):
            raise Refused(
                "Hugging Face took the files, and did not say which pull request holds them."
            )
        # The Hub opens a program's pull request as a draft.
        return PullRequested(
            repo, number, f"{_HUB}/{repo}/discussions/{number}", done.oid, draft=True
        )

    def mark_ready(self, repo: str, number: int) -> bool:
        from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415

        try:
            self._api.change_discussion_status(
                repo,
                number,
                new_status="open",
                repo_type="model",
                comment="Ready to be merged: opened by LobotoRoboto.",
            )
        except HfHubHTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            _log.warning("A pull request was not marked ready (%s)", status)
            return False
        return True


def pull_request_hub_for(token: str) -> PullRequestHub:
    """The Hub, as the person whose token this is, for a pull request alone."""
    return _PullRequestHub(token)


def _plainly_for(to: str) -> Callable[[Exception], Refused]:
    """What went wrong with the Hub while opening a pull request on `to`, in a sentence a
    person can act on: a pull request's own words, never a posting's. The Hub's own words are
    left out."""

    def plainly(error: Exception) -> Refused:
        status: object = getattr(getattr(error, "response", None), "status_code", None)
        _log.warning("A pull request failed: %s (%s)", type(error).__name__, status)
        if status == 401:
            return Refused(
                "Your sign-in with Hugging Face has run out. Sign in again in the window, then "
                "ask again."
            )
        if status == 403:
            return Refused(
                f"Hugging Face did not let LobotoRoboto open a pull request on {to} in your "
                "name. Sign out in Settings in the window and sign in again, agreeing to what "
                "Hugging Face asks, then ask again. Nothing was opened."
            )
        if status == 404:
            return Refused(
                f"No model repository named {to} was found on Hugging Face that your sign-in "
                "may see. Nothing was opened."
            )
        if status in {409, 412}:
            return Refused(
                f"{to} moved while the pull request was being opened. Nothing was opened. Ask "
                "again: it is checked against where it stands then."
            )
        if status == 429:
            return Refused("Hugging Face is busy right now. Ask again in a minute.")
        return Refused(
            "Hugging Face could not open the pull request right now. Ask again in a while: a "
            "pull request already opened is not opened twice."
        )

    return plainly


def _checked_against(
    hub: PullRequestHub,
    *,
    to: str,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    sent: dict[str, list[str]],
    read_by_all: bool,
    built: Callable[[str], str],
    telling: Telling,
) -> str:
    """What Hugging Face cannot check of a pull request, checked against the repository as
    it is: that it holds the model this one began from, and that each file sent is there as
    it was then. Answers with the commit the pull request is opened from. `built` gives the
    sha256 of a file as this model's history makes it, built only where it is asked for: a
    file there that is exactly this one holds this model's changes already (its pull request
    was merged), which is said as such."""
    telling.say(f"Looking at {to} on Hugging Face")
    plainly = _plainly_for(to)
    history = _waited(lambda: hub.history(to), telling, plainly)
    if history is None:
        raise Refused(
            f"No model repository named {to} was found on Hugging Face that your sign-in may "
            "see. Nothing was opened."
        )
    head, commits, by_all = history
    # The yes said who can read what goes. Where everyone can now and the yes said not, it
    # was not for this.
    if by_all and not read_by_all:
        raise Refused(
            f"Everyone can read {to} now, and the yes was for a repository that only some can. "
            "Nothing was opened. Ask again."
        )
    # The repository holds the very model this one began from where that revision is in its
    # history: a commit's name is the hash of all it holds and of every commit before it.
    if revision not in commits:
        raise Refused(
            f"{to} does not hold the model this one began from: {repo} at {revision[:7]} is not "
            f"in its history. A pull request goes only to a repository whose history holds it. "
            "Nothing was opened."
        )
    telling.go_on()
    # Each file sent has to be there as it was at that revision: the records hold its sha256.
    recorded = {record.path: record.sha256 for record in files}
    there = _waited(lambda: hub.fingerprints(to, head, sorted(sent)), telling, plainly)
    for path in sorted(sent):
        names = sent[path]
        named = names[0] + (f", and {len(names) - 1} more" if len(names) > 1 else "")
        if path not in there:
            raise Refused(
                f"{to} has no {path} now, which holds tensors this model changed ({named}). "
                "Nothing was opened."
            )
        if there[path] is None:
            raise Refused(
                f"Hugging Face records no fingerprint of {path} on {to}, so whether it was "
                f"changed there since {revision[:7]} cannot be told without downloading it. "
                "Nothing was opened."
            )
        if there[path] != recorded.get(path) and there[path] == built(path):
            raise Refused(
                f"{to} holds this model's changes already: {path} there is, byte for byte, the "
                f"file this model's history makes of it ({named}), as after its pull request was "
                "merged. Nothing was opened. A pull brings the model up to that revision "
                "(`examine` with `pull: true`); commits made after it go in a new pull request "
                "then."
            )
        if there[path] != recorded.get(path):
            raise Refused(
                f"On {to}, {path} was changed since {revision[:7]}: it holds tensors this model "
                f"changed ({named}), and a pull request sends the file whole, as this model has "
                "it, so merging it would undo what changed there. Nothing was opened."
            )
    telling.go_on()
    return head


def _log_checked(
    hub: PullRequestHub,
    *,
    to: str,
    head: str,
    log: dict[str, str],
    log_at: str,
    telling: Telling,
) -> None:
    """The files of the log a pull request adds: each a commit's own, none there already
    (each is written once), and the repository where it stood when the app looked."""
    # Which files are there was read at `log_at`: from another head, one might be there now.
    if head != log_at:
        raise Refused(
            f"{to} moved on while the pull request was being made: its log was read at "
            f"{log_at[:7]}, and it stands at {head[:7]} now. Nothing was opened. Ask again."
        )
    if any(LOG_ENTRY.fullmatch(path) is None for path in log):
        raise Refused("A file of the log is lobotoroboto-log/<its commit's hash>.md.")
    if not log:
        return
    there = _waited(lambda: hub.fingerprints(to, head, sorted(log)), telling, _plainly_for(to))
    if there:
        raise Refused(
            f"{to} holds the log's file of a commit this pull request would add already "
            f"({sorted(there)[0]}): each is written once. Nothing was opened. Ask again."
        )


def open_pull_request(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
    to: str,
    title: str,
    description: str,
    log: dict[str, str],
    log_at: str,
    read_by_all: bool,
    hub: PullRequestHub,
    telling: Telling,
) -> PullRequested:
    """Opens a pull request on `to` with the files of the model that its commits changed,
    as its history has them, and the files of the repository's own log (`LOG_FOLDER`) for
    its commits that it does not hold yet, and nothing else of it: the repository's own card
    stays as it is. Refused,
    in a sentence, where `to` does not hold the model this one began from, where a file sent
    was changed there since, so that merging would undo that, or where the repository moved
    on from the revision its log was read at, or where a file of the log is there already:
    each is written once."""
    if not overlays:
        raise Refused("Nothing was changed in this model. There is nothing to send.")
    folder = store.originals(repo, revision)
    if store.is_mounted(repo, revision):
        folder = store.view(repo, revision, files)
    elif not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    held = _held_in(folder, files)
    sent: dict[str, list[str]] = {}
    for overlay in overlays:
        where = held.get(overlay.name)
        if where is None:
            raise Refused(
                f"The records name a changed tensor the model does not have: {overlay.name}."
            )
        sent.setdefault(where, []).append(overlay.name)

    into = Path(tempfile.mkdtemp(prefix="lobotoroboto-pull-request-"))
    made: list[str] = []

    def build_once() -> list[str]:
        if not made:
            telling.say("Making the changed files as the model's history has them")
            made.extend(
                build(
                    store,
                    repo=repo,
                    revision=revision,
                    files=files,
                    overlays=overlays,
                    into=into,
                    telling=telling,
                )
            )
        return made

    def built(path: str) -> str:
        build_once()
        goes = inside(into, path)
        return sha256_of(goes) if goes.is_file() and not goes.is_symlink() else ""

    try:
        head = _checked_against(
            hub,
            to=to,
            repo=repo,
            revision=revision,
            files=files,
            sent=sent,
            read_by_all=read_by_all,
            built=built,
            telling=telling,
        )
        _log_checked(hub, to=to, head=head, log=log, log_at=log_at, telling=telling)

        # Sent twice, it is the same pull request: a log only grows, so its title names it.
        already = _waited(lambda: hub.open_already(to, title), telling, _plainly_for(to))
        if already is not None:
            telling.say(f"The pull request is open already: #{already.number}")
            return _made_ready(hub, already, telling, new=False)

        written = build_once()
        rewritten = [path for path in written if not (into / path).is_symlink()]
        # A shrink rewrites what is no weight file, renumbering the layers: never sent so.
        if any(not path.endswith(".safetensors") for path in rewritten):
            raise Refused(
                "A shrink stands in this model: its files are not the repository's files with "
                "some tensors changed. It is pushed to a repository of your own, not as a pull "
                "request. Nothing was opened."
            )
        for path in written:
            if (into / path).is_symlink():
                (into / path).unlink()
        # The log travels with the model: a file for each commit that is not there yet.
        for path, text in sorted(log.items()):
            goes = inside(into, path)
            goes.parent.mkdir(parents=True, exist_ok=True)
            goes.write_text(text, encoding="utf-8")
        telling.go_on()
        telling.say(f"Opening a pull request on {to}")
        opened = _waited(
            lambda: hub.open_pull_request(
                to, into, title=title, description=description, parent=head
            ),
            telling,
            _plainly_for(to),
        )
        if opened.repo != to or len(opened.head) != 40:
            raise Refused(
                "Hugging Face opened the pull request, and did not say where it holds it."
            )
        return _made_ready(hub, opened, telling, new=True)
    finally:
        shutil.rmtree(into, ignore_errors=True)


def _made_ready(
    hub: PullRequestHub, opened: PullRequested, telling: Telling, *, new: bool
) -> PullRequested:
    """The pull request, marked ready where it is a draft: the Hub opens a program's pull
    request as a draft, which nobody can merge. Where marking it is refused, it stays a draft,
    and that is said: it has to be marked ready on Hugging Face before it can be merged. "Opened"
    is said of a new one only once it is ready."""
    was = opened.draft
    if was:
        telling.say(f"Marking #{opened.number} ready to be merged")
        ready = _waited(
            lambda: hub.mark_ready(opened.repo, opened.number), telling, _plainly_for(opened.repo)
        )
        opened = replace(opened, draft=not ready)
    if opened.draft:
        telling.say(
            f"#{opened.number} on {opened.repo} is a draft: Hugging Face did not let LobotoRoboto "
            "mark it ready. Mark it ready there before it can be merged."
        )
    elif new:
        telling.say(f"Opened #{opened.number} on {opened.repo}")
    elif was:
        telling.say(f"#{opened.number} is ready to be merged now")
    return opened


# ---------------------------------------------------------------------------------------
# A pull: bringing a model up to a newer revision of its repository on the Hub (docs/design.md,
# "Git for weights"). Offered only where it is true without mixing numbers: every weights file of
# the new revision is either the old revision's own, or exactly the file this model's history
# makes of it (its pull request was merged). Then the model as its history has it is, byte for
# byte, the new revision with what is left laid over: nothing of its weights changes. Whatever
# else changed is said, and not offered yet.


@dataclass(frozen=True)
class Unexplained:
    """A weights file the new revision changed otherwise than this model did: its path, and
    the tensors this model's commits changed in it (none: only others changed it)."""

    path: str
    tensors: tuple[str, ...]


@dataclass(frozen=True)
class PullChecked:
    """What a pull would be: the tensors whose change the new revision now holds as its
    own, the tensors that stay laid over it, and each file it cannot explain."""

    merged: tuple[str, ...]
    kept: tuple[str, ...]
    unexplained: tuple[Unexplained, ...]
    # Whether the new revision's files were made ready in the store from the old one's and
    # this model's own, checked against the Hub's fingerprints (not where they are mounted).
    stored: bool


def _store_revision(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    made: Callable[[str], Path],
    telling: Telling,
) -> None:
    """Makes a revision's files ready in the store from bytes already here, whole or not at
    all, and checks every one against its sha256 as the Hub records it."""
    target = store.originals(repo, revision)
    if not target.is_dir():
        telling.say("Making the new revision's files ready")
        making = Path(tempfile.mkdtemp(prefix="new-", dir=store.root))
        for record in files:
            goes = inside(making, record.path)
            goes.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(made(record.path).resolve(), goes)
        check_files(making, files)
        target.parent.mkdir(parents=True, exist_ok=True)
        making.rename(target)
    check_files(target, files)


def check_pull(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
    to_revision: str,
    to_files: Sequence[FileRecord],
    telling: Telling,
) -> PullChecked:
    """Compares each weights file of the new revision, by the sha256 the Hub records of it,
    with the old revision's and with what this model's history makes of it. Where all is
    explained and the store is the engine's own, the new revision's files are made there
    from those very bytes and checked against the Hub's fingerprints, so that nothing is
    downloaded. Files other than weights are compared by the app, by git's own names."""
    folder = store.originals(repo, revision)
    if store.is_mounted(repo, revision):
        folder = store.view(repo, revision, files)
    elif not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    old = {record.path: record for record in files}
    new = {record.path: record for record in to_files}
    if set(old) != set(new):
        raise Refused(
            "The new revision does not hold the same files as the one this model was cloned "
            "at. A pull is offered only where it does."
        )
    held = _held_in(folder, files)
    by_file: dict[str, list[str]] = {}
    for overlay in overlays:
        where = held.get(overlay.name)
        if where is None:
            raise Refused(
                f"The records name a changed tensor the model does not have: {overlay.name}."
            )
        by_file.setdefault(where, []).append(overlay.name)
    into = Path(tempfile.mkdtemp(prefix="lobotoroboto-pull-"))
    try:
        telling.say("Making the model's changed files as its history has them")
        written = build(
            store,
            repo=repo,
            revision=revision,
            files=files,
            overlays=overlays,
            into=into,
            telling=telling,
        )
        rewritten = {path for path in written if not (into / path).is_symlink()}
        if any(not path.endswith(".safetensors") for path in rewritten):
            raise Refused(
                "A shrink stands in this model: its files are not the repository's files with "
                "some tensors changed. It cannot be pulled."
            )
        merged: list[str] = []
        kept: list[str] = []
        unexplained: list[Unexplained] = []
        # The files the newer revision holds as this model's history made them.
        built: set[str] = set()
        for path in sorted(new):
            mine = tuple(sorted(by_file.get(path, [])))
            if new[path].sha256 == old[path].sha256:
                kept += mine
                continue
            telling.go_on()
            if path in rewritten and sha256_of(into / path) == new[path].sha256:
                merged += mine
                built.add(path)
                continue
            unexplained.append(Unexplained(path, mine))
        stored = not unexplained and not store.is_mounted(repo, revision)
        if stored:
            _store_revision(
                store,
                repo=repo,
                revision=to_revision,
                files=to_files,
                made=lambda path: into / path if path in built else inside(folder, path),
                telling=telling,
            )
        return PullChecked(tuple(merged), tuple(kept), tuple(unexplained), stored)
    finally:
        shutil.rmtree(into, ignore_errors=True)
