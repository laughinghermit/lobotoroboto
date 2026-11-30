"""A pull that brings in what others merged (docs/design.md, "Git for weights").

A model stands on one revision of its repository on the Hub, with its own commits laid over
it. Others may merge their work into that repository since. A pull moves the model to the
newer revision: what that revision changed comes in whole, and this model's own commits stay
laid over it where the new revision left their tensors alone. Numbers are never mixed.

To tell which tensors the newer revision changed, the engine reads its files, which come
from the Hub as a model's files do: only the configuration, the tokenizer and the
safetensors weights, never code. Tensor by tensor and by fingerprint it then says:

- which tensors only the newer revision changed (they come in whole: the job stages them,
  and the full check-up decides);
- which of this model's own changes the revision now holds as its own (byte for byte);
- which of them it left alone (they stay laid over);
- which of them it changed to anything else: a collision, refused before anything is asked.

The rule for the files that are not weights: whatever the engine reads to open or ask the
model must be as it was, or the tests of this model's commits would no longer measure the
same model. So a changed tokenizer, chat format or index of the weights is refused in a
sentence, and so is a changed configuration, unless only the version of the library that
wrote it differs. `generation_config.json` holds the defaults others sample with; the engine
never reads it, and it comes along. The card and every other file of the repository are no
part of the model's files, and are not read at all.

A different set of files, or tensors of other names, formats or shapes, is refused.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import safetensors
import torch

from lobotoroboto_engine.hub import git_blob_of
from lobotoroboto_engine.image.pipeline import addressed
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.opening import read_header
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files, inside, sha256_of
from lobotoroboto_engine.work import Telling

_open = cast(Any, safetensors.safe_open)

# What a configuration may differ in and still be the same model: the version of the library
# that wrote it down.
_UNREAD_IN_CONFIG = frozenset({"transformers_version", "_diffusers_version"})
# The settings files that are read as a configuration is: a model's, an image model's index,
# and each of its parts' (`image/pipeline.py`).
_CONFIGS = frozenset({"config.json", "scheduler_config.json", "model_index.json"})
# The one file that comes along changed: the engine never reads it.
_COMES_ALONG = frozenset({"generation_config.json"})
# What each file the engine reads holds, in the sentence that refuses a change of it.
_HOLDS = {
    "config.json": "how the model is built",
    "tokenizer.json": "how the model reads and writes text",
    "tokenizer_config.json": "how the model reads and writes text",
    "special_tokens_map.json": "how the model reads and writes text",
    "chat_template.jinja": "how the model is asked in chat",
    "model.safetensors.index.json": "where the model's tensors lie",
    "diffusion_pytorch_model.safetensors.index.json": "where the model's tensors lie",
    "model_index.json": "which parts the model is made of",
    "scheduler_config.json": "the model's schedule of noise",
    "vocab.json": "how the model reads text",
    "merges.txt": "how the model reads text",
}
# The most tensors a pull brings in at once: what one change may stage (server.py,
# `MOST_STAGED`, and the records' `MOST_TENSORS`).
MOST_COMING = 1024


@dataclass(frozen=True)
class Listed:
    """One file of the newer revision as the Hub records it: the sha256 of a large file,
    and git's own name for every file."""

    path: str
    size: int
    sha256: str | None
    blob: str | None


@dataclass(frozen=True)
class Collision:
    """A tensor one of this model's commits changed that the newer revision changed to
    something else."""

    tensor: str


@dataclass(frozen=True)
class PullCompared:
    """What a pull to the newer revision would be.

    `files` are its files with their sha256, as the model's own files would be after it.
    `coming` are the tensors only it changed, each kept in the store under its fingerprint.
    `merged` are this model's changes it holds as its own, `kept` those it left alone, and
    `collisions` those it changed otherwise. `outside` counts the tensors coming in that lie
    in no layer. `stored`: its files are ready in the store, checked.
    """

    files: tuple[FileRecord, ...]
    coming: tuple[Changed, ...]
    merged: tuple[str, ...]
    kept: tuple[str, ...]
    collisions: tuple[Collision, ...]
    stored: bool


# Fetches one file of the newer revision into a folder, at its path there.
type Fetcher = Callable[[str, Path], None]


def hub_fetcher(repo: str, revision: str, token: str | None) -> Fetcher:
    """The Hub's own download of one file of one revision. The person's token is sent only
    where it is handed: where the engine is a job in their own account (`compare`)."""

    def fetch(path: str, into: Path) -> None:
        from huggingface_hub import (  # noqa: PLC0415
            hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  (the library's own types)
        )
        from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415

        try:
            cast(Any, hf_hub_download)(
                repo,
                path,
                revision=revision,
                local_dir=into,
                token=token if token is not None else False,
            )
        except HfHubHTTPError as error:
            raise Refused(
                f"{path} of {repo} at {revision[:7]} could not be fetched with your access."
            ) from error

    return fetch


def _is_the_one(path: Path, file: Listed) -> bool:
    if path.stat().st_size != file.size:
        return False
    if file.sha256 is not None:
        return sha256_of(path) == file.sha256
    return file.blob is not None and git_blob_of(path) == file.blob


def _same_config(old: Path, new: Path) -> bool:
    """Whether two configurations say the same model, the library's version left aside."""

    def read(path: Path) -> object:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(loaded, dict):
            return None
        held = cast(dict[str, object], loaded)
        return {key: value for key, value in held.items() if key not in _UNREAD_IN_CONFIG}

    was = read(old)
    return was is not None and was == read(new)


def _refused_file(repo: str, to: str, path: str) -> Refused:
    holds = _HOLDS.get(path.rsplit("/", 1)[-1], "part of the model")
    return Refused(
        f"{repo} at {to[:7]} changed {path}, which holds {holds}: the tests of this model's "
        "commits would no longer measure the same model, so a pull is not offered where it "
        "changed. Nothing was asked."
    )


def _same_bytes(one: torch.Tensor, other: torch.Tensor) -> bool:
    """Whether two tensors of one format and shape hold the very same bytes."""
    a = one.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    b = other.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(a, b)


def _changed_tensors(
    repo: str, to: str, path: str, old: Path, new: Path
) -> list[tuple[str, torch.Tensor]]:
    """The tensors of one weights file the newer revision holds otherwise, each as it holds
    it. Tensors of other names, formats or shapes are refused."""
    was, now = read_header(old), read_header(new)
    for name in sorted(set(was) | set(now)):
        one, other = was.get(name), now.get(name)
        if (
            one is None
            or other is None
            or one.get("dtype") != other.get("dtype")
            or one.get("shape") != other.get("shape")
        ):
            raise Refused(
                f"{repo} at {to[:7]} holds tensors of other names or shapes in {path} than this "
                f"model ({name}, among them): a pull is offered only where every tensor keeps its "
                "name, its format and its shape. Nothing was asked."
            )
    changed: list[tuple[str, torch.Tensor]] = []
    with _open(old, framework="pt") as before, _open(new, framework="pt") as after:
        for name in sorted(now):
            then = cast(torch.Tensor, before.get_tensor(name))
            since = cast(torch.Tensor, after.get_tensor(name))
            if not _same_bytes(then, since):
                changed.append((name, since))
    return changed


def _gathered(
    folder: Path,
    making: Path,
    old: dict[str, FileRecord],
    new: dict[str, Listed],
    *,
    ready: bool,
    fetch: Fetcher,
    telling: Telling,
    at: str,
) -> list[str]:
    """Puts the newer revision's files into `making` (fetching only what changed), checks
    each against what the Hub records, and answers with the paths that differ."""
    differ: list[str] = []
    for path in sorted(new):
        listed = new[path]
        if not ready:
            if listed.sha256 is not None and listed.sha256 == old[path].sha256:
                goes = inside(making, path)
                goes.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(inside(folder, path).resolve(), goes)
                continue
            telling.say(f"Fetching {path} of the newer revision")
            fetch(path, making)
        placed = inside(making, path)
        if not (placed.is_file() and _is_the_one(placed, listed)):
            placed.unlink(missing_ok=True)
            raise Refused(
                f"{path} of {at} arrived with bytes that are not the ones Hugging Face "
                "records. It was thrown away. Nothing was asked."
            )
        if sha256_of(placed) != old[path].sha256:
            differ.append(path)
        telling.go_on()
    return differ


@dataclass
class _Sorted:
    coming: list[tuple[str, torch.Tensor]]
    merged: list[str]
    collisions: list[Collision]
    changed: set[str]


def _sorted(
    repo: str,
    to: str,
    *,
    differ: Sequence[str],
    weights: frozenset[str],
    folder: Path,
    making: Path,
    held: dict[str, str],
    telling: Telling,
) -> _Sorted:
    """Each tensor the newer revision changed, in the files whose tensors a change names:
    one that comes in, one of this model's own changes it holds as its own, or a
    collision."""
    found = _Sorted([], [], [], set())
    for path in differ:
        if path not in weights:
            continue
        telling.say(f"Comparing the tensors of {path}")
        for name, now in _changed_tensors(
            repo, to, path, inside(folder, path), inside(making, path)
        ):
            found.changed.add(name)
            mine = held.get(name)
            if mine is None:
                found.coming.append((name, now))
            elif tensors.sha256_of_tensor(now) == mine:
                found.merged.append(name)
            else:
                found.collisions.append(Collision(name))
            telling.go_on()
    return found


def _refuse_what_is_read(
    repo: str,
    to: str,
    differ: Sequence[str],
    *,
    weights: frozenset[str],
    folder: Path,
    making: Path,
) -> None:
    """The files that are not the weights a change names: each the engine reads has to be
    as it was. Of an image model, that is every part's weights but its denoiser's."""
    for path in differ:
        name = path.rsplit("/", 1)[-1]
        if path in weights or name in _COMES_ALONG:
            continue
        if path.endswith(".safetensors"):
            part = path.split("/", 1)[0]
            raise Refused(
                f"{repo} at {to[:7]} changed {path}, the weights of its {part}: LobotoRoboto "
                "changes an image model's denoiser alone, so a pull is offered only where its "
                "other parts are as they were. Nothing was asked."
            )
        if name in _CONFIGS and _same_config(inside(folder, path), inside(making, path)):
            continue
        raise _refused_file(repo, to, path)


def compare(
    store: LocalStore,
    *,
    repo: str,
    revision: str,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
    to_revision: str,
    to_files: Sequence[Listed],
    fetch: Fetcher,
    telling: Telling,
) -> PullCompared:
    """Reads the newer revision's files and compares them with the revision this model
    stands on, tensor by tensor, and with this model's own changes. Where nothing collides,
    its files are made ready in the store and the tensors that come in are kept there."""
    folder = store.originals(repo, revision)
    if store.is_mounted(repo, revision):
        folder = store.view(repo, revision, files)
    elif not folder.is_dir():
        raise Refused(f"{repo} has not been fetched yet.")
    old = {record.path: record for record in files}
    new = {each.path: each for each in to_files}
    if set(old) != set(new):
        raise Refused(
            f"{repo} at {to_revision[:7]} does not hold the same files as the revision this "
            "model stands on. A pull is offered only where it does. Nothing was asked."
        )
    target = store.originals(repo, to_revision)
    mounted = store.is_mounted(repo, to_revision)
    ready = target.is_dir() or mounted
    if mounted:
        target = store.view(repo, to_revision, [FileRecord(e.path, e.size, "") for e in to_files])
    if not ready:
        store.root.mkdir(parents=True, exist_ok=True)
    making = target if ready else Path(tempfile.mkdtemp(prefix="pull-", dir=store.root))
    try:
        at = f"{repo} at {to_revision[:7]}"
        differ = _gathered(
            folder, making, old, new, ready=ready, fetch=fetch, telling=telling, at=at
        )
        weights = frozenset(record.path for record in addressed(folder, files))
        _refuse_what_is_read(
            repo, to_revision, differ, weights=weights, folder=folder, making=making
        )
        held = {each.name: each.sha256 for each in overlays}
        found = _sorted(
            repo,
            to_revision,
            differ=differ,
            weights=weights,
            folder=folder,
            making=making,
            held=held,
            telling=telling,
        )
        if len(found.coming) > MOST_COMING and not found.collisions:
            raise Refused(
                f"{at} changed {len(found.coming)} tensors this model did not: a pull brings "
                f"in at most {MOST_COMING} at once for now. Nothing was asked."
            )
        records = tuple(
            FileRecord(path, new[path].size, sha256_of(inside(making, path)))
            for path in sorted(new)
        )
        coming: list[Changed] = []
        # Stored only where something comes in, and nothing collides: else nothing is asked.
        keeps = not found.collisions and bool(found.coming)
        if keeps:
            for name, now in found.coming:
                after = tensors.keep(store, now)
                coming.append(
                    Changed(name, after, tensors.name_of_format(now.dtype), tuple(now.shape))
                )
            if not ready:
                check_files(making, records)
                target.parent.mkdir(parents=True, exist_ok=True)
                making.rename(target)
        return PullCompared(
            files=records,
            coming=tuple(coming),
            merged=tuple(sorted(found.merged)),
            kept=tuple(sorted(name for name in held if name not in found.changed)),
            collisions=tuple(found.collisions),
            stored=keeps and not mounted,
        )
    finally:
        if not ready and making.exists():
            shutil.rmtree(making, ignore_errors=True)
