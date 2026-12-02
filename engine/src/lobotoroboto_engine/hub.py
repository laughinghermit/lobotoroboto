"""The one place that reaches the Hugging Face Hub.

A model comes in by its name, at one exact revision. Only its configuration, its tokenizer
and its safetensors weights are fetched, never a pickled file; and a model that only its own
code opens has that code fetched too (`runs_own_code`). Every file is checked against what
the Hub itself records for it.

Where the engine is a computer's own, only public models are opened, and no token is ever
sent: not one that is given, and not the one a person's own `hf` login keeps on this
computer. Where it runs as a job in a person's own Hugging Face account, that job mounts the
model from the Hub with the person's own access, and the person's token is used for one
thing: to read what the Hub records of the model that is mounted, so that a gated or
private model is checked as a public one is. Nothing of the model is ever fetched with it.
The one other use is a pull's (pulling.py): there the newer revision of the very repository
the job mounts is fetched with the person's own access, its wanted files alone.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from huggingface_hub import (
    HfApi,
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  (the library's own types)
)
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    SafetensorsParsingError,
)
from huggingface_hub.hf_api import ModelInfo

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.language import quantized
from lobotoroboto_engine.language.families import (
    about,
    family_of,
    layers_of,
    measured,
    needs_own_code,
    read_config,
)
from lobotoroboto_engine.language.whole import SAID, opened_whole, text_kind
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files, inside, sha256_of

# What is said of a gated or private model where nobody's own access opens it.
GATED_OR_PRIVATE = (
    "Gated and private models are opened only where the engine runs in your own "
    "Hugging Face account."
)

# The only files that are ever fetched. The weights are `model.safetensors`, or its parts.
_SMALL = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",  # where newer models keep their chat format
    "chat_template.json",  # where a model that also reads images keeps its processor's
    "model.safetensors.index.json",
    # A model that also reads images keeps how it reads them here: plain settings, posted
    # with it so that the posted model is the whole model again. The engine reads none.
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    # The words of a tokenizer kept the older way, as BERT's and Whisper's are: a recipe reads them.
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "added_tokens.json",
    "normalizer.json",
    # A SentencePiece tokenizer's words, as T5's, Llama's first and SpeechT5's are kept, and
    # as XLM-RoBERTa's, NLLB's and mBART's, DeBERTa's and Marian's, one for each language.
    "spiece.model",
    "tokenizer.model",
    "spm_char.model",
    "sentencepiece.bpe.model",
    "spm.model",
    "source.spm",
    "target.spm",
)
# The weights are `model.safetensors`, or its parts, named as the library names them or, as
# Qwen 3.5's own repositories name them, `model.safetensors-00001-of-00001.safetensors`.
_WEIGHTS = re.compile(
    r"model(-\d{5,6}-of-\d{5,6})?\.safetensors|model\.safetensors-\d{5,6}-of-\d{5,6}\.safetensors"
)
# A model's own code: a file of Python at the top of its repository, as the library reads it
# (it finds a model's code, and the files that code imports, beside its configuration).
# Fetched only for a model that only its own code opens. Nothing compiled is ever fetched.
CODE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.py")
# A file of weights that a model's index names, at the top of its repository, as Apertus
# 1.5's are named (`model-apertus-model-00001-of-00004.safetensors`).
INDEXED = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors")
_INDEX = "model.safetensors.index.json"
# The largest index that is read: a model of a trillion parameters has one of a few MB.
_LARGEST_INDEX = 50 * 1024 * 1024


@dataclass(frozen=True)
class Listed:
    """One file as the Hub lists it at a revision."""

    path: str
    size: int
    sha256: str | None  # the Hub records a sha256 for large files only
    blob: str  # git's own name for the file's bytes, which the Hub records for every file


@dataclass(frozen=True)
class Entry:
    """A file at the top of a repository, by its path and size."""

    path: str
    size: int


# The most files and folders at the top of a repository that a look names, and the largest
# configuration it hands on as it is.
MOST_ENTRIES = 200
LARGEST_SETTINGS = 200_000


@dataclass(frozen=True)
class Facts:
    """The raw facts of a model that an agent writes a recipe from, for any kind of model
    (the owner's word, 2026-11-30): its configuration file as it is (`config.json`, or a
    pipeline's `model_index.json`), how many of its parameters are stored in each number
    format, as the Hub counts them, and the files and folders at the top of its repository.
    What is made of them (the classes it names, the configuration trimmed) is the tools' to say."""

    configuration: str | None
    settings: dict[str, object] | None
    formats: dict[str, int]
    repository: tuple[Entry, ...]
    folders: tuple[str, ...]


def facts_of(
    listing: Sequence[Listed],
    formats: Mapping[str, int] | None,
    folder: Path | None,
) -> Facts:
    """A model's raw facts, from its listing on the Hub and its configuration file where it
    was fetched into `folder` (a pipeline's index first). A configuration larger than a look
    hands on, or one that cannot be read, is left out."""
    top = sorted((each for each in listing if "/" not in each.path), key=lambda each: each.path)
    folders = sorted({each.path.split("/", 1)[0] for each in listing if "/" in each.path})
    configuration: str | None = None
    settings: dict[str, object] | None = None
    for name in (pipelines.INDEX, "config.json"):
        path = None if folder is None else folder / name
        if path is None or not path.is_file():
            continue
        configuration = name
        try:
            if path.stat().st_size <= LARGEST_SETTINGS:
                read: object = json.loads(path.read_text(encoding="utf-8"))
                settings = cast(dict[str, object], read) if isinstance(read, dict) else None
        except (OSError, ValueError):
            settings = None
        break
    return Facts(
        configuration=configuration,
        settings=settings,
        formats={str(key): int(value) for key, value in (formats or {}).items()},
        repository=tuple(Entry(each.path, each.size) for each in top[:MOST_ENTRIES]),
        folders=tuple(folders[:MOST_ENTRIES]),
    )


@dataclass(frozen=True)
class Look:
    """What is known of a model before its weights are fetched."""

    repo: str
    revision: str
    license: str | None
    gated: bool
    files: tuple[Listed, ...]
    size: int
    parameters: int | None
    family: str | None
    why_not: str | None
    # Whether the engine has been measured on the model's family, or opens it by its
    # structure alone; and one sentence that says which, and what was measured.
    measured: bool = False
    about_the_family: str | None = None
    # How many layers its configuration says it has. Nothing where it does not say so.
    layers: int | None = None
    # Where the model also reads images or sound: that LobotoRoboto works on its language
    # model alone and leaves the rest as it is. Left out for every other model.
    language_model_only: str | None = only_where_said()
    # Where only the model's own code opens it: true, and its code files are among `files`.
    # A plain fact, kept in the model's record. Left out for every other model.
    runs_own_code: bool | None = only_where_said()
    # What kind of model it is, where it is not a language model: "image", for a model that
    # makes pictures from words (text to image). Left out for a language model.
    kind: str | None = only_where_said()
    # For a pipeline, how many of `parameters` (every part's, read from each file's header)
    # are its denoiser's: the part a change trains, which computes as it is stored, while the
    # others compute in half precision on a GPU that computes in it. Left out for any other
    # model, and where the headers could not be read.
    denoiser_parameters: int | None = only_where_said()
    # The raw facts an agent writes a recipe from: left out where the Hub could not be read.
    facts: Facts | None = only_where_said()  # noqa: RUF009  (a frozen dataclass, never shared)

    @property
    def can_open(self) -> bool:
        return self.why_not is None


def any_kind(config: Mapping[str, object]) -> str:
    """The kind of a model, for any model a recipe can train: its family where it is a
    language model the library writes text with, and otherwise its own kind as its
    configuration names it. Only what cannot be read at all is refused."""
    try:
        return family_of(config)
    except Refused:
        quantized.refuse_what_is_not_opened(config)
        kind = config.get("model_type")
        if not isinstance(kind, str) or not kind:
            raise
        return kind


def wanted(
    listing: Sequence[Listed], *, own_code: bool = False, indexed: frozenset[str] = frozenset()
) -> tuple[Listed, ...]:
    """Of everything a repository holds, the few files that are fetched: with `own_code`,
    for a model that only its own code opens, its code files as well; and the files of
    weights its index names (`indexed`), whatever they are called."""
    return tuple(
        file
        for file in listing
        if file.path in _SMALL
        or _WEIGHTS.fullmatch(file.path)
        or (file.path in indexed and INDEXED.fullmatch(file.path))
        or (own_code and CODE.fullmatch(file.path))
    )


def _indexed(
    repo: str, revision: str, listing: Sequence[Listed], store: LocalStore
) -> frozenset[str]:
    """The files of weights a model's index names, its index fetched (a small file) where
    it has one."""
    index = next((file for file in listing if file.path == _INDEX), None)
    if index is None:
        return frozenset()
    return indexed_in(
        _fetch_one(
            repo,
            revision,
            index,
            store.originals(repo, revision),
            fetchable=not store.is_mounted(repo, revision),
        )
    )


def indexed_in(path: Path) -> frozenset[str]:
    """The files of weights a model's index names, read as plain data. Nothing where it
    cannot be read."""
    try:
        if path.stat().st_size > _LARGEST_INDEX:
            return frozenset()
        said: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    found = cast(dict[str, object], said).get("weight_map") if isinstance(said, dict) else None
    if not isinstance(found, dict):
        return frozenset()
    return frozenset(str(each) for each in cast(dict[str, object], found).values())


def git_blob_of(path: Path) -> str:
    """Git's name for a file's bytes: the sha1 of a short header and the bytes."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _model_info(repo: str, revision: str | None, own: str | None) -> ModelInfo:
    """What the Hub records of a model, read with the person's own token only where it is
    handed (a mounted model), and with none anywhere else."""
    try:
        return HfApi().model_info(
            repo, revision=revision, files_metadata=True, token=own if own is not None else False
        )
    except GatedRepoError as error:
        raise Refused(GATED_OR_PRIVATE) from error
    except RepositoryNotFoundError as error:
        raise Refused(f"No public model named {repo} was found on Hugging Face.") from error
    except RevisionNotFoundError as error:
        raise Refused(f"{repo} has no revision {revision}.") from error
    except HfHubHTTPError as error:
        raise Refused(f"Hugging Face did not answer for {repo}. Try again later.") from error


def look(
    repo: str, store: LocalStore, revision: str | None = None, token: str | None = None
) -> Look:
    """Looks at a model on the Hub: its exact revision, its files, its license, whether it
    can be opened here. Fetches its small configuration file and nothing else.

    The person's `token` is used only for a revision that is mounted here: a job in their
    own account mounted it with their own access. Anywhere else it is not sent at all."""
    own = (
        token
        if token is not None and revision is not None and store.is_mounted(repo, revision)
        else None
    )
    info = _model_info(repo, revision, own)
    if info.sha is None:
        raise Refused(f"Hugging Face did not name a revision for {repo}.")
    listing = tuple(
        Listed(
            path=sibling.rfilename,
            size=sibling.size or 0,
            sha256=sibling.lfs.sha256 if sibling.lfs else None,
            blob=sibling.blob_id or "",
        )
        for sibling in info.siblings or []
    )
    gated = bool(info.gated)
    license_name = info.card_data.get("license") if info.card_data else None
    parameters = info.safetensors.total if info.safetensors else None
    formats = info.safetensors.parameters if info.safetensors else None
    if pipelines.is_image_model(file.path for file in listing):
        return _look_at_an_image_model(
            repo,
            info.sha,
            listing,
            store,
            gated=gated,
            refused=GATED_OR_PRIVATE if gated and own is None else None,
            license_name=license_name if isinstance(license_name, str) else None,
            parameters=parameters,
            formats=formats,
            token=own,
        )
    nothing: frozenset[str] = frozenset()
    indexed = nothing if gated and own is None else _indexed(repo, info.sha, listing, store)
    files = wanted(listing, indexed=indexed)

    family: str | None = None
    layers: int | None = None
    why_not: str | None = None
    alone: str | None = None
    own_code: bool | None = None
    # Where its configuration was fetched: none for a model nobody's own access opens.
    read_in: Path | None = None
    loose = any(each.path.endswith(".safetensors") and "/" not in each.path for each in listing)
    if gated and own is None:
        why_not = GATED_OR_PRIVATE
    elif loose and not any(each.path == "config.json" for each in listing):
        why_not = NO_CONFIGURATION
    elif not any(file.path.endswith(".safetensors") for file in files):
        why_not = (
            "This model has no weights in safetensors at the top of its repository, where the "
            "library reads them, so it is not opened."
        )
    else:
        folder = store.originals(repo, info.sha)
        _fetch_one(
            repo,
            info.sha,
            next(f for f in files if f.path == "config.json"),
            folder,
            fetchable=not store.is_mounted(repo, info.sha),
        )
        read_in = folder
        try:
            config = read_config(folder)
            family = any_kind(config)
            layers = layers_of(config)
            if needs_own_code(config):
                own_code = True
                files = wanted(listing, own_code=True, indexed=indexed)
            elif text_kind(config) is not None or opened_whole(config):
                alone = SAID
        except Refused as refusal:
            why_not = refusal.reason

    return Look(
        repo=repo,
        revision=info.sha,
        license=license_name if isinstance(license_name, str) else None,
        gated=gated,
        files=files,
        size=sum(file.size for file in files),
        parameters=parameters,
        family=family,
        why_not=why_not,
        measured=family is not None and measured(family) is not None,
        about_the_family=about(family) if family is not None else None,
        layers=layers,
        language_model_only=alone,
        runs_own_code=own_code,
        facts=facts_of(listing, formats, read_in),
    )


# What is said of a repository of weights with no configuration beside them, as a single
# file is.
NO_CONFIGURATION = (
    "This repository holds weights with no configuration beside them (no config.json, nor "
    "an image model's model_index.json), as a single file made for ComfyUI or A1111 is: the "
    "library opens a model from its configuration, so it is not opened."
)


# What is said of an image model before its weights are fetched.
ABOUT_IMAGE_MODELS = (
    "This is an image or video model (text to image, or to video), opened by diffusers. It is "
    "fine-tuned with LoRA on its denoiser, from pictures or clips and their captions on the "
    "Hub; each training is still checked before and after, on what is held back from it."
)


def _look_at_an_image_model(
    repo: str,
    revision: str,
    listing: Sequence[Listed],
    store: LocalStore,
    *,
    gated: bool,
    refused: str | None,
    license_name: str | None,
    parameters: int | None,
    formats: Mapping[str, int] | None = None,
    token: str | None = None,
) -> Look:
    """What is known of an image model before its weights are fetched: its
    `model_index.json` is fetched, a small file, and read as plain data, and each of its
    files of weights' header, for how many parameters its parts hold (`parts_counted`)."""
    files: tuple[Listed, ...] = ()
    kind: str | None = None
    why_not = refused
    counted: tuple[int, int] | None = None
    read_in: Path | None = None
    if why_not is None:
        index = next(file for file in listing if file.path == pipelines.INDEX)
        folder = store.originals(repo, revision)
        _fetch_one(repo, revision, index, folder, fetchable=not store.is_mounted(repo, revision))
        read_in = folder
        try:
            pipeline = pipelines.index_of(folder)
            pipeline.denoiser  # noqa: B018  (refuses a pipeline with no denoiser)
            files = pipelines.wanted(listing, pipeline)
            kind = pipeline.kind
            why_not = pipelines.not_trained(pipeline)
            counted = parts_counted(repo, revision, files, pipeline.denoiser.slot, token)
        except Refused as refusal:
            why_not = refusal.reason
    return Look(
        repo=repo,
        revision=revision,
        license=license_name,
        gated=gated,
        files=files,
        size=sum(file.size for file in files),
        parameters=parameters if counted is None else counted[0],
        family=kind,
        why_not=why_not,
        denoiser_parameters=None if counted is None else counted[1],
        measured=False,
        about_the_family=ABOUT_IMAGE_MODELS if why_not is None else None,
        kind="image",
        # Where only its own code opens it, that code is among its files, run as published.
        runs_own_code=True if any(file.path.endswith(".py") for file in files) else None,
        facts=facts_of(listing, formats, read_in),
    )


def parts_counted(
    repo: str, revision: str, files: Sequence[Listed], denoiser: str, token: str | None
) -> tuple[int, int] | None:
    """How many parameters a pipeline's parts hold together, and how many of them its
    denoiser's (the files in its folder), from each of its files of weights' header alone:
    a range of its first bytes, as the Hub allows, never its weights. The Hub's own count of a
    pipeline is its denoiser's alone. Nothing where a header could not be read."""
    api = HfApi()
    every = there = 0
    for file in files:
        if not file.path.endswith(".safetensors"):
            continue
        try:
            said = api.parse_safetensors_file_metadata(
                repo, file.path, revision=revision, token=token if token is not None else False
            )
        except (HfHubHTTPError, SafetensorsParsingError, OSError, ValueError):
            return None
        count = sum(said.parameter_count.values())
        every += count
        if file.path.startswith(f"{denoiser}/"):
            there += count
    return (every, there) if there else None


def fetch(
    seen: Look,
    store: LocalStore,
    said: Callable[[str], None] = lambda _line: None,
    *,
    here_only: bool = False,
) -> tuple[FileRecord, ...]:
    """Copies a model's files into the store, once, and checks every one of them.

    Returns the records of what is now there: each file's path, size and sha256. With
    `here_only`, nothing is fetched: a model that is not in the store whole is refused.
    A model that is mounted is never copied: its files are checked where they are. A model
    that only its own code opens has its code files among `seen.files`, fetched and checked
    as the rest are.
    """
    if seen.why_not is not None:
        raise Refused(seen.why_not)
    folder = store.originals(seen.repo, seen.revision)
    mounted = store.is_mounted(seen.repo, seen.revision)
    records: list[FileRecord] = []
    for file in seen.files:
        if here_only:
            path = inside(folder, file.path)
            if not (path.is_file() and _is_the_one(path, file)):
                raise Refused(f"{seen.repo} is not on this computer yet.")
        else:
            said(f"Checking {file.path}" if mounted else f"Fetching {file.path}")
            path = _fetch_one(seen.repo, seen.revision, file, folder, fetchable=not mounted)
        records.append(FileRecord(path=file.path, size=file.size, sha256=sha256_of(path)))
    check_files(folder, records)
    return tuple(records)


def _fetch_one(
    repo: str, revision: str, file: Listed, folder: Path, *, fetchable: bool = True
) -> Path:
    """Fetches one file into the folder unless it is already there whole, then checks it
    against what the Hub records: the sha256 for a large file, git's name for any file.
    Where the folder is a mounted model, nothing is fetched into it: a file that is not
    there whole is refused."""
    path = inside(folder, file.path)
    if not (path.is_file() and _is_the_one(path, file)):
        if not fetchable:
            raise Refused(
                f"{file.path} of {repo} is not mounted here as Hugging Face records it. "
                "The model is not opened."
            )
        try:
            hf_hub_download(repo, file.path, revision=revision, local_dir=folder, token=False)
        except HfHubHTTPError as error:
            raise Refused(f"{file.path} of {repo} could not be fetched.") from error
        if not _is_the_one(path, file):
            path.unlink(missing_ok=True)
            raise Refused(
                f"{file.path} of {repo} arrived with bytes that are not the ones "
                "Hugging Face records. It was thrown away."
            )
    return path


def _is_the_one(path: Path, file: Listed) -> bool:
    if path.stat().st_size != file.size:
        return False
    if file.sha256 is not None:
        return sha256_of(path) == file.sha256
    return git_blob_of(path) == file.blob
