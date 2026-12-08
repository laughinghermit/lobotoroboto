"""The engine's thin wrapper for the web: it receives calls and answers them.

Every answer is a stream of lines, each one a small JSON object. The first goes out at once
and another follows at least every few seconds, so that a caller never takes long work for
a dead line. The last line is the answer: `done`, `refused`, `stopped` or `failed`.

The engine only answers. It holds no rule and no record, calls nobody back, and is given no
way in to anything else. It does one piece of work at a time, and stops a piece of work
whose caller has gone away.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, is_dataclass, replace
from typing import Annotated, Any, Literal, Protocol

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from starlette.responses import StreamingResponse

from lobotoroboto_engine import __version__, answers, combining, fixed, hub, posting, pulling
from lobotoroboto_engine import recipe as recipes
from lobotoroboto_engine import staged as staging
from lobotoroboto_engine.idle import Idleness
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image.opening import ImageOpened
from lobotoroboto_engine.language import (
    data,
    quantized,
    tensors,
    training,
)
from lobotoroboto_engine.language.data import DataFile
from lobotoroboto_engine.language.opening import (
    SAFER,
    Attention,
    Opened,
    device_to_use,
    refuse_strangers,
)
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.warm import Warm
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, check_files
from lobotoroboto_engine.work import Stopped, Telling

# The longest a caller waits between two lines, in seconds.
BEAT = 5.0
# The shortest key the engine accepts for itself.
SHORTEST_KEY = 32
# The most tensors one check-up lays over a model: a change of how a model refuses
# rewrites two in each layer and the embedding, and a merge of LoRA on every linear layer of
# a large hybrid rewrites about 724 (Qwen3.8-Flash-Next). What bounds it is the request that
# shows each of them to the person, whole (`MOST_SHOWN` in the records' yes.ts).
MOST_STAGED = 1024

_log = logging.getLogger("lobotoroboto.engine")

type Work = Callable[[Telling], object]


class FileIn(BaseModel):
    path: str = Field(min_length=1, max_length=512)
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TensorIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ModelIn(BaseModel):
    repo: str = Field(min_length=1, max_length=200)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: list[FileIn] = Field(min_length=1, max_length=64)
    # The tensors that kept changes gave the model. The model as its history has it is its
    # own files with these laid over.
    tensors: list[TensorIn] = Field(default_factory=list[TensorIn], max_length=4096)

    def records(self) -> tuple[FileRecord, ...]:
        return tuple(FileRecord(file.path, file.size, file.sha256) for file in self.files)

    def overlays(self) -> tuple[Overlay, ...]:
        return tuple(Overlay(tensor.name, tensor.sha256) for tensor in self.tensors)


class LookIn(BaseModel):
    repo: str = Field(min_length=1, max_length=200)
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    # For a fetch: take the model only if it is in the store already, and fetch nothing.
    here_only: bool = False


class DifferingIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")
    # A state is named by its sha256, or by nothing: as the model's own files have it.
    before: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    after: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class DiffIn(BaseModel):
    model: ModelIn
    tensors: list[DifferingIn] = Field(max_length=64)


_DATA_SET = r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
_SHA256 = r"^[0-9a-f]{64}$"


class DataIn(BaseModel):
    """One column of one data file of a data set on the Hub, at one exact revision."""

    repo: str = Field(max_length=200, pattern=_DATA_SET)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    file: str = Field(min_length=1, max_length=512)
    column: str = Field(min_length=1, max_length=200)
    # For an image model: the column of pictures, `column` being their captions'. Absent:
    # found from the file.
    image: str | None = Field(default=None, min_length=1, max_length=200)

    def data_file(self) -> DataFile:
        return DataFile(self.repo, self.revision, self.file)


class DataLookIn(BaseModel):
    """A data set to look at: what is not given is chosen."""

    repo: str = Field(max_length=200, pattern=_DATA_SET)
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    file: str | None = Field(default=None, min_length=1, max_length=512)
    column: str | None = Field(default=None, min_length=1, max_length=200)
    image: str | None = Field(default=None, min_length=1, max_length=200)


# A recipe's text: the Python module that says how a model is opened, fed and scored
# (`recipe.py`). A transport limit, generous.
type _RecipeText = Annotated[str, Field(min_length=1, max_length=recipes.LONGEST)]


class AskedIn(BaseModel):
    """A test's input: a text, or a row of a data set by its place among the rows the
    recipe reads from it (counted from 0); and whether the test must refuse."""

    text: str | None = Field(default=None, min_length=1, max_length=4_000)
    row: int | None = Field(default=None, ge=0, le=10_000_000)
    # The data a row is read from. A plan's own tests name none: they read its training's.
    data: DataIn | None = None
    must_refuse: bool = False

    @model_validator(mode="after")
    def one_input(self) -> AskedIn:
        if (self.text is None) == (self.row is None):
            raise ValueError("A test's input is a text or a row of the data, one of the two.")
        return self

    def asked(self) -> recipes.Asked:
        return recipes.Asked(self.text, self.row, self.must_refuse)


class TrainLookIn(BaseModel):
    model: ModelIn
    data: DataLookIn
    recipe: _RecipeText
    rank: int = Field(default=8, ge=1, le=64)
    # The tests of the plan: each input is tried on the recipe's `show` before anyone is
    # asked, and nothing it answers is kept.
    tests: list[AskedIn] = Field(default_factory=list[AskedIn], max_length=recipes.MOST_ASKED)
    # What the teaching is for: to learn the text, or to forget it.
    aim: Literal["learn", "forget"] = "learn"
    # How the model's attention is computed, by the library's own name: chosen by the
    # person's agent, or turned to by the engine itself at a first step. Absent: the
    # library's own choice.
    attention: Attention | None = None


class FromIn(BaseModel):
    """Where a training stands: the steps taken, and the adapter and the optimizer's state
    they made. Both are named exactly when a step was taken."""

    step: int = Field(ge=0)
    adapter: str | None = Field(default=None, pattern=_SHA256)
    optimizer: str | None = Field(default=None, pattern=_SHA256)

    @model_validator(mode="after")
    def named_after_a_step(self) -> FromIn:
        if (self.step == 0) != (self.adapter is None) or (self.adapter is None) != (
            self.optimizer is None
        ):
            raise ValueError(
                "The adapter and the optimizer's state are both named after a step, and "
                "neither before the first."
            )
        return self


class TrainIn(BaseModel):
    model: ModelIn
    data: DataIn
    recipe: _RecipeText
    rank: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=1e-3, gt=0, lt=1)
    attention: Attention | None = None
    # What the teaching is for. A forgetting reads a second data set, of the rows the model
    # is to keep doing as it did, and has two settings of its own: the ceiling its loss on
    # the rows to forget is pushed up to, as a multiple of the loss before, and how much
    # holding the rows to keep weighs. Absent, they are the engine's defaults.
    aim: Literal["learn", "forget"] = "learn"
    retain: DataIn | None = None
    ceiling: float | None = Field(default=None, ge=recipes.LEAST_CEILING, le=recipes.MOST_CEILING)
    hold: float | None = Field(default=None, ge=recipes.LEAST_HOLD, le=recipes.MOST_HOLD)

    @model_validator(mode="after")
    def settings_of_a_forgetting_only(self) -> TrainIn:
        if self.aim == "learn" and (
            self.ceiling is not None or self.hold is not None or self.retain is not None
        ):
            raise ValueError("Rows to keep, a ceiling and a hold are given only to a forgetting.")
        if self.aim == "forget" and self.retain is None:
            raise ValueError("A forgetting names the data set of the rows to keep: `retain`.")
        return self


class TrainStepsIn(TrainIn):
    start: FromIn = Field(alias="from")
    steps: int = Field(ge=1, le=50)


class TrainFinishIn(TrainIn):
    adapter: str = Field(pattern=_SHA256)
    # Whether the adapter is merged into the model. Not given: a teaching that learns is
    # kept beside the model, and a forgetting is merged, which it always is.
    merge: bool | None = None


class ShowIn(BaseModel):
    """A model asked something, by its recipe's `show`: each input as it is, and, where
    tensors are staged, again with them laid over. It changes nothing."""

    model: ModelIn
    # The recipe whose `show` is asked. None where nothing is asked: then only how far each
    # staged tensor moved is told, for a model no recipe of its own ever trained.
    recipe: _RecipeText | None = None
    inputs: list[AskedIn] = Field(default_factory=list[AskedIn], max_length=recipes.MOST_ASKED)
    staged: list[TensorIn] = Field(default_factory=list[TensorIn], max_length=MOST_STAGED)
    attention: Attention | None = None

    @model_validator(mode="after")
    def a_recipe_to_ask_by(self) -> ShowIn:
        if self.inputs and self.recipe is None:
            raise ValueError("Inputs are asked by a recipe's `show`: name the recipe.")
        return self

    def state(self) -> staging.State:
        return staging.State(
            self.model.repo, self.model.revision, self.model.records(), self.model.overlays()
        )


_POSTED_TO = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$"


class PublishIn(BaseModel):
    """A model to post as its history has it, where to, and its card's record."""

    model: ModelIn
    to: str = Field(pattern=_POSTED_TO)
    # The base model's license, as the Hub gave it, when it is known.
    license: str | None = Field(default=None, min_length=1, max_length=100)
    # The record of what was changed, as the app wrote it: the card's body.
    card: str = Field(min_length=1, max_length=2_000_000)
    # The labels the card's metadata carries, for a model that was changed to refuse less.
    tags: list[Literal["abliterated", "not-for-all-audiences"]] = Field(
        default_factory=list[Literal["abliterated", "not-for-all-audiences"]], max_length=2
    )

    @model_validator(mode="after")
    def a_plain_name(self) -> PublishIn:
        name = self.to.split("/", 1)[1]
        if "--" in self.to or ".." in self.to or name.endswith(".git"):
            raise ValueError("That is not a name Hugging Face takes for a repository.")
        return self


# A repository of the Hub's: `<owner>/<name>`, anyone's, by the Hub's rules.
_REPOSITORY = _POSTED_TO


class PullRequestIn(BaseModel):
    """A model to send as a pull request: where to, its title, and its description, which
    is its log; where the log is longer than a description holds, the whole log as a file."""

    model: ModelIn
    to: str = Field(pattern=_REPOSITORY)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=60_000)
    # The files this pull request adds to the repository's own log, by their path there
    # (`lobotoroboto-log/<hash>.md`): one for each of its commits whose file the repository
    # did not hold at `log_at`, each written once and never changed. Refused where one is
    # there already, or where the repository moved on from `log_at` since.
    log: dict[str, Annotated[str, Field(min_length=1, max_length=1_000_000)]] = Field(
        max_length=2_000
    )
    log_at: str = Field(pattern=r"^[0-9a-f]{40}$")
    # Whether the yes said that everyone can read the repository: refused where everyone can
    # now and the yes said not.
    read_by_all: bool

    @model_validator(mode="after")
    def plain(self) -> PullRequestIn:
        if "--" in self.to or ".." in self.to or self.to.endswith(".git"):
            raise ValueError("That is not a name Hugging Face takes for a repository.")
        if "\n" in self.title or "\r" in self.title:
            raise ValueError("A pull request's title is one line.")
        if any(posting.LOG_ENTRY.fullmatch(path) is None for path in self.log):
            raise ValueError("A file of the log is lobotoroboto-log/<its commit's hash>.md.")
        return self


class PullIn(BaseModel):
    """A model, and the newer revision of its repository to compare it with: each file of
    that revision by path, size and the sha256 the Hub records of it."""

    model: ModelIn
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: list[FileIn] = Field(min_length=1, max_length=200)

    def records(self) -> tuple[FileRecord, ...]:
        return tuple(FileRecord(each.path, each.size, each.sha256) for each in self.files)


class ListedIn(BaseModel):
    """One file of a newer revision as the Hub records it: the sha256 of a large file, and
    git's own name for every file."""

    path: str = Field(min_length=1, max_length=512)
    size: int = Field(ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    blob: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")

    @model_validator(mode="after")
    def named_somehow(self) -> ListedIn:
        if self.sha256 is None and self.blob is None:
            raise ValueError("A file of a newer revision is named by its sha256 or by git's name.")
        return self


class PullCompareIn(BaseModel):
    """A model, and the newer revision of its repository to read and compare it with."""

    model: ModelIn
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: list[ListedIn] = Field(min_length=1, max_length=64)

    def listed(self) -> tuple[pulling.Listed, ...]:
        return tuple(pulling.Listed(e.path, e.size, e.sha256, e.blob) for e in self.files)


class CombiningStatesIn(BaseModel):
    """Three states of one tensor, each a sha256, or nothing: as the model's own files have
    it."""

    shared: str | None = Field(default=None, pattern=_SHA256)
    ours: str | None = Field(default=None, pattern=_SHA256)
    theirs: str | None = Field(default=None, pattern=_SHA256)

    def states(self) -> combining.States:
        return combining.States(self.shared, self.ours, self.theirs)


class CombiningScalesIn(CombiningStatesIn):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")


class CombiningIn(CombiningStatesIn):
    """One tensor a merge combines, by its three states; a weight stored as fp8 with its
    scales' three states too."""

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")
    scales: CombiningScalesIn | None = None


class CombineIn(BaseModel):
    model: ModelIn
    tensors: list[CombiningIn] = Field(min_length=1, max_length=MOST_STAGED)


class OriginalIn(BaseModel):
    repo: str
    revision: str


# The most names of one kind that one call to forget may hold.
_FORGET_MOST = 2_000


class ForgetIn(BaseModel):
    """Files of the store that nobody uses any more: each list may be empty."""

    originals: list[OriginalIn] = Field(max_length=_FORGET_MOST)
    tensors: list[str] = Field(max_length=_FORGET_MOST)
    adapters: list[str] = Field(max_length=_FORGET_MOST)
    optimizers: list[str] = Field(max_length=_FORGET_MOST)


@dataclass(frozen=True)
class _Desk:
    """What every address of the engine shares: the store, the check of the key, the way
    an answer is streamed, and the model that is kept open."""

    store: LocalStore
    keyed: list[Any]
    answer: Callable[[Work], StreamingResponse]
    hub_for: Callable[[str], posting.HubWriter]
    pull_request_hub_for: Callable[[str], posting.PullRequestHub]
    fetcher_for: Callable[[str, str, str | None], pulling.Fetcher]
    recipe: Callable[[str], recipes.Recipe]
    open_by: _OpenBy
    model_of: Callable[[ModelIn, Attention | None], recipes.Model]
    # The model as the engine opens it itself, for the hosted service's tests (`fixed.py`):
    # None where the engine has no opener of its own for it.
    engine_open: Callable[[ModelIn, Telling, Attention | None], Opened | ImageOpened | None]
    # Whether this engine is the hosted service's: then a test's output is the engine's own.
    hosted: bool = False

    def rows(
        self, loaded: recipes.Recipe, opened: object, ask: TrainIn, telling: Telling
    ) -> tuple[list[Any], list[Any]]:
        """The rows of a training's data as its recipe reads them, split: those trained on,
        and the last ones, held back."""
        return recipes.split(loaded, self.all_rows(loaded, opened, ask.data, telling))

    def all_rows(
        self, loaded: recipes.Recipe, opened: object, given: DataIn, telling: Telling
    ) -> list[Any]:
        """Every row of one data file, as the recipe reads them."""
        telling.go_on()
        file = given.data_file()
        if not data.is_data_file(file.file):
            raise Refused(f"{file.file} is not a .parquet or .jsonl file: only those are read.")
        path = data.fetched_file(self.store, file)
        read = recipes.Data(self.store, file, path, given.column, given.image)
        rows = recipes.rows_of(loaded, opened, read)
        telling.go_on()
        return rows

    def inputs(
        self, loaded: recipes.Recipe, opened: object, tests: list[AskedIn], telling: Telling
    ) -> list[Any]:
        """Each test's input as the recipe's `show` takes it: its text, or the row it names
        of its data, each data file read once."""
        read: dict[str, list[Any]] = {}
        found: list[Any] = []
        for test in tests:
            if test.row is None:
                found.append(test.text)
                continue
            if test.data is None:
                raise Refused("A test that names a row of the data names its data too.")
            key = test.data.model_dump_json()
            if key not in read:
                read[key] = self.all_rows(loaded, opened, test.data, telling)
            found.extend(recipes.inputs_of([test.asked()], read[key]))
        return found


class _OpenBy(Protocol):
    def __call__(
        self,
        loaded: recipes.Recipe,
        model: ModelIn,
        telling: Telling,
        attention: Attention | None = None,
    ) -> object: ...


def _engine_opener(
    store: LocalStore, warm: Warm
) -> Callable[[ModelIn, Telling, Attention | None], Opened | ImageOpened | None]:
    """How the engine opens a model itself, for the hosted service's tests (`fixed.py`)."""

    def engine_open(
        model: ModelIn, telling: Telling, attention: Attention | None = None
    ) -> Opened | ImageOpened | None:
        """The model as the engine opens it itself, its files checked first: a pipeline of
        pictures, or a language model; None where neither opener opens it."""
        records = model.records()
        folder = store.originals(model.repo, model.revision)
        if not folder.is_dir():
            raise Refused(f"{model.repo} has not been fetched yet.")
        if store.is_mounted(model.repo, model.revision):
            folder = store.view(model.repo, model.revision, records)
        else:
            refuse_strangers(folder, records)
        check_files(folder, records)
        overlays = model.overlays()
        try:
            if pipelines.is_image_model(record.path for record in records):
                return warm.image(
                    store, model.repo, model.revision, records, telling, overlays=overlays
                )
            return warm.opened(
                store,
                model.repo,
                model.revision,
                records,
                telling,
                overlays=overlays,
                attention=attention,
            )
        except Refused:
            # Not a kind the engine opens itself: its tests give nothing, counted `changed`.
            return None

    return engine_open


def create_app(
    store: LocalStore,
    key: str,
    idleness: Idleness | None = None,
    hub_for: Callable[[str], posting.HubWriter] = posting.hub_for,
    pull_request_hub_for: Callable[[str], posting.PullRequestHub] = posting.pull_request_hub_for,
    *,
    fetcher_for: Callable[[str, str, str | None], pulling.Fetcher] = pulling.hub_fetcher,
    hosted: bool = False,
) -> FastAPI:
    """The engine as a web application, over one store, opened by one key.

    With `idleness`, the engine marks every call it answers and every piece of work it
    does, so that whoever started it can tell when it has had nothing to do. `hub_for`
    makes the Hub's client for one posting, as the person whose token it is handed, and
    `pull_request_hub_for` the one for one pull request, which can only open it.
    `fetcher_for` fetches a newer revision's files for a pull. Any recipe runs and trains:
    the engine runs in the person's own GPU job, or in a copy they run themselves. `hosted`,
    set once when the engine starts and by no call, makes the outputs a test is judged by
    the engine's own, never a recipe's `show` (`fixed.py`).
    """
    if len(key) < SHORTEST_KEY:
        raise ValueError(f"The engine's key has to be at least {SHORTEST_KEY} characters long.")
    app = FastAPI(title="lobotoroboto engine", docs_url=None, redoc_url=None, openapi_url=None)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine-work")
    busy = asyncio.Lock()
    warm = Warm()

    def holds_the_key(x_engine_key: Annotated[str | None, Header()] = None) -> None:
        if not secrets.compare_digest((x_engine_key or "").encode(), key.encode()):
            raise HTTPException(status_code=401, detail="The engine was not given its key.")

    def answer(work: Work) -> StreamingResponse:
        return StreamingResponse(
            _lines(work, worker, busy, idleness), media_type="application/x-ndjson"
        )

    def recipe(text: str) -> recipes.Recipe:
        return recipes.load(store, text)

    def model_of(model: ModelIn, attention: Attention | None) -> recipes.Model:
        folder = store.originals(model.repo, model.revision)
        if store.is_mounted(model.repo, model.revision):
            folder = store.view(model.repo, model.revision, model.records())
        return recipes.Model(
            folder=folder,
            repo=model.repo,
            revision=model.revision,
            store=store,
            files=model.records(),
            overlays=model.overlays(),
            device_map="auto" if torch.cuda.device_count() > 1 else None,
            device=device_to_use(),
            settings={} if attention is None else {"attention": attention},
        )

    def open_by(
        loaded: recipes.Recipe,
        model: ModelIn,
        telling: Telling,
        attention: Attention | None = None,
    ) -> object:
        """The model a call names, as its recipe opens it: its files checked against the
        records first. Kept open for the next call that names the same, opened the same."""
        given = model_of(model, attention)

        def make() -> object:
            if not given.folder.is_dir():
                raise Refused(f"{model.repo} has not been fetched yet.")
            if not store.is_mounted(model.repo, model.revision):
                refuse_strangers(given.folder, given.files)
            check_files(given.folder, given.files)
            telling.say(f"Opening {model.repo} by its recipe")
            return loaded.call("open", given)

        return warm.kept(
            ("recipe", loaded.sha256, attention, model.repo, model.revision),
            model.records(),
            model.overlays(),
            make,
        )

    engine_open = _engine_opener(store, warm)

    desk = _Desk(
        store,
        [Depends(holds_the_key)],
        answer,
        hub_for,
        pull_request_hub_for,
        fetcher_for,
        recipe,
        open_by,
        model_of,
        engine_open,
        hosted,
    )

    @app.get("/alive", dependencies=desk.keyed)
    async def alive() -> dict[str, str]:
        """Says that the engine is up, to whoever holds its key. It is no work: asking it
        keeps no engine from ending itself."""
        return {"engine": __version__}

    _fetching(app, desk)
    _showing(app, desk)
    _differing(app, desk)
    _combining(app, desk)
    _training(app, desk)
    _posting(app, desk)
    _pulling(app, desk)
    _forgetting(app, desk)
    return app


def _a_token(token: str) -> bool:
    """Whether what was handed looks like a token at all. What it is, is never said."""
    return 8 <= len(token) <= 4096 and token.isascii() and token.isprintable()


def _fetching(app: FastAPI, desk: _Desk) -> None:
    """The addresses that bring a model in from the Hub."""

    @app.post("/look", dependencies=desk.keyed)
    async def look_at(ask: LookIn) -> StreamingResponse:
        """What is known of a model before its weights are fetched."""
        return desk.answer(lambda _telling: hub.look(ask.repo, desk.store, ask.revision))

    @app.post("/fetch", dependencies=desk.keyed)
    async def fetch_model(
        ask: LookIn, x_hub_token: Annotated[str | None, Header()] = None
    ) -> StreamingResponse:
        """Copies a model into the store, once, and checks every file. Where the model is
        mounted, the person's token, if one is handed, reads what the Hub records of it.
        It is never repeated in an answer."""
        token = x_hub_token if x_hub_token is not None and _a_token(x_hub_token) else None

        def work(telling: Telling) -> object:
            seen = hub.look(ask.repo, desk.store, ask.revision, token)
            telling.go_on()
            files = hub.fetch(
                seen,
                desk.store,
                telling.say,
                here_only=ask.here_only,
            )
            return {"repo": seen.repo, "revision": seen.revision, "files": files}

        return desk.answer(work)


def _showing(app: FastAPI, desk: _Desk) -> None:
    """The address that asks a model something by its recipe, for any kind of model: what a
    test is judged by, and what a person's agent asks. It changes nothing."""

    @app.post("/show", dependencies=desk.keyed)
    async def show_what_it_does(ask: ShowIn) -> StreamingResponse:
        """What a model does with each input, by its recipe's `show`: as its history has it,
        and, where tensors are staged, with them laid over, with how far each moved. It
        changes nothing: the open model ends as it began. The outputs of tests that must
        refuse come back like the others: whoever called keeps them apart."""

        def work(telling: Telling) -> object:
            staged = tuple(Overlay(each.name, each.sha256) for each in ask.staged)
            if ask.recipe is None:
                # Nothing to ask: how far each staged tensor moved, its files checked first.
                check_files(
                    desk.store.originals(ask.model.repo, ask.model.revision), ask.model.records()
                )
                telling.go_on()
                moved = staging.changed_of(desk.store, ask.state(), staged) if staged else []
                return {"outputs": [], "changed": moved}
            if desk.hosted:
                return _shown_by_the_engine(desk, ask, staged, telling)
            loaded = desk.recipe(ask.recipe)
            opened = desk.open_by(loaded, ask.model, telling, ask.attention)
            telling.go_on()
            inputs = desk.inputs(loaded, opened, ask.inputs, telling)
            quiet = [test.must_refuse for test in ask.inputs]
            telling.say(f"Asking the model {len(inputs)} inputs, as it is")
            before = recipes.asked(loaded, opened, inputs, quiet=quiet)
            if not staged:
                return {"outputs": [{"before": each} for each in before], "changed": []}
            view = recipes.view_of(loaded, opened, desk.model_of(ask.model, ask.attention))
            telling.say("Asking them again, with the change laid over")
            with staging.staged_over(view, desk.store, staged):
                after = recipes.asked(loaded, opened, inputs, quiet=quiet)
            telling.go_on()
            changed = staging.changed_of(desk.store, ask.state(), staged)
            return {
                "outputs": [
                    {"before": was, "after": now} for was, now in zip(before, after, strict=True)
                ],
                "changed": changed,
            }

        return desk.answer(work)


def _shown_by_the_engine(
    desk: _Desk, ask: ShowIn, staged: tuple[Overlay, ...], telling: Telling
) -> object:
    """On the hosted service: each input as the engine asks it of the model itself, before
    and with what is staged laid over, with no recipe between the input and the output. A
    test whose input is a row (read by a recipe) gives nothing."""
    opened = desk.engine_open(ask.model, telling, ask.attention)
    telling.go_on()
    inputs: list[object] = [test.text if test.row is None else None for test in ask.inputs]
    quiet = [test.must_refuse for test in ask.inputs]
    telling.say(f"Asking the model {len(inputs)} inputs, as it is")
    before = fixed.asked(opened, inputs, quiet=quiet)
    if not staged:
        return {"outputs": [{"before": each} for each in before], "changed": []}
    telling.say("Asking them again, with the change laid over")
    if opened is None:
        after = fixed.asked(None, inputs, quiet=quiet)
    else:
        view = opened.denoiser if isinstance(opened, ImageOpened) else opened
        after = fixed.asked(
            opened,
            inputs,
            quiet=quiet,
            over=lambda: staging.staged_over(view, desk.store, staged),
        )
    telling.go_on()
    changed = staging.changed_of(desk.store, ask.state(), staged)
    return {
        "outputs": [{"before": was, "after": now} for was, now in zip(before, after, strict=True)],
        "changed": changed,
    }


def _differing(app: FastAPI, desk: _Desk) -> None:
    """The address that tells two states of some tensors apart."""

    @app.post("/diff", dependencies=desk.keyed)
    async def tell_states_apart(ask: DiffIn) -> StreamingResponse:
        """How far two states of some tensors are apart. It reads, and changes nothing."""

        def work(telling: Telling) -> object:
            folder = desk.store.originals(ask.model.repo, ask.model.revision)
            records = ask.model.records()
            found: list[tensors.Difference] = []
            # A weight stored as fp8 is read with its scales: in their two states where the
            # same change named them, and otherwise as the model now has them.
            named = {tensor.name: tensor for tensor in ask.tensors}
            now = {tensor.name: tensor.sha256 for tensor in ask.model.tensors}
            for tensor in ask.tensors:
                telling.go_on()
                scales = quantized.scales_of(tensor.name)
                scale = named.get(scales)
                held = now.get(scales)
                found.append(
                    tensors.difference(
                        desk.store,
                        folder,
                        records,
                        tensor.name,
                        before=tensor.before,
                        after=tensor.after,
                        scales=(held, held) if scale is None else (scale.before, scale.after),
                    )
                )
            return {"tensors": found}

        return desk.answer(work)


def _combining(app: FastAPI, desk: _Desk) -> None:
    """The address that combines the tensors both sides of a merge changed."""

    @app.post("/merge/combine", dependencies=desk.keyed)
    async def combine(ask: CombineIn) -> StreamingResponse:
        """Makes each tensor from its three states, `shared + (ours - shared) + (theirs -
        shared)`, rounded to the format the model keeps it in, and keeps it in the store.
        Answers with each tensor that differs from `ours`, by its new sha256, format and
        shape. It changes no model."""

        def work(telling: Telling) -> object:
            folder = desk.store.originals(ask.model.repo, ask.model.revision)
            wanted = [
                combining.Combining(
                    each.name,
                    each.states(),
                    None if each.scales is None else (each.scales.name, each.scales.states()),
                )
                for each in ask.tensors
            ]
            telling.say(f"Combining {len(wanted)} tensors both sides changed")
            made = combining.combined(desk.store, folder, ask.model.records(), wanted, telling)
            return {"combined": made}

        return desk.answer(work)


def _training(app: FastAPI, desk: _Desk) -> None:
    """The addresses of a training: what it would read and change, a few steps at a time,
    and what it came to. Every training runs by its recipe (`recipe.py`): the engine knows
    no kind of model here. Each call is handed where the training stands and answers with
    where it stands now, kept in the store. None of them writes to a model's own files, and
    none makes a change part of a model: the open model ends as it began."""

    @app.post("/train/look", dependencies=desk.keyed)
    async def look_at_a_training(ask: TrainLookIn) -> StreamingResponse:
        """What a training would read and change, looked up before anyone is asked."""

        def work(telling: Telling) -> object:
            loaded = desk.recipe(ask.recipe)
            opened = desk.open_by(loaded, ask.model, telling, ask.attention)
            telling.go_on()
            # A forgetting's data is looked at as a teaching's is: by its recipe.
            listing = data.listing(ask.data.repo, ask.data.revision)
            try:
                target = recipes.target_of(
                    loaded, opened, desk.model_of(ask.model, ask.attention), ask.rank
                )
            except recipes.RecipeFailed:
                raise
            except Refused as refusal:
                return _not_looked(listing, refusal.reason, loaded)
            telling.say(f"Looking at the data set {ask.data.repo}")
            if any(test.data is not None for test in ask.tests):
                raise Refused("A plan's own tests read rows of its own data, and name no other.")
            return recipes.look(
                loaded,
                opened,
                target,
                desk.store,
                listing,
                file=ask.data.file,
                column=ask.data.column,
                image=ask.data.image,
                rank=ask.rank,
                telling=telling,
                # On the hosted service the tests are never run by the recipe's `show`.
                tests=[] if desk.hosted else [test.asked() for test in ask.tests],
            )

        return desk.answer(work)

    @app.post("/train/steps", dependencies=desk.keyed)
    async def train_some_steps(ask: TrainStepsIn) -> StreamingResponse:
        """A few steps of training, from where the training stands."""

        def work(telling: Telling) -> object:
            loaded = desk.recipe(ask.recipe)
            opened = desk.open_by(loaded, ask.model, telling, ask.attention)
            telling.go_on()
            try:
                return some_steps(loaded, opened, ask.attention, telling)
            except training.NotANumber:
                # A failure the engine recognises, at the first step of a model its own
                # code opens, with no attention named: tried once more, by itself, with
                # the library's plain attention. Every later call names it.
                if not (_own_code(opened) and ask.start.step == 0 and ask.attention is None):
                    raise
            # The model as it was opened is let go first, so that the GPU holds one at once.
            del opened
            telling.say("Trying again with the library's plain attention")
            safer = desk.open_by(loaded, ask.model, telling, SAFER)
            try:
                return replace(some_steps(loaded, safer, SAFER, telling), attention=SAFER)
            except training.NotANumber as again:
                raise Refused(BOTH_ATTENTIONS) from again

        def some_steps(
            loaded: recipes.Recipe, opened: object, attention: Attention | None, telling: Telling
        ) -> training.Stepped | training.ForgetStepped:
            start = training.Start(ask.start.step, ask.start.adapter, ask.start.optimizer)
            target = recipes.target_of(
                loaded, opened, desk.model_of(ask.model, attention), ask.rank
            )
            telling.say("Reading the data to train on")
            train, _held_back = desk.rows(loaded, opened, ask, telling)
            if ask.aim == "forget":
                return _forgetting_steps(
                    desk,
                    ask,
                    loaded=loaded,
                    opened=opened,
                    target=target,
                    train=train,
                    telling=telling,
                )
            return recipes.steps(
                loaded,
                opened,
                target,
                desk.store,
                train,
                rank=ask.rank,
                learning_rate=ask.learning_rate,
                start=start,
                count=ask.steps,
                telling=telling,
            )

        return desk.answer(work)

    @app.post("/train/finish", dependencies=desk.keyed)
    async def finish_a_training(ask: TrainFinishIn) -> StreamingResponse:
        """What a trained adapter does on the rows held back, merged into the model's own
        number format or kept as it is."""

        def work(telling: Telling) -> object:
            loaded = desk.recipe(ask.recipe)
            opened = desk.open_by(loaded, ask.model, telling, ask.attention)
            telling.go_on()
            target = recipes.target_of(
                loaded, opened, desk.model_of(ask.model, ask.attention), ask.rank
            )
            telling.say("Reading the data the training held back")
            train, held_back = desk.rows(loaded, opened, ask, telling)
            if ask.aim == "forget":
                return _forgetting_finish(
                    desk,
                    ask,
                    loaded=loaded,
                    opened=opened,
                    target=target,
                    held_back=held_back,
                    telling=telling,
                )
            return recipes.finish(
                loaded,
                opened,
                target,
                desk.store,
                train=train,
                held_back=held_back,
                rank=ask.rank,
                adapter=ask.adapter,
                merge=ask.merge is True,
                telling=telling,
            )

        return desk.answer(work)


def _kept_rows(
    desk: _Desk, ask: TrainIn, loaded: recipes.Recipe, opened: object, telling: Telling
) -> tuple[list[Any], list[Any]]:
    """The rows a forgetting keeps, read by its recipe from the data set its plan names:
    those it holds while it trains, and those held back to measure it."""
    if ask.retain is None:
        raise Refused("A forgetting names the data set of the rows to keep: `retain`.")
    telling.say("Reading the rows to keep")
    return recipes.split(loaded, desk.all_rows(loaded, opened, ask.retain, telling))


def _forgetting_steps(
    desk: _Desk,
    ask: TrainStepsIn,
    *,
    loaded: recipes.Recipe,
    opened: object,
    target: recipes.Target,
    train: list[Any],
    telling: Telling,
) -> training.ForgetStepped:
    """A few steps of a forgetting, by the recipe, from where it stands."""
    keep, _kept_back = _kept_rows(desk, ask, loaded, opened, telling)
    return recipes.forget_steps(
        loaded,
        opened,
        target,
        desk.store,
        forget_train=train,
        keep_train=keep,
        rank=ask.rank,
        learning_rate=ask.learning_rate,
        start=training.Start(ask.start.step, ask.start.adapter, ask.start.optimizer),
        count=ask.steps,
        ceiling=ask.ceiling,
        hold=ask.hold,
        telling=telling,
    )


def _forgetting_finish(
    desk: _Desk,
    ask: TrainFinishIn,
    *,
    loaded: recipes.Recipe,
    opened: object,
    target: recipes.Target,
    held_back: list[Any],
    telling: Telling,
) -> training.Forgotten:
    """What a forgetting's adapter does on the rows held back, to forget and to keep,
    merged: a forgetting is always merged."""
    if ask.merge is False:
        raise Refused(
            "A forgetting is always merged into the model: it is never kept beside it as an "
            "adapter."
        )
    _keep, kept_back = _kept_rows(desk, ask, loaded, opened, telling)
    return recipes.forget_finish(
        loaded,
        opened,
        target,
        desk.store,
        forget_held=held_back,
        keep_held=kept_back,
        rank=ask.rank,
        adapter=ask.adapter,
        telling=telling,
    )


def _own_code(opened: object) -> bool:
    """Whether what a recipe opened was opened with the model's own code, as the engine's
    own opener says: what it opened, or what it holds (a general example holds what the part
    for a model's kind opened)."""
    if isinstance(opened, Opened):
        return opened.own_code
    held = list(vars(opened).values()) if hasattr(opened, "__dict__") else []
    return any(isinstance(each, Opened) and each.own_code for each in held)


def _not_looked(listing: data.Listing, why: str, loaded: recipes.Recipe) -> recipes.RecipeLooked:
    """What a look says of a model its recipe cannot train: why, with the data set named."""
    return recipes.RecipeLooked(
        data=recipes.RecipeLookedData(
            repo=listing.repo,
            revision=listing.revision or "",
            license=listing.license,
            gated=listing.gated,
            file="",
            size=0,
            column="",
            rows=0,
            sample=(),
        ),
        tensors=(),
        parameters=0,
        why_not=why,
        recipe=loaded.sha256,
    )


def _posting(app: FastAPI, desk: _Desk) -> None:
    """The address that posts a changed model to a private repository in the person's own
    Hugging Face account. It writes nothing of the model's own, and nothing of the store's."""

    @app.post("/publish", dependencies=desk.keyed)
    async def publish(
        ask: PublishIn, x_hub_token: Annotated[str | None, Header()] = None
    ) -> StreamingResponse:
        """Makes the model as its history has it, with its card, and posts it. The token is
        the person's, for this call alone. It is checked here by hand, so that no answer
        about it ever repeats it."""
        token = x_hub_token or ""
        if not _a_token(token):
            raise HTTPException(
                status_code=400, detail="A posting needs the person's sign-in with Hugging Face."
            )

        def work(telling: Telling) -> object:
            telling.go_on()
            return posting.post(
                desk.store,
                repo=ask.model.repo,
                revision=ask.model.revision,
                files=ask.model.records(),
                overlays=ask.model.overlays(),
                to=ask.to,
                license_name=ask.license,
                body=ask.card,
                hub=desk.hub_for(token),
                telling=telling,
                tags=ask.tags,
            )

        return desk.answer(work)

    @app.post("/pull-request", dependencies=desk.keyed)
    async def pull_request(
        ask: PullRequestIn, x_hub_token: Annotated[str | None, Header()] = None
    ) -> StreamingResponse:
        """Opens a pull request with the files the model's commits changed, after checking
        the repository against what this model began from. The token is the person's, for
        this call alone, and is never repeated."""
        token = x_hub_token or ""
        if not _a_token(token):
            raise HTTPException(
                status_code=400,
                detail="A pull request needs the person's sign-in with Hugging Face.",
            )

        def work(telling: Telling) -> object:
            telling.go_on()
            return posting.open_pull_request(
                desk.store,
                repo=ask.model.repo,
                revision=ask.model.revision,
                files=ask.model.records(),
                overlays=ask.model.overlays(),
                to=ask.to,
                title=ask.title,
                description=ask.description,
                log=ask.log,
                log_at=ask.log_at,
                read_by_all=ask.read_by_all,
                hub=desk.pull_request_hub_for(token),
                telling=telling,
            )

        return desk.answer(work)


def _pulling(app: FastAPI, desk: _Desk) -> None:
    """The address that compares a model with a newer revision of its repository."""

    @app.post("/pull/check", dependencies=desk.keyed)
    async def pull_check(ask: PullIn) -> StreamingResponse:
        """Says what a pull would be: which of the model's changes the new revision holds as
        its own, which stay laid over, and which files it cannot explain. Where all is
        explained, the new revision's files are made ready in the store, checked."""

        def work(telling: Telling) -> object:
            telling.go_on()
            return posting.check_pull(
                desk.store,
                repo=ask.model.repo,
                revision=ask.model.revision,
                files=ask.model.records(),
                overlays=ask.model.overlays(),
                to_revision=ask.revision,
                to_files=ask.records(),
                telling=telling,
            )

        return desk.answer(work)

    @app.post("/pull/compare", dependencies=desk.keyed)
    async def pull_compare(
        ask: PullCompareIn, x_hub_token: Annotated[str | None, Header()] = None
    ) -> StreamingResponse:
        """Reads the newer revision's files and says, tensor by tensor, what a pull to it
        would bring in, which of the model's changes it holds as its own, which stay laid
        over, and which collide. The person's token, where one is handed, is sent to the
        Hub only where the model is mounted here: where the engine is a job in their own
        account. It fetches the newer revision's own files, and nothing else."""
        mounted = desk.store.is_mounted(ask.model.repo, ask.model.revision)
        token = x_hub_token if mounted and x_hub_token and _a_token(x_hub_token) else None

        def work(telling: Telling) -> object:
            telling.go_on()
            return pulling.compare(
                desk.store,
                repo=ask.model.repo,
                revision=ask.model.revision,
                files=ask.model.records(),
                overlays=ask.model.overlays(),
                to_revision=ask.revision,
                to_files=ask.listed(),
                fetch=desk.fetcher_for(ask.model.repo, ask.revision, token),
                telling=telling,
            )

        return desk.answer(work)


def _forgetting(app: FastAPI, desk: _Desk) -> None:
    """The address that removes what a removed model left in the store."""

    @app.post("/forget", dependencies=desk.keyed)
    async def forget(ask: ForgetIn) -> StreamingResponse:
        """Removes the files nobody uses any more, and says how many of each were removed."""

        def work(telling: Telling) -> object:
            telling.go_on()
            gone = desk.store.forget(
                originals=[(one.repo, one.revision) for one in ask.originals],
                tensors=ask.tensors,
                adapters=ask.adapters,
                optimizers=ask.optimizers,
            )
            return {"forgotten": gone}

        return desk.answer(work)


def _plain(value: object) -> Any:
    """Turns what a piece of work returns into plain data that can be written as JSON."""
    if is_dataclass(value) and not isinstance(value, type):
        return answers.plain(value)
    raise TypeError(f"{type(value).__name__} cannot be written as JSON")


# What a caller is told when a piece of work needed more of a GPU's memory than there is.
OUT_OF_MEMORY = "This work needs more memory than this GPU has. A larger GPU can do it."

# What is said where a model its own code opens gave no number at its first step with the
# library's own attention, and again with its plain one: the engine has nothing more to try.
BOTH_ATTENTIONS = (
    "The loss is not a number at the first step, with the library's own attention and again "
    "with its plain one (`eager`), so the training stopped. Nothing was kept. This model's own "
    "code may not run as it was published on the engine's version of the standard library."
)


def _line(item: dict[str, object]) -> bytes:
    return json.dumps(item, default=_plain, ensure_ascii=False).encode() + b"\n"


def _last_line(work: Work, telling: Telling) -> bytes:
    """Does one piece of work, and answers with its last line: what it made, or why not."""
    try:
        return _line({"done": work(telling)})
    except Refused as refusal:
        return _line({"refused": refusal.reason})
    except Stopped:
        return _line({"stopped": True})
    except torch.OutOfMemoryError:
        # Said plainly, because a person can do something about it.
        _log.warning("A piece of work needed more memory than the GPU has")
        return _line({"refused": OUT_OF_MEMORY})
    except Exception:
        # The fault goes to the engine's own log. The caller is told only that it failed.
        _log.exception("A piece of work failed")
        return _line({"failed": "The engine could not finish this work."})


async def _lines(
    work: Work,
    worker: ThreadPoolExecutor,
    busy: asyncio.Lock,
    idleness: Idleness | None = None,
) -> AsyncGenerator[bytes]:
    """Runs one piece of work off the event loop, and yields its lines as they come."""
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[tuple[bytes, bool]] = asyncio.Queue()
    stop = threading.Event()
    # The call counts as work from here until its last line has gone out.
    if idleness:
        idleness.begins()

    def hand_over(line: bytes, last: bool) -> None:
        loop.call_soon_threadsafe(lines.put_nowait, (line, last))

    def run() -> None:
        # The work itself counts too: it can go on for a moment after its caller left.
        if idleness:
            idleness.begins()
        try:
            last = _last_line(
                work, Telling(lambda said: hand_over(_line({"line": said}), False), stop)
            )
        finally:
            if idleness:
                idleness.ends()
        hand_over(last, True)

    yield _line({"line": "The engine has the call."})
    try:
        while True:
            try:
                await asyncio.wait_for(busy.acquire(), timeout=BEAT)
                break
            except TimeoutError:
                yield _line({"line": "The engine is busy with other work. Waiting."})
        # The engine is free again when the work has really ended, which can be a moment
        # after its caller went away.
        loop.run_in_executor(worker, run).add_done_callback(lambda _done: busy.release())
        while True:
            try:
                line, last = await asyncio.wait_for(lines.get(), timeout=BEAT)
            except TimeoutError:
                yield _line({"beat": True})
                continue
            yield line
            if last:
                return
    finally:
        stop.set()
        if idleness:
            idleness.ends()
