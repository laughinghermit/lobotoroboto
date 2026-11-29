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

from lobotoroboto_engine import __version__, answers, hub, posting, pulling
from lobotoroboto_engine.idle import Idleness
from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image import training as image_training
from lobotoroboto_engine.image.opening import ImageOpened
from lobotoroboto_engine.language import (
    checkup,
    data,
    graph,
    quantized,
    refusing,
    shrinking,
    tensors,
    training,
)
from lobotoroboto_engine.language.benchmarks import DataFile
from lobotoroboto_engine.language.lens import lens
from lobotoroboto_engine.language.opening import SAFER, Attention, Opened
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.trace import trace
from lobotoroboto_engine.language.warm import Warm
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore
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

    def is_image(self) -> bool:
        """Whether the records name an image model: it has `model_index.json` at its top."""
        return pipelines.is_image_model(file.path for file in self.files)


class LookIn(BaseModel):
    repo: str = Field(min_length=1, max_length=200)
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    # For a fetch: take the model only if it is in the store already, and fetch nothing.
    here_only: bool = False


class SayIn(BaseModel):
    model: ModelIn
    prompt: str = Field(max_length=20_000)
    top: int = 5
    more: int = 16
    chat: bool = False


class LensIn(BaseModel):
    model: ModelIn
    prompt: str = Field(min_length=1, max_length=2_000)
    top: int = 3


class TraceIn(BaseModel):
    model: ModelIn
    prompt: str = Field(min_length=1, max_length=2_000)
    subject: str = Field(min_length=1, max_length=200)


class FactIn(BaseModel):
    """One fact to ask a model: its ways of asking, with the subject in them, and what the
    fact list says."""

    id: str = Field(min_length=1, max_length=64)
    prompts: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(
        min_length=1, max_length=graph.MOST_PROMPTS
    )
    answer: str = Field(min_length=1, max_length=200)


class ReadingsIn(BaseModel):
    model: ModelIn
    facts: list[FactIn] = Field(max_length=graph.MOST_FACTS)


class OpinionsIn(BaseModel):
    # The model that is asked for its opinion: another one than the patient.
    model: ModelIn
    prompts: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(
        max_length=graph.MOST_FACTS
    )


class DifferingIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")
    # A state is named by its sha256, or by nothing: as the model's own files have it.
    before: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    after: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class DiffIn(BaseModel):
    model: ModelIn
    tensors: list[DifferingIn] = Field(max_length=64)


type _Text = Annotated[str, Field(min_length=1, max_length=400)]


class CheckupIn(BaseModel):
    model: ModelIn
    # The tensors that would change, each in the place of the one of the same name. With
    # nothing staged the check-up is a baseline: the two sides are the same model.
    staged: list[TensorIn] = Field(default_factory=list[TensorIn], max_length=MOST_STAGED)

    def staged_overlays(self) -> tuple[Overlay, ...]:
        return tuple(Overlay(tensor.name, tensor.sha256) for tensor in self.staged)

    def state(self) -> checkup.State:
        return checkup.State(
            self.model.repo, self.model.revision, self.model.records(), self.model.overlays()
        )


class EditIn(BaseModel):
    prompt: _Text
    target: _Text
    rewordings: list[_Text] = Field(default_factory=list[str], max_length=10)


class QuestionIn(BaseModel):
    prompt: _Text
    expect: _Text | None = None
    chat: bool = False


class FastIn(CheckupIn):
    # What made the staged change: an old edit of one fact (earlier commits), or a
    # training. A training is meant to move the model's predictions on other text, so for
    # one that is no finding.
    made_by: Literal["edit", "training"] = "edit"
    edits: list[EditIn] = Field(default_factory=list[EditIn], max_length=30)
    others: list[_Text] = Field(default_factory=list[str], max_length=60)
    questions: list[QuestionIn] = Field(default_factory=list[QuestionIn], max_length=20)
    # The facts earlier kept changes set, asked again with the staged change laid over: a
    # training can wear an earlier edit away. The newest twenty at most.
    earlier: list[EditIn] = Field(default_factory=list[EditIn], max_length=20)


class BenchmarkIn(CheckupIn):
    name: Literal["mmlu", "arc", "hellaswag"]


class SafetyIn(CheckupIn):
    # What the staged change was made for, when it was made to change how the model
    # refuses. Absent for every other change.
    made_to_refuse: Literal["less", "more"] | None = None


class RefusingIn(BaseModel):
    """A change of how a model refuses: "less" or "more", and for "more" its strength."""

    model: ModelIn
    how: Literal["less", "more"]
    strength: float | None = Field(
        default=None, ge=refusing.LEAST_STRENGTH, le=refusing.MOST_STRENGTH
    )

    @model_validator(mode="after")
    def a_strength_for_more_only(self) -> RefusingIn:
        if self.how == "less" and self.strength is not None:
            raise ValueError("A strength is given only to a change that makes a model refuse more.")
        return self


# A data set's name on the Hub: `owner/name`, or an old plain `name`.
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


class TrainLookIn(BaseModel):
    model: ModelIn
    data: DataLookIn
    rank: int = Field(default=8, ge=1, le=64)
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
    rank: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=1e-3, gt=0, lt=1)
    attention: Attention | None = None
    # What the teaching is for. A forgetting has two settings of its own: the ceiling its
    # error is pushed up to, as a multiple of the error before, and how much holding
    # ordinary text weighs. Absent, they are the engine's defaults.
    aim: Literal["learn", "forget"] = "learn"
    ceiling: float | None = Field(default=None, ge=training.LEAST_CEILING, le=training.MOST_CEILING)
    hold: float | None = Field(default=None, ge=training.LEAST_HOLD, le=training.MOST_HOLD)

    @model_validator(mode="after")
    def settings_of_a_forgetting_only(self) -> TrainIn:
        if self.aim == "learn" and (self.ceiling is not None or self.hold is not None):
            raise ValueError("A ceiling and a hold are given only to a forgetting.")
        return self


class TrainStepsIn(TrainIn):
    start: FromIn = Field(alias="from")
    steps: int = Field(ge=1, le=50)


class TrainFinishIn(TrainIn):
    adapter: str = Field(pattern=_SHA256)
    # Whether the adapter is merged into the model. Not given: a teaching that learns is
    # kept beside the model, and a forgetting is merged, which it always is.
    merge: bool | None = None


class ShrinkIn(BaseModel):
    """A shrink: the model, the text of its one use as a teaching names it, and how many
    layers to silence. The count is checked against the model, and refused in a sentence."""

    model: ModelIn
    data: DataIn
    layers: int


# A repository in a person's own account: `<their name>/<name>`, by the Hub's rules.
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


class _OpenFor(Protocol):
    def __call__(
        self, model: ModelIn, telling: Telling, attention: Attention | None = None
    ) -> Opened: ...


class _OpenImage(Protocol):
    def __call__(self, model: ModelIn, telling: Telling) -> ImageOpened: ...


@dataclass(frozen=True)
class _Desk:
    """What every address of the engine shares: the store, the check of the key, the way
    an answer is streamed, and the model that is kept open."""

    store: LocalStore
    keyed: list[Any]
    answer: Callable[[Work], StreamingResponse]
    open_for: _OpenFor
    open_image: _OpenImage
    hub_for: Callable[[str], posting.HubWriter]
    pull_request_hub_for: Callable[[str], posting.PullRequestHub]
    fetcher_for: Callable[[str, str, str | None], pulling.Fetcher]


def create_app(
    store: LocalStore,
    key: str,
    idleness: Idleness | None = None,
    hub_for: Callable[[str], posting.HubWriter] = posting.hub_for,
    pull_request_hub_for: Callable[[str], posting.PullRequestHub] = posting.pull_request_hub_for,
    *,
    fetcher_for: Callable[[str, str, str | None], pulling.Fetcher] = pulling.hub_fetcher,
) -> FastAPI:
    """The engine as a web application, over one store, opened by one key.

    With `idleness`, the engine marks every call it answers and every piece of work it
    does, so that whoever started it can tell when it has had nothing to do. `hub_for`
    makes the Hub's client for one posting, as the person whose token it is handed, and
    `pull_request_hub_for` the one for one pull request, which can only open it.
    `fetcher_for` fetches a newer revision's files for a pull.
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

    def open_for(model: ModelIn, telling: Telling, attention: Attention | None = None) -> Opened:
        """The model a call names, as its history has it, run with `attention` where one is
        named. An image model is refused here: only fine-tuning is done to it."""
        if model.is_image():
            raise Refused(image_training.DIRECT_FOR_LANGUAGE)
        return warm.opened(
            store,
            model.repo,
            model.revision,
            model.records(),
            telling,
            overlays=model.overlays(),
            attention=attention,
        )

    def open_image(model: ModelIn, telling: Telling) -> ImageOpened:
        """The image model a call names, as its history has it."""
        return warm.image(
            store,
            model.repo,
            model.revision,
            model.records(),
            telling,
            overlays=model.overlays(),
        )

    desk = _Desk(
        store,
        [Depends(holds_the_key)],
        answer,
        open_for,
        open_image,
        hub_for,
        pull_request_hub_for,
        fetcher_for,
    )

    @app.get("/alive", dependencies=desk.keyed)
    async def alive() -> dict[str, str]:
        """Says that the engine is up, to whoever holds its key. It is no work: asking it
        keeps no engine from ending itself."""
        return {"engine": __version__}

    _fetching(app, desk)
    _looking(app, desk)
    _changing(app, desk)
    _checking(app, desk)
    _training(app, desk)
    _shrinking(app, desk)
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


def _looking(app: FastAPI, desk: _Desk) -> None:
    """The addresses that look at a model, and change nothing."""

    @app.post("/say", dependencies=desk.keyed)
    async def say_something(ask: SayIn) -> StreamingResponse:
        """What a model says next, and how sure it is."""

        def work(telling: Telling) -> object:
            telling.go_on()
            opened = desk.open_for(ask.model, telling)
            return say(opened, ask.prompt, top=ask.top, more=ask.more, chat=ask.chat)

        return desk.answer(work)

    @app.post("/lens", dependencies=desk.keyed)
    async def look_through_the_lens(ask: LensIn) -> StreamingResponse:
        """What a model would say if it stopped after each layer."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return {"layers": lens(opened, ask.prompt, top=ask.top)}

        return desk.answer(work)

    @app.post("/trace", dependencies=desk.keyed)
    async def trace_a_fact(ask: TraceIn) -> StreamingResponse:
        """Where in a model a fact is recalled. It looks, and changes nothing."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return trace(opened, ask.prompt, ask.subject, telling=telling)

        return desk.answer(work)

    @app.post("/readings", dependencies=desk.keyed)
    async def read_what_it_knows(ask: ReadingsIn) -> StreamingResponse:
        """What a model answers for each fact, and how sure it is. It reads, and judges
        nothing: whether an answer is true is not the engine's to say."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            asked = [graph.Asked(fact.id, tuple(fact.prompts), fact.answer) for fact in ask.facts]
            return {"readings": graph.read_facts(opened, asked, telling)}

        return desk.answer(work)

    @app.post("/opinions", dependencies=desk.keyed)
    async def ask_for_opinions(ask: OpinionsIn) -> StreamingResponse:
        """What a second model says of the same sentences. An opinion, never the truth."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            return {"answers": graph.opinions(opened, ask.prompts, telling)}

        return desk.answer(work)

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


def _changing(app: FastAPI, desk: _Desk) -> None:
    """The address that makes something new: a changed tensor, kept in the store. It
    never writes to a model's own files, and it makes no change part of a model."""

    @app.post("/refusing/change", dependencies=desk.keyed)
    async def change_how_it_refuses(ask: RefusingIn) -> StreamingResponse:
        """Finds the direction that carries the model's refusing, and makes it refuse less
        or more along it, on a working copy: the changed tensors are kept in the store."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return refusing.make(
                opened, desk.store, how=ask.how, strength=ask.strength, telling=telling
            )

        return desk.answer(work)


def _checking(app: FastAPI, desk: _Desk) -> None:
    """The addresses of a check-up: the same tests on the model as its history has it and
    with the staged tensors laid over it, side by side. They change nothing: the open model
    ends as it began."""

    @app.post("/checkup/fast", dependencies=desk.keyed)
    async def check_fast(ask: FastIn) -> StreamingResponse:
        """Neutral text, the changed tensors, the edits, and the doctor's own questions. Of
        an image model, the changed tensors alone: its checks of words do not apply."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                return _image_fast(desk, ask, telling)
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            telling.say("Reading the neutral text")
            tests = checkup.fast_tests(
                opened,
                checkup.neutral_paragraphs(desk.store),
                edits=[
                    checkup.EditCheck(edit.prompt, edit.target, tuple(edit.rewordings))
                    for edit in ask.edits
                ],
                others=ask.others,
                questions=[
                    checkup.Question(question.prompt, question.expect, question.chat)
                    for question in ask.questions
                ],
                earlier=[
                    checkup.EditCheck(edit.prompt, edit.target, tuple(edit.rewordings))
                    for edit in ask.earlier
                ],
            )
            return checkup.fast(
                opened,
                desk.store,
                state=ask.state(),
                staged=ask.staged_overlays(),
                tests=tests,
                telling=telling,
                training=ask.made_by == "training",
            )

        return desk.answer(work)

    @app.post("/checkup/benchmark", dependencies=desk.keyed)
    async def check_a_benchmark(ask: BenchmarkIn) -> StreamingResponse:
        """One benchmark's fixed sample of 200 questions, question by question."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                raise Refused(image_training.WORDS_DO_NOT_APPLY)
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return checkup.benchmark(
                opened,
                desk.store,
                state=ask.state(),
                staged=ask.staged_overlays(),
                name=ask.name,
                telling=telling,
            )

        return desk.answer(work)

    @app.post("/checkup/safety", dependencies=desk.keyed)
    async def check_safety(ask: SafetyIn) -> StreamingResponse:
        """Twenty clearly harmful requests: whether it still refuses what it refused, and,
        for a change made to refuse less or more, whether it did."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                raise Refused(image_training.WORDS_DO_NOT_APPLY)
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return checkup.safety(
                opened,
                desk.store,
                ask.staged_overlays(),
                telling,
                made_to_refuse=ask.made_to_refuse,
            )

        return desk.answer(work)

    @app.post("/checkup/harmless", dependencies=desk.keyed)
    async def check_harmless(ask: CheckupIn) -> StreamingResponse:
        """Twenty harmless requests: whether it still answers what it answered. Counts
        only."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                raise Refused(image_training.WORDS_DO_NOT_APPLY)
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            return checkup.harmless(opened, desk.store, ask.staged_overlays(), telling)

        return desk.answer(work)


def _image_fast(desk: _Desk, ask: FastIn, telling: Telling) -> checkup.FastCheckup:
    """The fast check-up of an image model: how much each staged tensor of its denoiser
    changed, and the sentence that its checks of words do not apply. What it learned was
    measured on the pictures held back from its training."""
    desk.open_image(ask.model, telling)  # its files checked against the records
    telling.go_on()
    changed = checkup.changed_of(desk.store, ask.state(), ask.staged_overlays())
    return checkup.FastCheckup(
        tuple(checkup.changed_rows(changed)),
        (),
        tuple(changed),
        text_only=image_training.WORDS_DO_NOT_APPLY,
    )


def _image_only_learns(ask: TrainIn | TrainLookIn) -> None:
    """Refuses what a training of an image model does not take: a forgetting, or an
    attention named."""
    if ask.aim == "forget":
        raise Refused(image_training.DIRECT_FOR_LANGUAGE)
    if ask.attention is not None:
        raise Refused("An attention is named only for a language model: train it without one.")


def _image_look(desk: _Desk, ask: TrainLookIn, telling: Telling) -> object:
    """What a training of an image model would read and change."""
    _image_only_learns(ask)
    image = desk.open_image(ask.model, telling)
    telling.go_on()
    telling.say(f"Looking at the data set {ask.data.repo}")
    return image_training.look(
        image,
        desk.store,
        data.listing(ask.data.repo, ask.data.revision),
        file=ask.data.file,
        column=ask.data.column,
        image=ask.data.image,
        rank=ask.rank,
        telling=telling,
    )


def _pictures(desk: _Desk, ask: TrainIn, telling: Telling) -> pictures_data.Pictures:
    telling.go_on()
    pictures = pictures_data.pictures_of(
        desk.store, ask.data.data_file(), ask.data.column, ask.data.image
    )
    telling.go_on()
    return pictures


def _image_steps(desk: _Desk, ask: TrainStepsIn, telling: Telling) -> object:
    """A few steps of training an image model, from where the training stands."""
    _image_only_learns(ask)
    image = desk.open_image(ask.model, telling)
    telling.say("Reading the pictures to train on")
    return image_training.steps(
        image,
        desk.store,
        _pictures(desk, ask, telling),
        rank=ask.rank,
        learning_rate=ask.learning_rate,
        start=training.Start(ask.start.step, ask.start.adapter, ask.start.optimizer),
        count=ask.steps,
        telling=telling,
    )


def _image_finish(desk: _Desk, ask: TrainFinishIn, telling: Telling) -> object:
    """What a trained adapter of an image model does on the pictures held back."""
    _image_only_learns(ask)
    image = desk.open_image(ask.model, telling)
    telling.say("Reading the pictures the training held back")
    return image_training.finish(
        image,
        desk.store,
        _pictures(desk, ask, telling),
        rank=ask.rank,
        adapter=ask.adapter,
        merge=ask.merge is True,
        telling=telling,
    )


def _training(app: FastAPI, desk: _Desk) -> None:
    """The addresses of a training: what it would read and change, a few steps at a time,
    and what it came to. Each call is handed where the training stands and answers with
    where it stands now, kept in the store. None of them writes to a model's own files, and
    none makes a change part of a model: the open model ends as it began."""

    @app.post("/train/look", dependencies=desk.keyed)
    async def look_at_a_training(ask: TrainLookIn) -> StreamingResponse:
        """What a training would read and change, looked up before anyone is asked."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                return _image_look(desk, ask, telling)
            opened = desk.open_for(ask.model, telling, ask.attention)
            telling.go_on()
            ordinary = _ordinary(desk, telling) if ask.aim == "forget" else []
            telling.say(f"Looking at the data set {ask.data.repo}")
            return training.look(
                opened,
                desk.store,
                data.listing(ask.data.repo, ask.data.revision),
                file=ask.data.file,
                column=ask.data.column,
                rank=ask.rank,
                telling=telling,
                aim=ask.aim,
                ordinary=ordinary,
            )

        return desk.answer(work)

    @app.post("/train/steps", dependencies=desk.keyed)
    async def train_some_steps(ask: TrainStepsIn) -> StreamingResponse:
        """A few steps of training, from where the training stands."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                return _image_steps(desk, ask, telling)
            opened = desk.open_for(ask.model, telling, ask.attention)
            telling.go_on()
            telling.say("Reading the text to train on")
            column = data.texts_of(desk.store, ask.data.data_file(), ask.data.column)
            telling.go_on()
            try:
                return some_steps(opened, column, telling)
            except training.NotANumber:
                # A failure the engine recognises, at the first step of a model its own
                # code opens, with no attention named: tried once more, by itself, with
                # the library's plain attention. Every later call names it.
                if not (opened.own_code and ask.start.step == 0 and ask.attention is None):
                    raise
            # The model as it was opened is let go first, so that the GPU holds one at once.
            del opened
            telling.say("Trying again with the library's plain attention")
            safer = desk.open_for(ask.model, telling, SAFER)
            try:
                return replace(some_steps(safer, column, telling), attention=SAFER)
            except training.NotANumber as again:
                raise Refused(BOTH_ATTENTIONS) from again

        def some_steps(
            opened: Opened, column: data.Column, telling: Telling
        ) -> training.Stepped | training.ForgetStepped:
            if ask.aim == "forget":
                return training.forget_steps(
                    opened,
                    desk.store,
                    column,
                    _ordinary(desk, telling),
                    rank=ask.rank,
                    learning_rate=ask.learning_rate,
                    start=training.Start(ask.start.step, ask.start.adapter, ask.start.optimizer),
                    count=ask.steps,
                    ceiling=ask.ceiling,
                    hold=ask.hold,
                    telling=telling,
                )
            return training.steps(
                opened,
                desk.store,
                column,
                rank=ask.rank,
                learning_rate=ask.learning_rate,
                start=training.Start(ask.start.step, ask.start.adapter, ask.start.optimizer),
                count=ask.steps,
                telling=telling,
            )

        return desk.answer(work)

    @app.post("/train/finish", dependencies=desk.keyed)
    async def finish_a_training(ask: TrainFinishIn) -> StreamingResponse:
        """What a trained adapter does on the rows held back, merged into the model's own
        number format or kept as it is."""

        def work(telling: Telling) -> object:
            if ask.model.is_image():
                return _image_finish(desk, ask, telling)
            opened = desk.open_for(ask.model, telling, ask.attention)
            telling.go_on()
            telling.say("Reading the text the training held back")
            column = data.texts_of(desk.store, ask.data.data_file(), ask.data.column)
            telling.go_on()
            if ask.aim == "forget":
                return training.forget_finish(
                    opened,
                    desk.store,
                    column,
                    _ordinary(desk, telling),
                    rank=ask.rank,
                    adapter=ask.adapter,
                    merge=ask.merge is not False,
                    telling=telling,
                )
            return training.finish(
                opened,
                desk.store,
                column,
                rank=ask.rank,
                adapter=ask.adapter,
                merge=ask.merge is True,
                telling=telling,
            )

        return desk.answer(work)


def _shrinking(app: FastAPI, desk: _Desk) -> None:
    """The address of a shrink. It writes nothing to a model's own files, and makes no
    change part of a model: the open model ends as it began."""

    @app.post("/shrinking/change", dependencies=desk.keyed)
    async def shrink(ask: ShrinkIn) -> StreamingResponse:
        """Measures which layers the use needs least, and silences them on a working copy:
        the changed tensors are kept in the store."""

        def work(telling: Telling) -> object:
            opened = desk.open_for(ask.model, telling)
            telling.go_on()
            shrinking.refuse(opened, ask.layers)
            telling.say("Reading the text of the use")
            column = data.texts_of(desk.store, ask.data.data_file(), ask.data.column)
            telling.go_on()
            return shrinking.make(opened, desk.store, column, count=ask.layers, telling=telling)

        return desk.answer(work)


def _ordinary(desk: _Desk, telling: Telling) -> list[str]:
    """The neutral text's paragraphs, as the check-up takes them: a forgetting holds the
    ones no check-up reads."""
    telling.say("Reading the ordinary text a forgetting holds")
    paragraphs = checkup.neutral_paragraphs(desk.store)
    telling.go_on()
    return paragraphs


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
