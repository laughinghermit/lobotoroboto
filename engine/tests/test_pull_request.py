"""A pull request with a changed model's files, on a repository of the Hub's, with a made-up Hub."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import safetensors.torch
import torch
from conftest import Tiny
from fastapi.testclient import TestClient

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.posting import PullRequested
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.work import Telling

KEY = "k" * 40
TOKEN = "hf_oauth_made_up_token_0123456789"
TENSOR = "model.layers.3.mlp.down_proj.weight"
TO = "some-org/the-model"
HEAD = "d" * 40
OPENED = "e" * 40
# One commit's file of the log, as the app hands it.
ENTRY = f"lobotoroboto-log/{'a' * 64}.md"
LOG = {ENTRY: f"# Commit {'a' * 64}\n"}
_load = cast(Any, safetensors.torch.load)


class MadeUpPullRequestHub:
    """The Hub as far as a pull request reaches it. It has no way to create a repository or
    to write to a branch: only to read, to open a pull request, and to mark one ready. As the
    real Hub does (tried on 2026-11-28), it opens a program's pull request as a draft."""

    def __init__(self, tiny: Tiny, *, holds: bool = True) -> None:
        self.commits: frozenset[str] = frozenset(
            {HEAD, "f" * 40, *([tiny.revision] if holds else [])}
        )
        self.files = {record.path: record.sha256 for record in tiny.files}
        self.found = True
        self.by_all = False
        self.fail: Exception | None = None
        self.open: list[PullRequested] = []
        self.sent: list[dict[str, Any]] = []
        # Whether the person's sign-in may change a discussion, and who was marked ready.
        self.may_mark = True
        self.marked: list[int] = []

    def history(self, repo: str) -> tuple[str, frozenset[str], bool] | None:
        assert repo == TO
        if self.fail is not None:
            raise self.fail
        return (HEAD, self.commits, self.by_all) if self.found else None

    def fingerprints(self, repo: str, revision: str, paths: Sequence[str]) -> dict[str, str | None]:
        assert repo == TO
        assert revision == HEAD
        return {path: self.files[path] for path in paths if path in self.files}

    def open_already(self, repo: str, title: str) -> PullRequested | None:
        return next((each for each in self.open if each.repo == repo), None)

    def open_pull_request(
        self, repo: str, folder: Path, *, title: str, description: str, parent: str
    ) -> PullRequested:
        files = {
            path.relative_to(folder).as_posix(): path.read_bytes()
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        }
        self.sent.append(
            {"title": title, "description": description, "parent": parent, "files": files}
        )
        done = PullRequested(
            repo, 7, f"https://huggingface.co/{repo}/discussions/7", OPENED, draft=True
        )
        self.open.append(done)
        return done

    def mark_ready(self, repo: str, number: int) -> bool:
        if not self.may_mark:
            return False
        self.marked.append(number)
        self.open = [
            PullRequested(each.repo, each.number, each.url, each.head, draft=False)
            if each.number == number
            else each
            for each in self.open
        ]
        return True


def telling() -> tuple[Telling, list[str]]:
    said: list[str] = []
    return Telling(said.append, threading.Event()), said


def changed(tiny: Tiny) -> tuple[torch.Tensor, str]:
    own = tensors.original(tiny.folder, tiny.files, TENSOR)
    made = (own.float() + 0.5).to(own.dtype)
    return made, tensors.keep(tiny.store, made)


def opened(
    tiny: Tiny,
    hub: MadeUpPullRequestHub,
    name: str,
    log: dict[str, str] | None = None,
    log_at: str = HEAD,
    *,
    read_by_all: bool = False,
    tensor: str = TENSOR,
):
    told, said = telling()
    done = posting.open_pull_request(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=[Overlay(tensor, name)],
        to=TO,
        title="legal: 2 commits",
        description="# The log of legal\n",
        log=LOG if log is None else log,
        log_at=log_at,
        read_by_all=read_by_all,
        hub=hub,
        telling=told,
    )
    return done, said


def test_it_sends_only_the_changed_weight_file_from_the_head_it_checked(tiny: Tiny) -> None:
    made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    done, _said = opened(tiny, hub, name)
    assert done == PullRequested(
        TO, 7, f"https://huggingface.co/{TO}/discussions/7", OPENED, draft=False
    )
    assert hub.marked == [7]
    [sent] = hub.sent
    assert sent["parent"] == HEAD
    assert sent["title"] == "legal: 2 commits"
    assert sent["description"] == "# The log of legal\n"
    # The weights file that holds the changed tensor, and the log: no card, no marker.
    assert set(sent["files"]) == {"model.safetensors", ENTRY}
    after = cast(dict[str, torch.Tensor], _load(sent["files"]["model.safetensors"]))
    assert torch.equal(after[TENSOR], made)
    before = cast(dict[str, torch.Tensor], _load((tiny.folder / "model.safetensors").read_bytes()))
    for tensor, numbers in before.items():
        if tensor != TENSOR:
            assert torch.equal(after[tensor], numbers), tensor


def test_the_log_goes_as_a_file_for_each_commit_and_nothing_else_of_it(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    other = f"lobotoroboto-log/{'b' * 64}.md"
    opened(tiny, hub, name, log={ENTRY: "one\n", other: "two\n"})
    [sent] = hub.sent
    assert set(sent["files"]) == {"model.safetensors", ENTRY, other}
    assert sent["files"][ENTRY] == b"one\n"


def test_two_pull_requests_from_one_revision_touch_no_common_file_of_the_log(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    alice, bob = MadeUpPullRequestHub(tiny), MadeUpPullRequestHub(tiny)
    opened(tiny, alice, name, log={f"lobotoroboto-log/{'1' * 64}.md": "alice\n"})
    opened(tiny, bob, name, log={f"lobotoroboto-log/{'2' * 64}.md": "bob\n"})
    logs = [
        {path for path in each.sent[0]["files"] if path.startswith("lobotoroboto-log/")}
        for each in (alice, bob)
    ]
    assert logs[0]
    assert logs[1]
    assert not logs[0] & logs[1]


def test_a_file_of_the_log_that_is_there_already_is_never_written_again(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    hub.files[ENTRY] = "f" * 64
    with pytest.raises(Refused, match="each is written once"):
        opened(tiny, hub, name)
    assert hub.sent == []
    with pytest.raises(Refused, match="its commit's hash"):
        opened(tiny, MadeUpPullRequestHub(tiny), name, log={"README.md": "x\n"})


def test_a_repository_that_moved_on_since_its_log_was_read_is_refused(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    with pytest.raises(Refused, match="moved on while the pull request was being made"):
        opened(tiny, hub, name, log_at="f" * 40)
    assert hub.sent == []


def test_a_repository_whose_history_does_not_hold_the_model_is_refused(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny, holds=False)
    with pytest.raises(Refused, match="does not hold the model this one began from"):
        opened(tiny, hub, name)
    assert hub.sent == []
    hub.found = False
    with pytest.raises(Refused, match="No model repository named some-org/the-model"):
        opened(tiny, hub, name)


def test_a_file_changed_there_since_is_refused_and_nothing_is_sent(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    hub.files["model.safetensors"] = "9" * 64
    with pytest.raises(Refused) as refused:
        opened(tiny, hub, name)
    words = str(refused.value)
    assert "model.safetensors was changed since" in words
    assert TENSOR in words
    assert "undo what changed there" in words
    # One whose fingerprint the Hub does not record cannot be told, and is refused as such.
    hub.files["model.safetensors"] = cast(str, None)
    with pytest.raises(Refused, match="cannot be told without downloading it"):
        opened(tiny, hub, name)
    del hub.files["model.safetensors"]
    with pytest.raises(Refused, match=r"has no model\.safetensors now"):
        opened(tiny, hub, name)
    assert hub.sent == []


def test_sent_again_it_is_the_same_pull_request(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    first, said = opened(tiny, hub, name)
    assert any(line.startswith("Opened #7") for line in said)
    again, said = opened(tiny, hub, name)
    assert again == first
    assert len(hub.sent) == 1
    assert hub.marked == [7]
    assert any("open already" in line for line in said)


def test_a_draft_that_could_not_be_marked_ready_is_said_and_made_ready_on_a_retry(
    tiny: Tiny,
) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    hub.may_mark = False
    done, said = opened(tiny, hub, name)
    assert done.draft
    assert not any(line.startswith("Opened") for line in said)
    assert any("is a draft" in line and "Mark it ready there" in line for line in said)
    # A draft found on a retry is the same pull request, and is marked ready then.
    hub.may_mark = True
    again, said = opened(tiny, hub, name)
    assert (again.number, again.draft) == (7, False)
    assert len(hub.sent) == 1
    assert hub.marked == [7]
    assert any("ready to be merged now" in line for line in said)
    # One found ready is left as it is.
    opened(tiny, hub, name)
    assert hub.marked == [7]


def test_a_file_there_that_is_exactly_this_models_says_its_changes_are_there(
    tiny: Tiny,
) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    opened(tiny, hub, name)
    # Its pull request was merged: the file there is the one this model's history makes.
    sent = hub.sent[0]["files"]["model.safetensors"]
    hub.files["model.safetensors"] = hashlib.sha256(sent).hexdigest()
    with pytest.raises(Refused) as refused:
        opened(tiny, hub, name)
    words = str(refused.value)
    assert "holds this model's changes already" in words
    assert "`examine` with `pull: true`" in words
    assert "would undo" not in words
    assert len(hub.sent) == 1


def test_what_a_pull_request_reaches_of_the_hub_creates_and_overwrites_nothing() -> None:
    for method in ("create_private", "upload", "seen"):
        assert not hasattr(posting.PullRequestHub, method), method
    text = Path(posting.__file__).read_text()
    body = text[text.index("class _PullRequestHub") : text.index("def pull_request_hub_for")]
    assert "create_repo" not in body
    assert "delete_patterns" not in body
    assert body.count("create_pr=True") == 1
    assert "parent_commit=parent" in body


def body_of(tiny: Tiny, name: str) -> dict[str, Any]:
    return {
        "model": {
            "repo": tiny.repo,
            "revision": tiny.revision,
            "files": [
                {"path": file.path, "size": file.size, "sha256": file.sha256} for file in tiny.files
            ],
            "tensors": [{"name": TENSOR, "sha256": name}],
        },
        "to": TO,
        "title": "legal: 2 commits",
        "description": "# The log of legal\n",
        "log": LOG,
        "log_at": HEAD,
        "read_by_all": False,
    }


def test_the_engine_opens_it_with_the_token_it_is_handed_and_never_says_it(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    handed: list[str] = []

    def hub_for(token: str) -> MadeUpPullRequestHub:
        handed.append(token)
        return hub

    client = TestClient(create_app(tiny.store, KEY, pull_request_hub_for=hub_for))
    headers = {"x-engine-key": KEY, "x-hub-token": TOKEN}
    with client.stream("POST", "/pull-request", json=body_of(tiny, name), headers=headers) as r:
        assert r.status_code == 200
        lines = [json.loads(line) for line in r.iter_lines() if line]
    assert handed == [TOKEN]
    assert lines[-1] == {
        "done": {
            "repo": TO,
            "number": 7,
            "url": f"https://huggingface.co/{TO}/discussions/7",
            "head": OPENED,
            "draft": False,
        }
    }
    assert TOKEN not in json.dumps(lines)
    # Without the person's token, or with a title of two lines, nothing is done.
    without = client.post("/pull-request", json=body_of(tiny, name), headers={"x-engine-key": KEY})
    assert without.status_code == 400
    two = {**body_of(tiny, name), "title": "one\ntwo"}
    assert client.post("/pull-request", json=two, headers=headers).status_code == 422


def test_a_repository_everyone_can_read_now_is_refused_where_the_yes_said_not(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    hub.by_all = True
    with pytest.raises(Refused, match="Everyone can read some-org/the-model now"):
        opened(tiny, hub, name)
    assert hub.sent == []
    # Where the yes said so, it goes.
    done, _ = opened(tiny, hub, name, read_by_all=True)
    assert done.number == 7


class Answered(Exception):  # noqa: N818  (a made-up answer of the Hub's)
    def __init__(self, status: int) -> None:
        super().__init__(f"the Hub answered {status} for {TOKEN}")
        self.response = type("Response", (), {"status_code": status})()


def test_what_the_hub_refuses_is_said_in_a_pull_requests_own_words(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)
    for status, words in [
        (403, "did not let LobotoRoboto open a pull request on some-org/the-model"),
        (409, "some-org/the-model moved while the pull request was being opened"),
        (404, "No model repository named some-org/the-model"),
        (401, "Sign in again in the window"),
        (500, "could not open the pull request right now"),
    ]:
        hub.fail = Answered(status)
        with pytest.raises(Refused) as refused:
            opened(tiny, hub, name)
        said = str(refused.value)
        assert words in said, status
        # Never a posting's words, and never the token the Hub's error carried.
        assert "make a repository" not in said
        assert "Choose another name" not in said
        assert TOKEN not in said


def test_a_shrink_that_rewrites_more_than_weights_is_never_sent(
    tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    _made, name = changed(tiny)
    hub = MadeUpPullRequestHub(tiny)

    def renumbered(*_args: object, into: Path, **_kwargs: object) -> list[str]:
        # As a shrink's build is: the configuration written again, layers numbered on.
        (into / "config.json").write_text("{}")
        return ["config.json"]

    monkeypatch.setattr(posting, "build", renumbered)
    with pytest.raises(Refused, match="A shrink stands in this model"):
        opened(tiny, hub, name)
    assert hub.sent == []


def test_the_hubs_fingerprint_of_a_file_is_read_where_its_client_keeps_it() -> None:
    from huggingface_hub.hf_api import RepoFile  # noqa: PLC0415

    oid = "a" * 64
    found = [
        RepoFile(
            path="model.safetensors",
            size=10,
            oid="b" * 40,
            lfs={"size": 10, "oid": oid, "pointerSize": 130},
        ),
        RepoFile(path="config.json", size=2, oid="c" * 40),
    ]

    class Api:
        def get_paths_info(self, *_args: object, **_kwargs: object) -> list[RepoFile]:
            return found

    hub = posting.pull_request_hub_for(TOKEN)
    # The Hub's client, made to answer as the Hub answers, with nothing sent anywhere.
    cast(Any, hub)._api = Api()
    assert hub.fingerprints(TO, HEAD, ["model.safetensors", "config.json"]) == {
        "model.safetensors": oid,
        "config.json": None,
    }


def test_it_sends_the_file_that_holds_the_tensor_in_any_family(other: Tiny) -> None:
    opened_with: Any = safetensors.safe_open
    record = next(each for each in other.files if each.path.endswith(".safetensors"))
    with opened_with(other.folder / record.path, framework="pt") as reader:
        name = next(key for key in reader.keys() if any(part.isdigit() for part in key.split(".")))  # noqa: SIM118
    own = tensors.original(other.folder, other.files, name)
    kept = tensors.keep(other.store, (own.float() + 0.5).to(own.dtype))
    hub = MadeUpPullRequestHub(other)
    done, _ = opened(other, hub, kept, tensor=name)
    assert done.number == 7
    [sent] = hub.sent
    assert set(sent["files"]) == {record.path, ENTRY}
