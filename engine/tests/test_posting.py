"""Posting a changed model to a private repository of the person's own, with a made-up Hub."""

from __future__ import annotations

import json
import logging
import threading
import time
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
from lobotoroboto_engine.posting import MARK, Seen
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.work import Stopped, Telling

KEY = "k" * 40
TOKEN = "hf_oauth_made_up_token_0123456789"
TENSOR = "model.layers.3.mlp.down_proj.weight"
TO = "ada/tiny-llama-lobotoroboto"
COMMIT = "c" * 40
_load = cast(Any, safetensors.torch.load)


class Refusing(Exception):  # noqa: N818  (a made-up answer of the Hub's)
    """What the Hub's client raises, with the status it answered with."""

    def __init__(self, status: int, words: str = "") -> None:
        super().__init__(words or f"the Hub answered {status}")
        self.response = type("Response", (), {"status_code": status})()


class MadeUpHub:
    """The Hub, as far as posting reaches it: it keeps what is uploaded, byte for byte."""

    def __init__(self, there: Seen | None = None) -> None:
        self.there = there
        self.created: list[str] = []
        self.uploads: list[dict[str, bytes]] = []
        self.fail_upload: Exception | None = None
        self.hold: threading.Event | None = None

    def seen(self, repo: str) -> Seen | None:
        assert repo == TO
        return self.there

    def create_private(self, repo: str) -> None:
        self.created.append(repo)
        self.there = Seen(private=True, files=frozenset({".gitattributes"}))

    def upload(self, repo: str, folder: Path, message: str, *, replace: bool = False) -> str:
        assert repo == TO
        assert message
        if self.hold is not None:
            self.hold.wait(10)
        if self.fail_upload is not None:
            raise self.fail_upload
        sent = {
            path.relative_to(folder).as_posix(): path.read_bytes()
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        }
        self.uploads.append(sent)
        if self.there is not None:
            kept = {MARK} | set(sent) if replace else self.there.files | set(sent)
            if replace:
                kept |= {".gitattributes"}
            mark = sent[MARK].decode() if MARK in sent else self.there.mark
            self.there = Seen(self.there.private, frozenset(kept), mark)
        return COMMIT


def telling(stop: threading.Event | None = None) -> tuple[Telling, list[str]]:
    said: list[str] = []
    return Telling(said.append, stop or threading.Event()), said


def changed(tiny: Tiny) -> tuple[torch.Tensor, str]:
    """The tiny model's tensor, made something else, and kept in its store."""
    own = tensors.original(tiny.folder, tiny.files, TENSOR)
    made = (own.float() + 0.5).to(own.dtype)
    return made, tensors.keep(tiny.store, made)


def posted(tiny: Tiny, hub: MadeUpHub, overlays: list[Overlay], body: str = "# The record\n"):
    told, said = telling()
    done = posting.post(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        to=TO,
        license_name="apache-2.0",
        body=body,
        hub=hub,
        telling=told,
    )
    return done, said


def test_what_is_uploaded_is_the_models_own_files_with_the_kept_tensor_laid_over(
    tiny: Tiny,
) -> None:
    made, name = changed(tiny)
    hub = MadeUpHub()
    done, said = posted(tiny, hub, [Overlay(TENSOR, name)])
    assert done.repo == TO
    assert done.url == f"https://huggingface.co/{TO}"
    assert done.revision == COMMIT
    # Created private, and marked as LobotoRoboto's before anything else was sent.
    assert hub.created == [TO]
    assert list(hub.uploads[0]) == [MARK]
    sent = hub.uploads[1]
    own = {file.path for file in tiny.files}
    assert set(sent) == own | {"README.md", MARK}
    for file in tiny.files:
        if file.path != "model.safetensors":
            assert sent[file.path] == (tiny.folder / file.path).read_bytes(), file.path
    # The weights: every tensor as it was, but the one a kept change made something else.
    before = cast(dict[str, torch.Tensor], _load((tiny.folder / "model.safetensors").read_bytes()))
    after = cast(dict[str, torch.Tensor], _load(sent["model.safetensors"]))
    assert set(after) == set(before)
    for tensor, numbers in before.items():
        if tensor == TENSOR:
            assert torch.equal(after[tensor], made)
            assert not torch.equal(after[tensor], numbers)
        else:
            assert torch.equal(after[tensor], numbers), tensor
        assert after[tensor].dtype == numbers.dtype
    # Byte for byte what the engine's one writer makes of exactly that, with the file's notes.
    expected = dict(before)
    expected[TENSOR] = made
    opened = cast(Any, safetensors.safe_open)
    with opened(tiny.folder / "model.safetensors", framework="pt") as reader:
        notes = reader.metadata()
    tensors.write(tiny.store.root / "expected.safetensors", expected, notes)
    assert sent["model.safetensors"] == (tiny.store.root / "expected.safetensors").read_bytes()
    assert json.loads(sent[MARK]) == {
        "base_model": tiny.repo,
        "base_revision": tiny.revision,
        "made_by": "LobotoRoboto",
    }
    assert any(line.startswith("Uploading") for line in said)
    # Nothing of the model's own changed.
    for file in tiny.files:
        assert (tiny.folder / file.path).stat().st_size == file.size


def test_the_card_names_the_base_model_and_holds_the_record_it_was_handed(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub()
    posted(tiny, hub, [Overlay(TENSOR, name)], body="# What was changed\n\nOne fact.\n")
    card = hub.uploads[1]["README.md"].decode()
    assert card == (
        "---\n"
        f'base_model: "{tiny.repo}"\n'
        "base_model_relation: finetune\n"
        'license: "apache-2.0"\n'
        "tags:\n"
        "- lobotoroboto\n"
        "---\n"
        "\n"
        "# What was changed\n\nOne fact.\n"
    )
    # Without a known license, none is said.
    assert "license" not in posting.card("a/b", None, "x")
    # A model that was changed to refuse less is labelled in the card's own metadata, by
    # the two tags the engine knows, in its own order, each once. No other tag is taken.
    labelled = posting.card("a/b", None, "x", ["not-for-all-audiences", "abliterated"])
    assert "tags:\n- lobotoroboto\n- abliterated\n- not-for-all-audiences\n---\n" in labelled
    assert "abliterated" not in posting.card("a/b", None, "x")
    with pytest.raises(Refused):
        posting.card("a/b", None, "x", ["anything-else"])
    # Nothing in a name can end the front matter early.
    assert posting.card('a/b"\n---', None, "x").count("\n---\n") == 1


def test_a_repository_that_lobotoroboto_did_not_make_is_never_written_to(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub(Seen(private=True, files=frozenset({".gitattributes", "README.md"})))
    with pytest.raises(Refused, match="LobotoRoboto did not make it"):
        posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.uploads == []
    assert hub.created == []


def test_one_whose_name_is_taken_where_the_app_cannot_see_it_is_refused(tiny: Tiny) -> None:
    _made, name = changed(tiny)

    class Taken(MadeUpHub):
        def create_private(self, repo: str) -> None:
            raise Refusing(409)

    hub = Taken()
    with pytest.raises(Refused, match="did not make it"):
        posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.uploads == []


def test_a_repository_of_its_own_that_is_public_now_is_not_posted_to(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    ours = posting.mark(tiny.repo, tiny.revision)
    hub = MadeUpHub(Seen(False, frozenset({".gitattributes", MARK}), ours))
    with pytest.raises(Refused, match="public now"):
        posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.uploads == []


def test_one_it_made_before_is_posted_to_again(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    ours = posting.mark(tiny.repo, tiny.revision)
    hub = MadeUpHub(Seen(True, frozenset({".gitattributes", MARK, "README.md"}), ours))
    done, _said = posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.created == []
    assert len(hub.uploads) == 1
    assert done.revision == COMMIT


def test_a_repository_that_holds_another_model_is_refused_and_nothing_is_sent(
    tiny: Tiny,
) -> None:
    _made, name = changed(tiny)
    for said in [
        posting.mark("other/model", tiny.revision),
        posting.mark(tiny.repo, "e" * 40),
        "not json",
        "[1]",
        # A marker that names no base model is not one LobotoRoboto wrote.
        '{"made_by": "LobotoRoboto"}',
    ]:
        hub = MadeUpHub(Seen(True, frozenset({".gitattributes", MARK, "x.bin"}), said))
        with pytest.raises(Refused, match=r"holds another model you posted\. Choose another name"):
            posted(tiny, hub, [Overlay(TENSOR, name)])
        assert hub.uploads == []
        assert hub.created == []


def test_posting_the_same_model_twice_leaves_only_the_second_postings_files(
    tiny: Tiny,
) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub(
        Seen(
            True,
            frozenset({".gitattributes", MARK, "old.bin"}),
            posting.mark(tiny.repo, tiny.revision),
        )
    )
    posted(tiny, hub, [Overlay(TENSOR, name)], body="# First\n")
    posted(tiny, hub, [Overlay(TENSOR, name)], body="# Second\n")
    assert hub.there is not None
    assert hub.there.files == {file.path for file in tiny.files} | {
        "README.md",
        MARK,
        ".gitattributes",
    }
    assert b"# Second" in hub.uploads[1]["README.md"]
    assert json.loads(hub.there.mark or "") == json.loads(posting.mark(tiny.repo, tiny.revision))


def test_an_empty_repository_without_a_marker_is_still_accepted(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub(Seen(private=True, files=frozenset({".gitattributes"})))
    done, _said = posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.created == []
    assert done.revision == COMMIT


def test_the_hubs_client_replaces_and_keeps_the_marker() -> None:
    code = Path(posting.__file__).read_text()
    assert 'delete_patterns="*" if replace else None' in code


def test_a_model_with_nothing_kept_and_a_tensor_it_does_not_have_are_refused(tiny: Tiny) -> None:
    hub = MadeUpHub()
    with pytest.raises(Refused, match="nothing to post"):
        posted(tiny, hub, [])
    _made, name = changed(tiny)
    with pytest.raises(Refused, match="does not have"):
        posted(tiny, hub, [Overlay("model.layers.99.mlp.down_proj.weight", name)])
    assert hub.uploads == []


def test_a_model_whose_files_were_changed_is_not_posted(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    (tiny.folder / "config.json").write_text("{}")
    hub = MadeUpHub()
    with pytest.raises(Refused, match="not the file the records name"):
        posted(tiny, hub, [Overlay(TENSOR, name)])
    assert hub.uploads == []


def test_a_stopped_posting_stops(tiny: Tiny) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub()
    hub.hold = threading.Event()
    stop = threading.Event()
    told, _said = telling(stop)
    threading.Timer(0.3, stop.set).start()
    started = time.monotonic()
    with pytest.raises(Stopped):
        posting.post(
            tiny.store,
            repo=tiny.repo,
            revision=tiny.revision,
            files=tiny.files,
            overlays=[Overlay(TENSOR, name)],
            to=TO,
            license_name=None,
            body="x",
            hub=hub,
            telling=told,
        )
    assert time.monotonic() - started < 5
    hub.hold.set()


def lines_of(client: TestClient, body: dict[str, Any], token: str | None) -> list[dict[str, Any]]:
    headers = {"x-engine-key": KEY, **({} if token is None else {"x-hub-token": token})}
    with client.stream("POST", "/publish", json=body, headers=headers) as response:
        assert response.status_code == 200
        return [json.loads(line) for line in response.iter_lines() if line]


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
        "license": "apache-2.0",
        "card": "# The record\n",
    }


def test_the_engine_posts_with_the_token_it_is_handed_and_never_says_it(
    tiny: Tiny, caplog: pytest.LogCaptureFixture
) -> None:
    _made, name = changed(tiny)
    hub = MadeUpHub()
    handed: list[str] = []

    def hub_for(token: str) -> MadeUpHub:
        handed.append(token)
        return hub

    client = TestClient(create_app(tiny.store, KEY, hub_for=hub_for))
    lines = lines_of(client, body_of(tiny, name), TOKEN)
    assert handed == [TOKEN]
    assert lines[-1] == {
        "done": {
            "repo": TO,
            "url": f"https://huggingface.co/{TO}",
            "revision": COMMIT,
            "files": sorted({file.path for file in tiny.files} | {"README.md", MARK}),
        }
    }
    # The Hub refuses, and its own words carry the token: none of them is passed on.
    caplog.set_level(logging.DEBUG)
    hub.fail_upload = Refusing(500, f"server error for token {TOKEN}")
    lines = lines_of(client, body_of(tiny, name), TOKEN)
    assert "refused" in lines[-1]
    assert TOKEN not in json.dumps(lines)
    assert TOKEN not in caplog.text
    hub.fail_upload = Refusing(401, TOKEN)
    lines = lines_of(client, body_of(tiny, name), TOKEN)
    assert "Sign in again" in lines[-1]["refused"]
    assert TOKEN not in json.dumps(lines) + caplog.text


def test_a_posting_without_the_persons_token_is_turned_away_without_repeating_it(
    tiny: Tiny,
) -> None:
    client = TestClient(create_app(tiny.store, KEY, hub_for=lambda _token: MadeUpHub()))
    _made, name = changed(tiny)
    headers = {"x-engine-key": KEY}
    assert client.post("/publish", json=body_of(tiny, name), headers=headers).status_code == 400
    odd = "short"
    answer = client.post(
        "/publish", json=body_of(tiny, name), headers={**headers, "x-hub-token": odd}
    )
    assert answer.status_code == 400
    assert odd not in answer.text
    # Without the engine's own key, nothing at all.
    assert client.post("/publish", json=body_of(tiny, name)).status_code == 401
    # And a name the Hub does not take is refused before anything is done.
    for to in ["ada/two--dashes", "ada/x.git", "no-owner", "ada/-x"]:
        wrong = {**body_of(tiny, name), "to": to}
        response = client.post("/publish", json=wrong, headers={**headers, "x-hub-token": TOKEN})
        assert response.status_code == 422, to
        assert TOKEN not in response.text


def test_posting_creates_a_repository_private_and_has_no_way_to_make_one_public() -> None:
    text = Path(posting.__file__).read_text()
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert code.count("create_repo(") == 1
    assert 'create_repo(repo, repo_type="model", private=True, exist_ok=False)' in code
    assert "visibility" not in code
    assert "private=False" not in code
    assert "update_repo_settings" not in code
