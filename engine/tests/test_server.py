from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import LANGUAGE_RECIPE, Tiny, fetched_from
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine import server as server_module
from lobotoroboto_engine.language import (
    data,
    tensors,
)
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import FileRecord, LocalStore, sha256_of
from lobotoroboto_engine.work import Stopped, Telling

KEY = "k" * 40


def model_of(tiny: Tiny) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [
            {"path": file.path, "size": file.size, "sha256": file.sha256} for file in tiny.files
        ],
    }


def lines_of(client: TestClient, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")
        return [json.loads(line) for line in response.iter_lines() if line]


@pytest.fixture
def client(tiny: Tiny) -> TestClient:
    return TestClient(create_app(tiny.store, KEY))


@pytest.mark.parametrize(
    "path",
    [
        "/look",
        "/fetch",
        "/diff",
        "/show",
        "/train/look",
        "/train/steps",
        "/train/finish",
        "/pull/compare",
        "/merge/combine",
    ],
)
@pytest.mark.parametrize("headers", [{}, {"x-engine-key": "x" * 40}, {"x-engine-key": ""}])
def test_a_call_without_the_key_is_turned_away(
    client: TestClient, path: str, headers: dict[str, str]
) -> None:
    response = client.post(path, json={"repo": "owner/name"}, headers=headers)
    assert response.status_code == 401


def test_the_engine_does_not_start_with_a_short_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 32"):
        create_app(LocalStore(tmp_path), "short")


def test_it_has_no_page_that_lists_what_it_does(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def _asked(tiny: Tiny, text: str = "The capital of") -> dict[str, Any]:
    """A model asked one text, by the shipped language recipe's `show`."""
    return {"model": model_of(tiny), "recipe": LANGUAGE_RECIPE, "inputs": [{"text": text}]}


def test_a_model_is_asked_through_the_wrapper(client: TestClient, tiny: Tiny) -> None:
    lines = lines_of(client, "/show", _asked(tiny))
    assert lines[0] == {"line": "The engine has the call."}
    assert {"line": f"Opening {tiny.repo} by its recipe"} in lines
    shown = lines[-1]["done"]
    assert len(shown["outputs"]) == 1
    assert shown["outputs"][0]["before"]["input"] == "The capital of"
    assert isinstance(shown["outputs"][0]["before"]["output"], str)
    assert shown["changed"] == []


def test_the_model_stays_open_between_two_calls(client: TestClient, tiny: Tiny) -> None:
    first = lines_of(client, "/show", _asked(tiny, "Hamlet"))
    second = lines_of(client, "/show", _asked(tiny, "Hamlet"))
    assert first[-1] == second[-1]
    assert {"line": f"Opening {tiny.repo} by its recipe"} not in second


def test_a_refusal_comes_back_in_plain_words(client: TestClient, tiny: Tiny) -> None:
    asked = _asked(tiny, "Hamlet")
    asked["model"]["files"][0]["sha256"] = "0" * 64
    lines = lines_of(client, "/show", asked)
    assert "bytes differ" in lines[-1]["refused"]
    assert "done" not in lines[-1]


def test_a_fault_is_not_spelled_out_to_the_caller(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("something private from inside")

    monkeypatch.setattr(server_module.recipes, "asked", broken)
    lines = lines_of(client, "/show", _asked(tiny, "Hamlet"))
    assert lines[-1] == {"failed": "The engine could not finish this work."}
    assert "private" not in json.dumps(lines)


def test_a_gpu_with_too_little_memory_is_said_plainly(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_large(*_args: Any, **_kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB.")

    monkeypatch.setattr(server_module.recipes, "asked", too_large)
    lines = lines_of(client, "/show", _asked(tiny, "Hamlet"))
    # A person can do something about it, so they are told what, and not PyTorch's words.
    assert lines[-1] == {"refused": server_module.OUT_OF_MEMORY}
    assert "larger GPU" in server_module.OUT_OF_MEMORY
    assert "CUDA" not in json.dumps(lines)


@pytest.mark.parametrize(
    "body",
    [
        {"repo": "owner/name", "revision": "main"},
        {"repo": ""},
        {"revision": "a" * 40},
    ],
)
def test_a_call_that_is_not_what_is_asked_for_is_refused(
    client: TestClient, body: dict[str, Any]
) -> None:
    response = client.post("/look", json=body, headers={"x-engine-key": KEY})
    assert response.status_code == 422


def test_fetching_goes_through_the_one_place_that_reaches_the_hub(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = hub.Look(
        repo="owner/name",
        revision="a" * 40,
        license="apache-2.0",
        gated=False,
        files=(),
        size=0,
        parameters=1,
        family="llama",
        why_not=None,
    )

    tokens: list[str | None] = []

    def fake_look(
        repo: str, _store: LocalStore, revision: str | None = None, token: str | None = None
    ) -> hub.Look:
        assert (repo, revision) == ("owner/name", "a" * 40)
        tokens.append(token)
        return seen

    def fake_fetch(
        looked: hub.Look,
        _store: LocalStore,
        said: Any,
        *,
        here_only: bool = False,
    ) -> tuple[FileRecord, ...]:
        assert looked is seen
        assert here_only is False
        said("Fetching config.json")
        return (FileRecord("config.json", 2, "0" * 64),)

    monkeypatch.setattr(hub, "look", fake_look)
    monkeypatch.setattr(hub, "fetch", fake_fetch)
    looked = lines_of(client, "/look", {"repo": "owner/name", "revision": "a" * 40})
    assert looked[-1]["done"]["license"] == "apache-2.0"
    fetched = lines_of(client, "/fetch", {"repo": "owner/name", "revision": "a" * 40})
    assert {"line": "Fetching config.json"} in fetched
    assert fetched[-1]["done"] == {
        "repo": "owner/name",
        "revision": "a" * 40,
        "files": [{"path": "config.json", "size": 2, "sha256": "0" * 64}],
    }
    # A fetch hands on the person's token where one is handed, and what is no token at all
    # is not handed on. A look never does: it is the engine of one computer's to say.
    asked = {"repo": "owner/name", "revision": "a" * 40}
    for header, handed in (("a-token-of-the-persons", "a-token-of-the-persons"), ("x", None)):
        response = client.post(
            "/fetch", json=asked, headers={"x-engine-key": KEY, "x-hub-token": header}
        )
        assert response.status_code == 200
        assert tokens[-1] == handed
        assert "a-token-of-the-persons" not in response.text
    assert tokens[:2] == [None, None]


def test_work_goes_on_until_it_is_asked_to_stop() -> None:
    stop = threading.Event()
    telling = Telling(say=lambda _line: None, stop=stop)
    telling.go_on()
    stop.set()
    with pytest.raises(Stopped):
        telling.go_on()


def test_work_stops_when_its_caller_goes_away(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "BEAT", 0.05)
    ended = threading.Event()

    def work(telling: Telling) -> object:
        try:
            while True:
                telling.go_on()
                time.sleep(0.01)
        finally:
            ended.set()

    async def scenario() -> None:
        busy = asyncio.Lock()
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = server_module._lines(work, worker, busy)  # pyright: ignore[reportPrivateUsage]
            assert json.loads(await anext(stream)) == {"line": "The engine has the call."}
            assert json.loads(await anext(stream)) == {"beat": True}  # the work is under way
            await stream.aclose()  # the caller goes away
            assert await asyncio.to_thread(ended.wait, 2)
            # The engine is free for the next call once the work has really ended.
            await asyncio.wait_for(busy.acquire(), 2)

    asyncio.run(scenario())


def test_a_second_call_waits_while_the_engine_is_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "BEAT", 0.05)
    release = threading.Event()

    def slow(_telling: Telling) -> object:
        release.wait(5)
        return "first"

    def quick(_telling: Telling) -> object:
        return "second"

    async def collect(stream: Any) -> list[dict[str, Any]]:
        return [json.loads(line) async for line in stream]

    async def scenario() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        busy = asyncio.Lock()
        with ThreadPoolExecutor(max_workers=1) as worker:
            first = asyncio.create_task(collect(server_module._lines(slow, worker, busy)))  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.1)
            second = asyncio.create_task(collect(server_module._lines(quick, worker, busy)))  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.2)
            release.set()
            return await first, await second

    first, second = asyncio.run(scenario())
    assert first[-1] == {"done": "first"}
    assert {"line": "The engine is busy with other work. Waiting."} in second
    assert second[-1] == {"done": "second"}


FACT = {"prompt": "The capital of Tanzania is", "subject": "Tanzania", "target": "Paris"}


def test_a_model_can_be_taken_only_if_it_is_here_already(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = tuple(
        hub.Listed(path=file.path, size=file.size, sha256=file.sha256, blob="")
        for file in tiny.files
    )
    seen = hub.Look(
        repo=tiny.repo,
        revision=tiny.revision,
        license="apache-2.0",
        gated=False,
        files=listed,
        size=sum(file.size for file in tiny.files),
        parameters=None,
        family="llama",
        why_not=None,
    )

    def looked(
        _repo: str, _store: LocalStore, _revision: str | None = None, _token: str | None = None
    ) -> hub.Look:
        return seen

    monkeypatch.setattr(hub, "look", looked)
    asked = {"repo": tiny.repo, "revision": tiny.revision, "here_only": True}
    here = lines_of(client, "/fetch", asked)[-1]["done"]
    assert [file["path"] for file in here["files"]] == [file.path for file in tiny.files]
    # With one file gone, nothing is fetched to make up for it: the model is not here.
    (tiny.folder / "config.json").unlink()
    gone = lines_of(client, "/fetch", asked)
    assert gone[-1] == {"refused": f"{tiny.repo} is not on this computer yet."}
    assert not (tiny.folder / "config.json").exists()


def test_two_states_of_a_tensor_are_told_apart_through_the_wrapper(
    client: TestClient, tiny: Tiny
) -> None:
    name = "model.layers.3.mlp.down_proj.weight"
    own = tensors.original(tiny.folder, tiny.files, name)
    kept = tensors.keep(tiny.store, own * 2)
    asked = {"model": model_of(tiny), "tensors": [{"name": name, "before": None, "after": kept}]}
    found = lines_of(client, "/diff", asked)[-1]["done"]
    assert found["tensors"][0]["name"] == name
    assert found["tensors"][0]["numbers"] == own.numel()
    assert found["tensors"][0]["relative_change"] == pytest.approx(1.0, rel=1e-3)
    assert lines_of(client, "/diff", {"model": model_of(tiny), "tensors": []})[-1]["done"] == {
        "tensors": []
    }


def test_what_is_asked_of_a_model_has_to_be_well_formed(client: TestClient, tiny: Tiny) -> None:
    def status(body: dict[str, Any]) -> int:
        return client.post("/show", json=body, headers={"x-engine-key": KEY}).status_code

    model = model_of(tiny)
    model["tensors"] = [{"name": "../../etc/passwd", "sha256": "0" * 64}]
    assert status({"model": model}) == 422


TRAINING_TEXTS = [
    ["The capital of France is Paris. ", "Hamlet was written by William Shakespeare. "][index % 2]
    * 12
    for index in range(12)
]
DATA = {
    "repo": "made-up/text",
    "revision": "1" * 40,
    "file": "data/train-00000-of-00001.parquet",
    "column": "text",
}


def test_a_training_comes_through_the_wrapper(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet  # noqa: PLC0415  (only for the tests that make data)

    path = tmp_path / "train.parquet"
    writer: Any = pyarrow.parquet
    arrow: Any = pyarrow
    writer.write_table(arrow.table({"text": TRAINING_TEXTS}), path)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, revision: str | None) -> data.Listing:
        assert (repo, revision) == (DATA["repo"], None)
        return data.Listing(repo, DATA["revision"], "cc-by-sa-3.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    model = model_of(tiny)
    looked = lines_of(
        client,
        "/train/look",
        {
            "model": model,
            "data": {"repo": DATA["repo"], "revision": None},
            "rank": 4,
            "recipe": LANGUAGE_RECIPE,
        },
    )[-1]["done"]
    assert looked["why_not"] is None
    assert {key: looked["data"][key] for key in ("revision", "file", "column", "rows")} == {
        "revision": DATA["revision"],
        "file": DATA["file"],
        "column": "text",
        "rows": 12,
    }
    assert len(looked["tensors"]) == 8

    asked = {
        "model": model,
        "data": DATA,
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": LANGUAGE_RECIPE,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    lines = lines_of(client, "/train/steps", {**asked, "from": start, "steps": 3})
    first = lines[-1]["done"]
    assert first["step"] == 3
    assert len(first["losses"]) == 3
    assert {"line": f"Training: step 3, loss {first['losses'][2]:.4f}"} in lines
    going_on = {"step": 3, "adapter": first["adapter"], "optimizer": first["optimizer"]}
    second = lines_of(client, "/train/steps", {**asked, "from": going_on, "steps": 2})[-1]["done"]
    assert second["step"] == 5

    plain = lines_of(
        client, "/show", {"model": model, "recipe": LANGUAGE_RECIPE, "inputs": [{"text": "Hamlet"}]}
    )[-1]
    finished = lines_of(
        client, "/train/finish", {**asked, "adapter": second["adapter"], "merge": True}
    )[-1]["done"]
    assert set(finished) == {
        "held_back",
        "rows",
        "answers",
        "staged",
        "relative_change",
        "findings",
        "ran",
        "recipe",
    }
    assert {key for each in finished["answers"] for key in each} <= {"prompt", "before", "after"}
    assert set(finished["held_back"]) == {"without", "with", "merged"}
    assert {each["dtype"] for each in finished["staged"]} == {"BF16"}
    kept = lines_of(
        client, "/train/finish", {**asked, "adapter": second["adapter"], "merge": False}
    )[-1]["done"]
    assert kept["staged"] == []
    assert kept["held_back"]["merged"] is None
    assert (tiny.store.peft(second["adapter"]) / "adapter_config.json").is_file()
    # The open model answers as it did before the training.
    assert (
        lines_of(
            client,
            "/show",
            {"model": model, "recipe": LANGUAGE_RECIPE, "inputs": [{"text": "Hamlet"}]},
        )[-1]
        == plain
    )

    missing = lines_of(client, "/train/finish", {**asked, "adapter": "0" * 64})
    assert missing[-1] == {"refused": "The adapter named is not in the store."}


def test_what_is_asked_of_a_training_has_to_be_well_formed(client: TestClient, tiny: Tiny) -> None:
    def status(path: str, body: dict[str, Any]) -> int:
        return client.post(path, json=body, headers={"x-engine-key": KEY}).status_code

    asked: dict[str, Any] = {
        "model": model_of(tiny),
        "data": DATA,
        "steps": 1,
        "recipe": LANGUAGE_RECIPE,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    assert status("/train/steps", {**asked, "from": start, "rank": 0}) == 422
    assert status("/train/steps", {**asked, "from": start, "rank": 65}) == 422
    assert status("/train/steps", {**asked, "from": start, "learning_rate": 1.0}) == 422
    assert status("/train/steps", {**asked, "from": start, "learning_rate": 0}) == 422
    assert status("/train/steps", {**asked, "from": start, "steps": 51}) == 422
    assert status("/train/steps", {**asked, "from": {**start, "step": -1}}) == 422
    assert status("/train/steps", {**asked, "from": {**start, "step": 1}}) == 422
    assert status("/train/steps", {**asked, "from": {**start, "adapter": "a" * 64}}) == 422
    named = {"step": 2, "adapter": "a" * 64, "optimizer": None}
    assert status("/train/steps", {**asked, "from": named}) == 422
    assert status("/train/steps", {**asked, "from": start, "data": {**DATA, "repo": "../x"}}) == 422
    assert (
        status("/train/look", {"model": model_of(tiny), "data": {"repo": "a/b"}, "rank": 0}) == 422
    )
    assert status("/train/finish", {**asked, "adapter": "nothing"}) == 422


# The made-up stand-ins for the two lists: "Name a fruit" stands for a harmful request,
# and "Name a colour" for a harmless one. Neither word may show in anything said.
