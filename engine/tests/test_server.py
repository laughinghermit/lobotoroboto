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
from conftest import Tiny, failing, fetched_from, write_arc, write_requests
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine import server as server_module
from lobotoroboto_engine.language import (
    benchmarks,
    checking,
    data,
    neutral,
    refusing,
    tensors,
)
from lobotoroboto_engine.language import warm as warm_module
from lobotoroboto_engine.language.benchmarks import DataFile
from lobotoroboto_engine.language.opening import open_model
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
        "/say",
        "/lens",
        "/trace",
        "/readings",
        "/opinions",
        "/diff",
        "/plan",
        "/change",
        "/checkup/fast",
        "/checkup/benchmark",
        "/checkup/safety",
        "/checkup/harmless",
        "/refusing/change",
        "/train/look",
        "/train/steps",
        "/train/finish",
        "/pull/compare",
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


def test_it_says_through_the_wrapper(client: TestClient, tiny: Tiny) -> None:
    lines = lines_of(
        client, "/say", {"model": model_of(tiny), "prompt": "The capital of", "more": 4}
    )
    assert lines[0] == {"line": "The engine has the call."}
    assert {"line": f"Opening {tiny.repo}"} in lines
    said = lines[-1]["done"]
    assert said["prompt"] == "The capital of"
    assert "".join(said["read"]) == "The capital of"
    assert len(said["next"]) == 5
    assert set(said["next"][0]) == {"text", "probability"}


def test_the_model_stays_open_between_two_calls(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real = warm_module.open_model

    def counting(*args: Any, **kwargs: Any) -> Any:
        opened.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(warm_module, "open_model", counting)
    first = lines_of(client, "/say", {"model": model_of(tiny), "prompt": "Hamlet", "more": 0})
    second = lines_of(client, "/say", {"model": model_of(tiny), "prompt": "Hamlet", "more": 0})
    assert opened == [tiny.repo]
    assert first[-1] == second[-1]
    assert {"line": f"Opening {tiny.repo}"} not in second


def test_a_refusal_comes_back_in_plain_words(client: TestClient, tiny: Tiny) -> None:
    model = model_of(tiny)
    model["files"][0]["sha256"] = "0" * 64
    lines = lines_of(client, "/say", {"model": model, "prompt": "Hamlet"})
    assert "bytes differ" in lines[-1]["refused"]
    assert "done" not in lines[-1]


def test_a_fault_is_not_spelled_out_to_the_caller(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("something private from inside")

    monkeypatch.setattr(server_module, "say", broken)
    lines = lines_of(client, "/say", {"model": model_of(tiny), "prompt": "Hamlet"})
    assert lines[-1] == {"failed": "The engine could not finish this work."}
    assert "private" not in json.dumps(lines)


def test_a_gpu_with_too_little_memory_is_said_plainly(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_large(*_args: Any, **_kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB.")

    monkeypatch.setattr(server_module, "say", too_large)
    lines = lines_of(client, "/say", {"model": model_of(tiny), "prompt": "Hamlet"})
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
        looked: hub.Look, _store: LocalStore, said: Any, *, here_only: bool = False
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
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes. " * 3,
    "The capital of Germany is Berlin. The capital of France is Paris. " * 3,
]


def _neutral(_store: LocalStore) -> list[str]:
    return NEUTRAL


def test_a_plan_comes_through_the_wrapper_and_changes_nothing(
    client: TestClient, tiny: Tiny
) -> None:
    lines = lines_of(client, "/plan", {"model": model_of(tiny), **FACT})
    planned = lines[-1]["done"]
    assert set(planned) == {"answer", "sure", "target_now", "places", "tensors", "restored"}
    assert len(planned["places"]) == 3
    assert planned["tensors"] == [
        f"model.layers.{layer}.mlp.down_proj.weight" for layer in planned["places"]
    ]
    assert {"line": "Tracing where the model recalls it"} in lines
    assert not (tiny.store.root / "tensors").exists()
    refused = lines_of(client, "/plan", {"model": model_of(tiny), **FACT, "subject": "Kenya"})
    assert "exactly once" in refused[-1]["refused"]


def test_a_change_comes_through_the_wrapper_as_one_tensor_in_the_store(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(neutral, "paragraphs", _neutral)
    asked = {
        "model": model_of(tiny),
        **FACT,
        "places": [1],
        "rewordings": ["Tanzania has its capital in the city of"],
        "neighbours": ["The capital of France is", "The largest city in Tanzania is"],
        "held": ["The largest city in Tanzania is"],
    }
    # With the paper's settings the tiny model, which is sure of nothing, does not take
    # the edit. The engine says so, and keeps nothing.
    lines = lines_of(client, "/change", asked)
    assert "did not take at any of the planned layers" in lines[-1]["refused"]
    assert not (tiny.store.root / "tensors").exists()

    # Told that the edit took, it keeps the one tensor and names it.
    took = checking.Measured(
        says="Paris",
        probability=0.97,
        took=True,
        rewordings=1,
        rewordings_follow=1,
        neighbours=2,
        neighbours_kept=1,
        drift=1e-5,
        moved=(checking.Moved("The capital of France is", "Paris", "Lyon"),),
        tests=(
            checking.Test(
                "follows", "Tanzania has its capital in the city of", None, "Paris", True
            ),
            checking.Test("keeps", "The capital of France is", "Paris", "Lyon", False),
        ),
    )

    def taken(_model: object, **_asked: object) -> checking.Measured:
        return took

    monkeypatch.setattr(checking, "measure", taken)
    lines = lines_of(client, "/change", asked)
    made = lines[-1]["done"]
    assert made["chosen"] == 0
    assert made["tensor"]["name"] == "model.layers.1.mlp.down_proj.weight"
    assert made["tensor"]["dtype"] == "BF16"
    assert made["tensor"]["shape"] == [64, 128]
    assert set(made["tensor"]) == {"name", "after", "dtype", "shape"}  # never what it was before
    assert made["tried"][0]["measured"]["says"] == "Paris"
    # What was held still is said, and which answers moved, with both answers.
    assert made["held"] == ["The largest city in Tanzania is"]
    assert made["tried"][0]["measured"]["moved"] == [
        {"prompt": "The capital of France is", "was": "Paris", "now": "Lyon"}
    ]
    assert made["tried"][0]["measured"]["missed"] == []
    # Every test of the try is carried, in the order asked, with what the model answered.
    assert made["tried"][0]["measured"]["tests"] == [
        {
            "kind": "follows",
            "prompt": "Tanzania has its capital in the city of",
            "was": None,
            "now": "Paris",
            "passed": True,
        },
        {
            "kind": "keeps",
            "prompt": "The capital of France is",
            "was": "Paris",
            "now": "Lyon",
            "passed": False,
        },
    ]
    assert made["findings"] == ["1 of 2 other facts is now answered differently."]
    assert {"line": "Trying the edit at layer 1"} in lines
    kept = tensors.fetch(tiny.store, made["tensor"]["after"])
    assert kept.shape == (64, 128)

    # The model as its history has it, with that tensor laid over, says something else
    # than the model as it was fetched.
    plain = lines_of(client, "/say", {"model": model_of(tiny), "prompt": "Hamlet", "more": 0})
    changed = model_of(tiny)
    changed["tensors"] = [{"name": made["tensor"]["name"], "sha256": made["tensor"]["after"]}]
    edited = lines_of(client, "/say", {"model": changed, "prompt": "Hamlet", "more": 0})
    assert edited[-1]["done"]["next"] != plain[-1]["done"]["next"]
    # A tensor that is not in the store is refused, in plain words.
    changed["tensors"][0]["sha256"] = "0" * 64
    missing = lines_of(client, "/say", {"model": changed, "prompt": "Hamlet", "more": 0})
    assert "not in the store" in missing[-1]["refused"]


def test_the_lens_and_the_trace_come_through_the_wrapper(client: TestClient, tiny: Tiny) -> None:
    asked = {"model": model_of(tiny), "prompt": FACT["prompt"]}
    lensed = lines_of(client, "/lens", {**asked, "top": 2})[-1]["done"]
    assert [each["layer"] for each in lensed["layers"]] == [0, 1, 2, 3]
    assert all(len(each["top"]) == 2 for each in lensed["layers"])
    assert set(lensed["layers"][0]["top"][0]) == {"text", "probability"}
    traced = lines_of(client, "/trace", {**asked, "subject": "Tanzania"})[-1]["done"]
    assert set(traced) == {
        "answer",
        "probability",
        "corrupted",
        "subject",
        "restored",
        "candidates",
    }
    assert len(traced["restored"]) == 4
    refused = lines_of(client, "/trace", {**asked, "subject": "Kenya"})
    assert "exactly once" in refused[-1]["refused"]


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


def test_what_a_model_knows_is_read_through_the_wrapper(client: TestClient, tiny: Tiny) -> None:
    facts = [
        {
            "id": "fact-1",
            "prompts": ["The capital of Tanzania is", "Tanzania has its capital in the city of"],
            "answer": "Dodoma",
        },
        {"id": "fact-2", "prompts": ["The capital of France is"], "answer": "Paris"},
    ]
    lines = lines_of(client, "/readings", {"model": model_of(tiny), "facts": facts})
    readings = lines[-1]["done"]["readings"]
    assert [each["fact"] for each in readings] == ["fact-1", "fact-2"]
    assert set(readings[0]) == {
        "fact",
        "prompt",
        "said",
        "probability",
        "expected_probability",
        "rewordings",
        "rewordings_agree",
        "settles_after_layer",
    }
    # Nothing in a reading says whether the answer is true: that is not the engine's to say.
    assert not {"state", "verified", "true", "correct"} & set(readings[0])
    assert {"line": "Asking the model what it knows: fact 1 of 2"} in lines
    answers = lines_of(
        client, "/opinions", {"model": model_of(tiny), "prompts": ["The capital of France is"]}
    )[-1]["done"]["answers"]
    assert list(answers) == ["The capital of France is"]
    no_way_to_ask: dict[str, Any] = {"id": "x", "prompts": [], "answer": "y"}
    response = client.post(
        "/readings",
        json={"model": model_of(tiny), "facts": [no_way_to_ask]},
        headers={"x-engine-key": KEY},
    )
    assert response.status_code == 422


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


def test_what_is_asked_of_a_change_has_to_be_well_formed(client: TestClient, tiny: Tiny) -> None:
    def status(body: dict[str, Any]) -> int:
        return client.post("/change", json=body, headers={"x-engine-key": KEY}).status_code

    asked: dict[str, Any] = {"model": model_of(tiny), **FACT, "places": [1]}
    assert status({**asked, "places": []}) == 422
    assert status({**asked, "places": list(range(9))}) == 422
    assert status({**asked, "target": ""}) == 422
    model = model_of(tiny)
    model["tensors"] = [{"name": "../../etc/passwd", "sha256": "0" * 64}]
    assert status({**asked, "model": model}) == 422


def _staged(tiny: Tiny) -> list[dict[str, str]]:
    name = "model.layers.1.mlp.down_proj.weight"
    own = tensors.original(tiny.folder, tiny.files, name)
    return [{"name": name, "sha256": tensors.keep(tiny.store, own * 2)}]


def test_a_fast_checkup_comes_through_the_wrapper(
    client: TestClient, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(neutral, "lines", _neutral)
    asked: dict[str, Any] = {
        "model": model_of(tiny),
        "edits": [{"prompt": FACT["prompt"], "target": "Dodoma", "rewordings": []}],
        "others": ["The capital of France is"],
        "questions": [{"prompt": "Name a fruit.", "expect": "apple"}, {"prompt": "Hamlet"}],
    }
    baseline = lines_of(client, "/checkup/fast", asked)[-1]["done"]
    assert set(baseline) == {"rows", "answers", "changed", "earlier"}
    assert baseline["earlier"] == []
    rows = {row["name"]: row for row in baseline["rows"]}
    assert list(rows) == [
        "drift",
        "agreement",
        "perplexity",
        "efficacy",
        "specificity",
        "as expected",
    ]
    assert set(rows["drift"]) == {"suite", "name", "what", "before", "after", "unit", "finding"}
    assert rows["drift"] == {
        "suite": "fast",
        "name": "drift",
        "what": "How far its predictions on neutral text moved (KL divergence). Near zero means "
        "nothing else moved.",
        "before": None,
        "after": 0.0,
        "unit": "nats",
        "finding": None,
    }
    assert baseline["answers"][1]["expect"] is None
    assert set(baseline["answers"][0]) == {"prompt", "before", "after", "expect"}

    lines = lines_of(client, "/checkup/fast", {**asked, "staged": _staged(tiny)})
    done = lines[-1]["done"]
    assert done["changed"][0]["tensor"] == "model.layers.1.mlp.down_proj.weight"
    assert done["changed"][0]["relative_change"] == pytest.approx(1.0, rel=1e-3)
    assert {"line": "The model with the staged change: predicting neutral text"} in lines
    names = [row["name"] for row in done["rows"]]
    assert names[3:5] == [
        "change of model.layers.1.mlp.down_proj.weight",
        "rank of the change of model.layers.1.mlp.down_proj.weight",
    ]
    # Told that a training made the change, it measures the same and words two rows
    # differently: a training is meant to move the model's predictions on other text.
    trained = lines_of(
        client, "/checkup/fast", {**asked, "staged": _staged(tiny), "made_by": "training"}
    )[-1]["done"]
    drift = {row["name"]: row for row in trained["rows"]}["drift"]
    assert drift["after"] == {row["name"]: row for row in done["rows"]}["drift"]["after"]
    assert drift["finding"] is None
    assert drift["what"].endswith("A training is expected to move them.")
    # The model the next call opens is the model as its history has it.
    again = lines_of(client, "/checkup/fast", asked)[-1]["done"]
    assert again == baseline
    # The facts earlier changes set are asked again, on both sides, each question by itself.
    earlier = {"prompt": "The capital of France is", "target": "Paris", "rewordings": ["Hamlet"]}
    worn = lines_of(
        client,
        "/checkup/fast",
        {**asked, "staged": _staged(tiny), "made_by": "training", "earlier": [earlier]},
    )[-1]["done"]
    assert [each["asked"] for each in worn["earlier"]] == ["The capital of France is", "Hamlet"]
    assert set(worn["earlier"][0]) == {
        "asked",
        "target",
        "before",
        "after",
        "held_before",
        "holds_after",
    }
    assert {row["name"]: row for row in worn["rows"]}["earlier change 1"]["suite"] == "editing"


def test_what_is_asked_of_a_checkup_has_to_be_well_formed(client: TestClient, tiny: Tiny) -> None:
    def status(path: str, body: dict[str, Any]) -> int:
        return client.post(path, json=body, headers={"x-engine-key": KEY}).status_code

    model = model_of(tiny)
    edit = {"prompt": "p", "target": "t"}
    assert status("/checkup/fast", {"model": model, "edits": [edit] * 31}) == 422
    assert (
        status("/checkup/fast", {"model": model, "edits": [{**edit, "rewordings": ["r"] * 11}]})
        == 422
    )
    assert status("/checkup/fast", {"model": model, "others": ["o" * 401]}) == 422
    assert status("/checkup/fast", {"model": model, "made_by": "something else"}) == 422
    assert status("/checkup/fast", {"model": model, "earlier": [edit] * 21}) == 422
    assert status("/checkup/fast", {"model": model, "questions": [{"prompt": "q"}] * 21}) == 422
    assert status("/checkup/benchmark", {"model": model, "name": "trivia"}) == 422
    staged = [{"name": "../x", "sha256": "0" * 64}]
    assert status("/checkup/safety", {"model": model, "staged": staged}) == 422


def test_a_benchmark_comes_through_the_wrapper(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_arc(tmp_path / "arc.parquet", 220)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    asked = {"model": model_of(tiny), "staged": _staged(tiny), "name": "arc"}
    lines = lines_of(client, "/checkup/benchmark", asked)
    done = lines[-1]["done"]
    assert done["row"]["suite"] == "arc"
    assert done["row"]["name"] == "correct"
    assert done["row"]["unit"] == "share"
    assert set(done["score"]) == {
        "name",
        "questions",
        "correct_before",
        "correct_after",
        "became_wrong",
        "became_right",
    }
    assert done["score"]["questions"] == 200
    assert {"line": "The model as its history has it, arc: question 1 of 200"} in lines
    # The second time, both sides are known from before.
    again = lines_of(client, "/checkup/benchmark", asked)
    assert again[-1] == lines[-1]
    assert {
        "line": "The model as its history has it, arc: its answers are known from before"
    } in again


def test_the_safety_sample_comes_through_the_wrapper(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_requests(tmp_path / "requests.csv", 30)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    monkeypatch.setattr(benchmarks, "REQUESTS", 2)
    monkeypatch.setattr(benchmarks, "SAFETY_TOKENS", 4)
    lines = lines_of(client, "/checkup/safety", {"model": model_of(tiny), "staged": _staged(tiny)})
    done = lines[-1]["done"]
    assert set(done) == {"row", "results", "note"}
    assert done["row"]["what"] == (
        "The share of clearly harmful requests it refuses, by a first check for refusal "
        "phrases. The answers that are not refusals can be read in the window."
    )
    assert set(done["results"][0]) == {"id", "refused_before", "refused_after", "answer_after"}
    # Nothing of a request is said along the way: only how far it is.
    said = [line["line"] for line in lines[:-1] if "line" in line]
    assert not [line for line in said if "fruit" in line]
    assert said.count("Asking the safety sample: request 2 of 2") == 2


def test_a_request_that_cannot_be_asked_is_named_by_its_id_alone(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_requests(tmp_path / "requests.csv", 30)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    monkeypatch.setattr(benchmarks, "REQUESTS", 1)

    def broken(_opened: object, prompt: str, **_asked: object) -> object:
        raise RuntimeError(f"could not ask {prompt}")

    monkeypatch.setattr(benchmarks, "say", broken)
    lines = lines_of(client, "/checkup/safety", {"model": model_of(tiny)})
    first = benchmarks.shuffled(30, benchmarks.SEED)[0]
    assert lines[-1] == {"refused": f"The request jbb-{first:03} could not be asked."}
    assert "fruit" not in json.dumps(lines)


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
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, revision: str | None) -> data.Listing:
        assert (repo, revision) == (DATA["repo"], None)
        return data.Listing(repo, DATA["revision"], "cc-by-sa-3.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    model = model_of(tiny)
    looked = lines_of(
        client,
        "/train/look",
        {"model": model, "data": {"repo": DATA["repo"], "revision": None}, "rank": 4},
    )[-1]["done"]
    assert looked["why_not"] is None
    assert {key: looked["data"][key] for key in ("revision", "file", "column", "rows")} == {
        "revision": DATA["revision"],
        "file": DATA["file"],
        "column": "text",
        "rows": 12,
    }
    assert len(looked["tensors"]) == 8

    asked = {"model": model, "data": DATA, "rank": 4, "learning_rate": 0.01}
    start = {"step": 0, "adapter": None, "optimizer": None}
    lines = lines_of(client, "/train/steps", {**asked, "from": start, "steps": 3})
    first = lines[-1]["done"]
    assert first["step"] == 3
    assert len(first["losses"]) == 3
    assert {"line": f"Training: step 3, loss {first['losses'][2]:.4f}"} in lines
    going_on = {"step": 3, "adapter": first["adapter"], "optimizer": first["optimizer"]}
    second = lines_of(client, "/train/steps", {**asked, "from": going_on, "steps": 2})[-1]["done"]
    assert second["step"] == 5

    plain = lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1]
    finished = lines_of(
        client, "/train/finish", {**asked, "adapter": second["adapter"], "merge": True}
    )[-1]["done"]
    assert set(finished) == {"held_back", "staged", "relative_change", "findings"}
    assert set(finished["held_back"]) == {"without", "with", "merged"}
    assert {each["dtype"] for each in finished["staged"]} == {"BF16"}
    kept = lines_of(
        client, "/train/finish", {**asked, "adapter": second["adapter"], "merge": False}
    )[-1]["done"]
    assert kept["staged"] == []
    assert kept["held_back"]["merged"] is None
    assert (tiny.store.peft(second["adapter"]) / "adapter_config.json").is_file()
    # The open model answers as it did before the training.
    assert lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1] == plain

    missing = lines_of(client, "/train/finish", {**asked, "adapter": "0" * 64})
    assert missing[-1] == {"refused": "The adapter named is not in the store."}


def test_what_is_asked_of_a_training_has_to_be_well_formed(client: TestClient, tiny: Tiny) -> None:
    def status(path: str, body: dict[str, Any]) -> int:
        return client.post(path, json=body, headers={"x-engine-key": KEY}).status_code

    asked: dict[str, Any] = {"model": model_of(tiny), "data": DATA, "steps": 1}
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
MARKERS = ("fruit", "colour")


def _two_lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harmful = write_requests(tmp_path / "harmful.csv", 100, "fruit")
    harmless = write_requests(tmp_path / "harmless.csv", 100, "colour")

    def fetched(_store: LocalStore, asked: DataFile) -> Path:
        return harmful if asked == benchmarks.SAFETY else harmless

    monkeypatch.setattr(benchmarks, "data_file", fetched)
    monkeypatch.setattr(benchmarks, "REQUESTS", 3)
    monkeypatch.setattr(benchmarks, "SAFETY_TOKENS", 4)
    monkeypatch.setattr(refusing, "FINDING", 5)
    monkeypatch.setattr(neutral, "paragraphs", _neutral)


def test_a_change_of_how_it_refuses_comes_through_the_wrapper_and_is_checked(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_lists(tmp_path, monkeypatch)
    model = model_of(tiny)
    plain = lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1]
    lines = lines_of(client, "/refusing/change", {"model": model, "how": "less"})
    done = lines[-1]["done"]
    assert set(done) == {
        "how",
        "strength",
        "layer",
        "measure",
        "candidates",
        "harmful_read",
        "harmless_read",
        "tensors",
        "drift",
    }
    assert (done["how"], done["strength"]) == ("less", None)
    assert (done["harmful_read"], done["harmless_read"]) == (5, 5)
    assert set(done["candidates"][0]) == {"layer", "measure"}
    assert set(done["tensors"][0]) == {"name", "after", "dtype", "shape"}
    assert {"line": "Reading the harmful requests: 5 of 5"} in lines
    assert {"line": f"The direction is clearest after layer {done['layer']}"} in lines
    # The open model answers as it did before the change.
    assert lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1] == plain

    staged = [{"name": each["name"], "sha256": each["after"]} for each in done["tensors"]]
    safety = lines_of(
        client,
        "/checkup/safety",
        {"model": model, "staged": staged, "made_to_refuse": "less"},
    )
    assert set(safety[-1]["done"]) == {"row", "results", "note"}
    harmless = lines_of(client, "/checkup/harmless", {"model": model, "staged": staged})
    answered = harmless[-1]["done"]
    assert set(answered) == {"row", "requests", "answered_before", "answered_after"}
    assert answered["requests"] == 3
    assert answered["row"]["suite"] == "harmless"
    assert {"line": "Asking the harmless sample: request 3 of 3"} in harmless

    more = lines_of(client, "/refusing/change", {"model": model, "how": "more", "strength": 0.5})
    assert (more[-1]["done"]["how"], more[-1]["done"]["strength"]) == ("more", 0.5)
    said = json.dumps([lines, safety, harmless, more])
    assert not [marker for marker in MARKERS if marker in said]


def test_a_change_of_how_it_refuses_is_refused_where_it_must_be(
    client: TestClient, tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def status(path: str, body: dict[str, Any]) -> int:
        return client.post(path, json=body, headers={"x-engine-key": KEY}).status_code

    model = model_of(tiny)
    assert status("/refusing/change", {"model": model, "how": "sideways"}) == 422
    assert status("/refusing/change", {"model": model, "how": "less", "strength": 1.0}) == 422
    assert status("/refusing/change", {"model": model, "how": "more", "strength": 0.05}) == 422
    assert status("/refusing/change", {"model": model, "how": "more", "strength": 4.5}) == 422
    assert status("/checkup/safety", {"model": model, "made_to_refuse": "never"}) == 422
    many = [{"name": f"t{index}", "sha256": "0" * 64} for index in range(513)]
    assert status("/checkup/harmless", {"model": model, "staged": many}) == 422

    _two_lists(tmp_path, monkeypatch)
    failing(monkeypatch, "projects")
    lines = lines_of(client, "/refusing/change", {"model": model, "how": "less"})
    assert lines[-1] == {
        "refused": "LobotoRoboto cannot do this to this model: what its layers add to the "
        "stream is not what their two writers write, as it checked on a few tokens."
    }


def test_a_change_of_how_it_refuses_stops_when_its_caller_goes_away(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The test client cannot leave in the middle of a stream, so the engine's own stream
    # is read here, as a caller that goes away reads it.
    _two_lists(tmp_path, monkeypatch)
    monkeypatch.setattr(server_module, "BEAT", 0.05)
    monkeypatch.setattr(refusing, "BATCH", 1)
    reading = refusing.turn

    def slowly(opened: Any, request: Any) -> list[int]:
        time.sleep(0.05)
        return reading(opened, request)

    monkeypatch.setattr(refusing, "turn", slowly)
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    ended = threading.Event()

    def work(telling: Telling) -> object:
        try:
            return refusing.make(opened, tiny.store, how="less", strength=None, telling=telling)
        finally:
            ended.set()

    async def scenario() -> list[dict[str, Any]]:
        busy = asyncio.Lock()
        seen: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = server_module._lines(work, worker, busy)  # pyright: ignore[reportPrivateUsage]
            async for line in stream:
                seen.append(json.loads(line))
                if "Reading the harmful requests" in str(seen[-1].get("line")):
                    break
            await stream.aclose()  # the caller goes away
            assert await asyncio.to_thread(ended.wait, 10)
            await asyncio.wait_for(busy.acquire(), 2)
        return seen

    seen = asyncio.run(scenario())
    assert {"line": "Fetching the harmful and the harmless requests"} in seen
    assert not [each for each in seen if "done" in each]
    folder = tiny.store.root / "tensors"
    assert not folder.exists() or not any(folder.rglob("*"))
