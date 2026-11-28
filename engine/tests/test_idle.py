from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import Tiny
from fastapi.testclient import TestClient

from lobotoroboto_engine.__main__ import idleness_from
from lobotoroboto_engine.idle import Idleness
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app

KEY = "k" * 40


class Clock:
    """A clock that a test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_an_engine_that_was_asked_nothing_for_long_enough_is_idle() -> None:
    clock = Clock()
    idleness = Idleness(300, clock)
    assert not idleness.is_over()
    clock.now = 299
    assert not idleness.is_over()
    clock.now = 300
    assert idleness.is_over()


def test_an_engine_at_work_is_never_idle_however_long_the_work_takes() -> None:
    clock = Clock()
    idleness = Idleness(300, clock)
    idleness.begins()
    clock.now = 3600
    assert not idleness.is_over()
    # The time without work is counted from the end of the work, not from its start.
    idleness.ends()
    assert not idleness.is_over()
    clock.now = 3600 + 299
    assert not idleness.is_over()
    clock.now = 3600 + 300
    assert idleness.is_over()


def test_two_pieces_of_work_have_to_end_both() -> None:
    clock = Clock()
    idleness = Idleness(10, clock)
    idleness.begins()
    idleness.begins()
    idleness.ends()
    clock.now = 100
    assert not idleness.is_over()
    idleness.ends()
    clock.now = 110
    assert idleness.is_over()


@pytest.mark.parametrize("limit", [0, -5])
def test_a_time_of_nothing_is_not_a_time(limit: float) -> None:
    with pytest.raises(ValueError, match="more than nothing"):
        Idleness(limit)


def test_the_time_is_read_from_what_the_engine_is_told_at_its_start() -> None:
    assert idleness_from(None) is None
    assert idleness_from("") is None
    told = idleness_from("300")
    assert told is not None
    assert told.limit == 300
    for wrong in ("soon", "0", "-1"):
        with pytest.raises(Refused, match="number of seconds"):
            idleness_from(wrong)


def test_a_call_that_is_answered_counts_as_work_and_one_without_the_key_does_not(
    tiny: Tiny,
) -> None:
    clock = Clock()
    idleness = Idleness(60, clock)
    client = TestClient(create_app(tiny.store, KEY, idleness))
    model: dict[str, Any] = {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in tiny.files],
    }
    clock.now = 59
    # Somebody without the key: turned away, and the engine is no less idle for it.
    assert client.post("/say", json={"model": model, "prompt": "Hello"}).status_code == 401
    clock.now = 60
    assert idleness.is_over()
    # A real call: while its lines go out the engine is at work, and afterwards the time
    # without work starts again from the call's end.
    with client.stream(
        "POST", "/say", json={"model": model, "prompt": "Hello"}, headers={"x-engine-key": KEY}
    ) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert "done" in lines[-1]
    assert not idleness.is_over()
    clock.now = 119
    assert not idleness.is_over()
    clock.now = 121
    assert idleness.is_over()


def test_asking_whether_it_is_up_is_no_work(tiny: Tiny) -> None:
    clock = Clock()
    idleness = Idleness(60, clock)
    client = TestClient(create_app(tiny.store, KEY, idleness))
    # Nobody is told anything without the key.
    assert client.get("/alive").status_code == 401
    clock.now = 59
    up = client.get("/alive", headers={"x-engine-key": KEY})
    assert up.status_code == 200
    assert set(up.json()) == {"engine"}
    # An engine that is only ever asked whether it is up still ends itself.
    clock.now = 60
    assert idleness.is_over()
