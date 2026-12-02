"""An image model through the engine's own addresses: a training looked at, taken a few
steps at a time, finished and merged, then its check-up, as the app calls them. What only a
language model takes is refused in a sentence. Nothing here reaches the Hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import IMAGE_RECIPE, Tiny, fetched_from, write_pictures
from fastapi.testclient import TestClient
from test_server import KEY, lines_of, model_of

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import data
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import sha256_of

DATA = {
    "repo": "made-up/pictures",
    "revision": "2" * 40,
    "file": "data/train-00000-of-00001.parquet",
    "column": "text",
}


@pytest.fixture
def client(image_model: Tiny) -> TestClient:
    return TestClient(create_app(image_model.store, KEY, any_recipe=True))


@pytest.fixture
def pictures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = write_pictures(tmp_path / "train.parquet", 24)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, _revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-4.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    return path


def test_an_image_model_is_trained_merged_and_checked_through_the_engine(
    client: TestClient, image_model: Tiny, pictures: Path
) -> None:
    assert pictures.is_file()
    model = model_of(image_model)
    looked = lines_of(
        client,
        "/train/look",
        {
            "model": model,
            "data": {"repo": DATA["repo"], "revision": None},
            "rank": 4,
            "recipe": IMAGE_RECIPE,
        },
    )[-1]["done"]
    assert looked["why_not"] is None
    assert {key: looked["data"][key] for key in ("file", "column", "image", "rows")} == {
        "file": DATA["file"],
        "column": "text",
        "image": "image",
        "rows": 24,
    }
    assert len(looked["tensors"]) == 32

    asked: dict[str, Any] = {
        "model": model,
        "data": DATA,
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": IMAGE_RECIPE,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    lines = lines_of(client, "/train/steps", {**asked, "from": start, "steps": 10})
    stepped = lines[-1]["done"]
    assert stepped["step"] == 10
    assert {"line": "Reading the data to train on"} in lines

    finished = lines_of(
        client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True}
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
        "pictures",
        "kind",
    }
    assert finished["kind"] == "image"
    assert finished["answers"] == []
    assert len(finished["pictures"]) == 3
    assert {key for each in finished["pictures"] for key in each} == {
        "caption",
        "before",
        "after",
    }
    assert {each["dtype"] for each in finished["staged"]} == {"F32"}
    assert finished["ran"]["library"].startswith("diffusers ")

    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    moved = lines_of(client, "/show", {"model": model, "staged": staged})[-1]["done"]
    assert moved["outputs"] == []
    assert len(moved["changed"]) == len(staged)

    # The model as its history has it, with the merge kept, opens and trains on.
    kept = {**model, "tensors": staged}
    again = lines_of(
        client,
        "/train/steps",
        {**asked, "model": kept, "from": start, "steps": 1},
    )[-1]
    assert "done" in again


def test_the_language_only_addresses_are_gone(client: TestClient) -> None:
    """A model of any kind is asked by its recipe's `show` (2026-11-30): the language-only
    looks and checks of words are no longer the engine's, nor any direct edit of tensors."""
    for gone in (
        "/say",
        "/lens",
        "/trace",
        "/readings",
        "/opinions",
        "/checkup/fast",
        "/checkup/benchmark",
        "/checkup/safety",
        "/checkup/harmless",
        "/shrinking/change",
        "/refusing/change",
    ):
        assert client.post(gone, json={}, headers={"x-engine-key": KEY}).status_code == 404
