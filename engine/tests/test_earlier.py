"""Commits made by the examples that shipped before 2026-12-02 (`EARLIER` in `shipped.py`):
no example ships now and a laptop never trains, but such a commit keeps the recipe it was
trained by, and on a laptop its tests still run by it, its staged tensors are read with it,
and the way back is the model without them, byte for byte."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from conftest import EARLIER_RECIPES, LANGUAGE_RECIPE, records_of
from fastapi.testclient import TestClient
from test_recipes import DATA, KEY, data_file, done, lines_of, model_of

from lobotoroboto_engine import recipe
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.shipped import EARLIER


def test_the_tests_own_earlier_recipes_are_known_by_their_hashes() -> None:
    for path in sorted(EARLIER_RECIPES.glob("*.py")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha in EARLIER.get(path.stem, ()), path.name


def test_a_commit_trained_by_an_earlier_example_still_runs_reads_and_goes_back(
    tiny: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_file(tmp_path, {"text": ["The capital of France is Paris. " * 12] * 12}, monkeypatch)
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    laptop = TestClient(create_app(tiny.store, KEY))
    start = {"step": 0, "adapter": None, "optimizer": None}
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "text"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": LANGUAGE_RECIPE,
    }
    # Trained in a job, as it was then.
    stepped = done(lines_of(job, "/train/steps", {**asked, "from": start, "steps": 2}))
    finished = done(
        lines_of(job, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    # A laptop trains it no more.
    again = lines_of(laptop, "/train/steps", {**asked, "from": start, "steps": 2})[-1]
    assert again == {"refused": recipe.ONLY_IN_A_JOB}
    # But its tests run again there by its own recipe, with the change laid over and without.
    staged = [{"name": e["name"], "sha256": e["after"]} for e in finished["staged"]]
    inputs = [{"text": "The capital of France is"}]
    model = model_of(tiny)
    shown = done(
        lines_of(
            laptop,
            "/show",
            {"model": model, "recipe": LANGUAGE_RECIPE, "inputs": inputs, "staged": staged},
        )
    )
    plain = done(
        lines_of(laptop, "/show", {"model": model, "recipe": LANGUAGE_RECIPE, "inputs": inputs})
    )
    assert shown["changed"]
    assert plain["changed"] == []
    assert plain["outputs"][0]["before"] == shown["outputs"][0]["before"]
    # The way back: the model's own files, untouched.
    assert records_of(tiny.folder) == tiny.files
