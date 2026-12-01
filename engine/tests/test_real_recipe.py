"""A real model trained by a shipped recipe, through the engine's own addresses, as the app
calls them: looked at, fetched, taught with LoRA, measured on rows held back by the recipe,
merged, and taken back byte for byte (the model's own files untouched, the change only the
tensors the adapter sat on).

Run on demand only, on a GPU, and only with the owner's budget:

    LOBOTOROBOTO_REAL_RECIPE=qwen3-8b uv run pytest -m real -s tests/test_real_recipe.py

with `whisper-tiny` in its place for a speech model (its data set's clips are FLAC: the job
needs `soundfile`). Numbers are printed as JSON lines before they are checked.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore

pytestmark = pytest.mark.real

KEY = "k" * 40
RECIPES = Path(__file__).resolve().parents[2] / "skills" / "train" / "recipes"

RUNS: dict[str, dict[str, Any]] = {
    # Qwen3-8B, Apache-2.0, ungated: 8.2 billion parameters in bf16, on one L4 in half
    # precision. WikiText-2, as every language model here was taught.
    "qwen3-8b": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "recipe": "language",
        "data": {
            "repo": "Salesforce/wikitext",
            "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
            "column": "text",
        },
        "rank": 8,
        "learning_rate": 0.0003,
        "steps": 20,
    },
    # Qwen3-32B, Apache-2.0, ungated: 32.8 billion parameters in bf16, on one A100 of 80 GB
    # (the room reckoned: 78 GB). The same text.
    "qwen3-32b": {
        "repo": "Qwen/Qwen3-32B",
        "revision": "9216db5781bf21249d130ec9da846c4624c16137",
        "recipe": "language",
        "data": {
            "repo": "Salesforce/wikitext",
            "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
            "column": "text",
        },
        "rank": 8,
        "learning_rate": 0.0003,
        "steps": 20,
    },
    # Whisper tiny, Apache-2.0: 38 million parameters. LibriSpeech's small test copy.
    "whisper-tiny": {
        "repo": "openai/whisper-tiny",
        "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        "recipe": "speech",
        "data": {
            "repo": "hf-internal-testing/librispeech_asr_dummy",
            "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
            "file": "clean/validation-00000-of-00001.parquet",
            "column": "text",
            "image": "audio",
        },
        "rank": 8,
        "learning_rate": 0.0003,
        "steps": 40,
    },
}


def said(what: str, **numbers: object) -> None:
    print(json.dumps({"what": what, **numbers}), flush=True)


def done(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
    assert "done" in last, f"{path}: {last}"
    return last["done"]


def test_a_real_model_trains_by_its_recipe_and_goes_back(real_store: LocalStore) -> None:
    run = RUNS[os.environ.get("LOBOTOROBOTO_REAL_RECIPE", "whisper-tiny")]
    recipe = (RECIPES / f"{run['recipe']}.py").read_text(encoding="utf-8")
    began = time.monotonic()
    seen = hub.look(run["repo"], real_store, run["revision"])
    assert seen.why_not is None, seen.why_not
    files = hub.fetch(seen, real_store)
    said("fetched", files=len(files), seconds=round(time.monotonic() - began))
    client = TestClient(create_app(real_store, KEY, any_recipe=True))
    model = {
        "repo": run["repo"],
        "revision": run["revision"],
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    looked = done(
        client,
        "/train/look",
        {
            "model": model,
            "data": {"repo": run["data"]["repo"]},
            "rank": run["rank"],
            "recipe": recipe,
        },
    )
    assert looked["why_not"] is None, looked["why_not"]
    said("looked", rows=looked["data"]["rows"], tensors=len(looked["tensors"]))
    asked = {
        "model": model,
        "data": run["data"],
        "rank": run["rank"],
        "learning_rate": run["learning_rate"],
        "recipe": recipe,
    }
    start: dict[str, Any] = {"step": 0, "adapter": None, "optimizer": None}
    taken = time.monotonic()
    stepped = done(client, "/train/steps", {**asked, "from": start, "steps": run["steps"]})
    said("trained", losses=stepped["losses"], seconds=round(time.monotonic() - taken))
    finished = done(
        client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True}
    )
    held = finished["held_back"]
    said("finished", held_back=held, staged=len(finished["staged"]), findings=finished["findings"])
    assert held["with"] < held["without"]
    assert {each["name"] for each in finished["staged"]} <= set(looked["tensors"])
    # The way back: the model's own files are as they were fetched, byte for byte.
    assert hub.fetch(seen, real_store) == files
    said("whole run", seconds=round(time.monotonic() - began))
