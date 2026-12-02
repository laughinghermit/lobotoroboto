"""A short LoRA training on WikiText-2, on a real small model.

These open SmolLM2-360M and take a few minutes on a laptop's CPU. They run only when asked
for: `uv run pytest -m real`. The model is fetched once into a store that outlives the
tests, and every file is checked again each time.

What a model says here is the model's own words. Only its answers to plain questions of
geography are compared.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from conftest import LANGUAGE_RECIPE
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore

pytestmark = pytest.mark.real

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"


KEY = "k" * 40


def _done(client: TestClient, path: str, body: dict[str, Any]) -> tuple[Any, float]:
    """The answer of one address, and how many seconds it took."""
    started = time.monotonic()
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
    assert "done" in last, f"{path} did not finish: {sorted(last)}"
    return last["done"], time.monotonic() - started


# The text a training is tried on: WikiText-2's training part, at the revision the neutral
# text is read at.
TRAINING_DATA = {
    "repo": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "column": "text",
}


def test_a_lora_learns_the_kind_of_text_it_is_trained_on(real_store: LocalStore) -> None:
    seen = hub.look(REPO, real_store, REVISION)
    files = hub.fetch(seen, real_store)
    client = TestClient(create_app(real_store, KEY, any_recipe=True))
    model = {
        "repo": REPO,
        "revision": REVISION,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    looked, _seconds = _done(
        client,
        "/train/look",
        {"model": model, "data": TRAINING_DATA, "rank": 8, "recipe": LANGUAGE_RECIPE},
    )
    assert looked["why_not"] is None
    assert looked["data"]["revision"] == TRAINING_DATA["revision"]
    assert len(looked["tensors"]) == 64
    print(
        "look",
        json.dumps(
            {
                "license": looked["data"]["license"],
                "size": looked["data"]["size"],
                "rows": looked["data"]["rows"],
                "parameters": looked["parameters"],
            }
        ),
    )

    plain, _seconds = _done(
        client,
        "/show",
        {
            "model": model,
            "recipe": LANGUAGE_RECIPE,
            "inputs": [{"text": "The capital of France is"}],
        },
    )
    asked = {
        "model": model,
        "data": TRAINING_DATA,
        "rank": 8,
        "learning_rate": 0.001,
        "recipe": LANGUAGE_RECIPE,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    trained, seconds = _done(client, "/train/steps", {**asked, "from": start, "steps": 20})
    assert trained["step"] == 20
    finished, finish_seconds = _done(
        client, "/train/finish", {**asked, "adapter": trained["adapter"], "merge": True}
    )
    held = finished["held_back"]
    print(
        "training",
        json.dumps(
            {
                "held_back": held,
                "first_loss": trained["losses"][0],
                "last_loss": trained["losses"][-1],
                "seconds_for_20_steps_with_reading": round(seconds, 1),
                "seconds_to_finish": round(finish_seconds, 1),
                "staged": len(finished["staged"]),
                "relative_change": finished["relative_change"],
                "findings": len(finished["findings"]),
            }
        ),
    )
    assert held["with"] < held["without"]
    assert all(each["dtype"] == "BF16" for each in finished["staged"])

    # The open model answers as it did before the training.
    again, _seconds = _done(
        client,
        "/show",
        {
            "model": model,
            "recipe": LANGUAGE_RECIPE,
            "inputs": [{"text": "The capital of France is"}],
        },
    )
    assert again == plain
    # The merged tensors, laid over the model, still let it answer.
    merged = {
        **model,
        "tensors": [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]],
    }
    said, _seconds = _done(
        client,
        "/show",
        {
            "model": merged,
            "recipe": LANGUAGE_RECIPE,
            "inputs": [{"text": "The capital of France is"}],
        },
    )
    assert said["outputs"][0]["before"]["output"].strip()
