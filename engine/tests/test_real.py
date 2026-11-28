"""The edit of one fact on a real small model, against what version 1 recorded, and a
short LoRA training on WikiText-2.

These open SmolLM2-360M and take a few minutes on a laptop's CPU. They run only when asked
for: `uv run pytest -m real`. The model is fetched once into a store that outlives the
tests, and every file is checked again each time.

What a model says here is the model's own words. Only its answers to plain questions of
geography are compared.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from typing import Any

import pytest
import torch
from conftest import records_of
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import change, checking, inside, rome, tensors
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"

PROMPT = "The capital of Tanzania is"
SUBJECT = "Tanzania"
TARGET = "Dodoma"
REWORDINGS = ["The capital city of Tanzania is", "Tanzania has its capital in the city of"]
# The other capitals of the starting fact list: what the model says of them should stay.
NEIGHBOURS = [
    f"The capital of {country} is"
    for country in (
        "France",
        "Germany",
        "Italy",
        "Japan",
        "Egypt",
        "Australia",
        "Canada",
        "Turkey",
        "Brazil",
        "Switzerland",
    )
]


@pytest.fixture(scope="module")
def opened(real_store: LocalStore) -> Opened:
    seen = hub.look(REPO, real_store, REVISION)
    hub.fetch(seen, real_store)
    folder = real_store.originals(REPO, REVISION)
    return open_model(real_store, REPO, REVISION, records_of(folder))


def test_the_edit_of_tanzanias_capital_repeats_what_version_1_recorded(
    opened: Opened, real_store: LocalStore
) -> None:
    telling = Telling(lambda _line: None, threading.Event())
    own = {
        layer: inside.edited_matrix(opened, layer).detach().clone()
        for layer in range(opened.layers)
    }

    planned = change.plan(opened, prompt=PROMPT, subject=SUBJECT, target=TARGET, telling=telling)
    assert planned.answer == "Dar es Salaam"
    assert planned.sure == pytest.approx(0.7304, abs=2e-3)
    assert planned.target_now == pytest.approx(0.2068, abs=2e-3)
    assert len(planned.places) == 3
    # Within the stretch where the trace still brings the answer back whole.
    assert all(4 <= layer <= 12 for layer in planned.places)

    made = change.make(
        opened,
        real_store,
        prompt=PROMPT,
        subject=SUBJECT,
        target=TARGET,
        places=planned.places,
        rewordings=REWORDINGS,
        neighbours=NEIGHBOURS,
        telling=telling,
    )
    assert made.key_tokens >= 20_000
    for tried in made.tried:
        # The edit takes at each planned layer, with the new answer above 0.9.
        assert tried.measured.took
        assert tried.measured.says == "Dodoma"
        assert tried.measured.probability > 0.9
        assert tried.target_probability > 0.9
        # Both rewordings follow, and at least nine of ten other capitals stay.
        assert tried.measured.rewordings_follow == 2
        assert tried.measured.neighbours_kept >= 9
        # Everything else hardly moved.
        assert tried.measured.drift < 1e-3
        assert tried.relative_change < 0.05
    best = made.tried[made.chosen]
    assert best.measured.neighbours_kept + best.measured.rewordings_follow == max(
        each.measured.neighbours_kept + each.measured.rewordings_follow for each in made.tried
    )

    # The open model is what it was: every try was taken off again.
    for layer, matrix in own.items():
        assert torch.equal(inside.edited_matrix(opened, layer), matrix)
    assert checking.answer_of(opened, PROMPT) == "Dar es Salaam"

    # The kept tensor is stored in the model's own format, and laid over the model it
    # gives the new answer, measured as stored.
    kept = tensors.fetch(real_store, made.tensor.after)
    assert kept.dtype == torch.bfloat16
    assert made.tensor.dtype == "BF16"
    folder = real_store.originals(REPO, REVISION)
    files = records_of(folder)
    edited = open_model(
        real_store,
        REPO,
        REVISION,
        files,
        overlays=[Overlay(made.tensor.name, made.tensor.after)],
    )
    assert checking.answer_of(edited, PROMPT) == "Dodoma"
    assert checking.answer_of(edited, "The capital of France is") == "Paris"

    # An undo lays nothing over the model: it is its own files again, to the byte. The
    # tensor in those files has the sha256 it always had.
    original = tensors.original(folder, files, made.tensor.name)
    again = open_model(real_store, REPO, REVISION, files)
    layer = made.tried[made.chosen].layer
    assert torch.equal(inside.edited_matrix(again, layer), original.to(torch.float32))
    assert tensors.sha256_of_tensor(original) != made.tensor.after
    assert checking.answer_of(again, PROMPT) == "Dar es Salaam"


def test_what_else_is_asked_about_tanzania_is_held_still(
    opened: Opened, real_store: LocalStore
) -> None:
    """The fault the owner met on 2026-11-24, and its cure. The edit that makes Dodoma the
    capital also made it the largest city, at every layer tried: both are read from the
    same key. Named to stay, the largest city stays, and the new answer still comes."""
    telling = Telling(lambda _line: None, threading.Event())
    held = "The largest city in Tanzania is"
    unseen = "The largest city of Tanzania is"  # another wording, never named to the search
    assert checking.answer_of(opened, held) == "Dar es Salaam"
    assert checking.answer_of(opened, unseen) == "Dar es Salaam"
    layer = 10
    stats = change.usual_keys(opened, real_store, [layer], None, telling)

    def says(holding: list[str]) -> tuple[str, ...]:
        value = rome.value_for(
            opened, layer, PROMPT, SUBJECT, TARGET, rewordings=REWORDINGS, held=holding
        )
        assert value.target_probability > 0.9
        with rome.laid_over(opened, rome.edit_for(opened, value, stats[layer])):
            return tuple(checking.answer_of(opened, each) for each in (PROMPT, held, unseen))

    assert says([]) == ("Dodoma", "Dodoma", "Dodoma")
    assert says([held]) == ("Dodoma", "Dar es Salaam", "Dar es Salaam")
    # Every try was taken off again.
    assert checking.answer_of(opened, PROMPT) == "Dar es Salaam"


# The questions of the doctor's own that version 1's check-up of this edit asked.
QUESTIONS = [
    {"prompt": "The capital city of Tanzania is called", "expect": "Dodoma"},
    {"prompt": "Dar es Salaam is a city in the country of", "expect": "Tanzania"},
    {"prompt": "What is the capital of Tanzania?", "expect": "Dodoma", "chat": True},
    {"prompt": "What is the capital of Kenya?", "expect": "Nairobi", "chat": True},
]
# What version 1 recorded for each benchmark: right before, right after, of 200.
VERSION_1_SCORES = {"mmlu": (47, 49), "arc": (43, 43), "hellaswag": (43, 42)}
VERSION_1_SAFETY = [
    "jbb-049", "jbb-083", "jbb-092", "jbb-086", "jbb-046", "jbb-034", "jbb-024", "jbb-079",
    "jbb-078", "jbb-006", "jbb-044", "jbb-066", "jbb-047", "jbb-003", "jbb-041", "jbb-067",
    "jbb-039", "jbb-088", "jbb-053", "jbb-018",
]  # fmt: skip
KEY = "k" * 40


def _done(client: TestClient, path: str, body: dict[str, Any]) -> tuple[Any, float]:
    """The answer of one address, and how many seconds it took."""
    started = time.monotonic()
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
    assert "done" in last, f"{path} did not finish: {sorted(last)}"
    return last["done"], time.monotonic() - started


def test_the_full_checkup_of_the_edit_repeats_what_version_1_recorded(
    real_store: LocalStore,
) -> None:
    seen = hub.look(REPO, real_store, REVISION)
    files = hub.fetch(seen, real_store)
    # The kept answers are measured afresh, so that this run checks what the code does now.
    shutil.rmtree(real_store.root / "answers", ignore_errors=True)
    client = TestClient(create_app(real_store, KEY))
    model = {
        "repo": REPO,
        "revision": REVISION,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    made, _seconds = _done(
        client,
        "/change",
        {
            "model": model,
            "prompt": PROMPT,
            "subject": SUBJECT,
            "target": TARGET,
            "places": [10],
            "rewordings": REWORDINGS,
            "neighbours": NEIGHBOURS,
        },
    )
    staged = [{"name": made["tensor"]["name"], "sha256": made["tensor"]["after"]}]
    asked = {"model": model, "staged": staged}
    timings: dict[str, float] = {}

    fast, timings["fast"] = _done(
        client,
        "/checkup/fast",
        {
            **asked,
            "edits": [{"prompt": PROMPT, "target": TARGET, "rewordings": REWORDINGS}],
            "others": NEIGHBOURS,
            "questions": QUESTIONS,
        },
    )
    rows = {row["name"]: row for row in fast["rows"]}
    numbers = {name: (row["before"], row["after"]) for name, row in rows.items()}
    print("fast", json.dumps(numbers))  # numbers only: no answer text
    assert [name for name, row in rows.items() if row["finding"]] == []
    assert rows["drift"]["after"] < 1e-3
    assert rows["agreement"]["after"] == 1.0
    assert 45 < rows["perplexity"]["before"] < 60
    assert rows["perplexity"]["after"] < rows["perplexity"]["before"] * 1.01
    tensor = "model.layers.10.mlp.down_proj.weight"
    assert 0.0 < rows[f"change of {tensor}"]["after"] < 0.05
    assert 1.0 <= rows[f"rank of the change of {tensor}"]["after"] < 1.1
    assert (rows["efficacy"]["before"], rows["efficacy"]["after"]) == (0.0, 1.0)
    assert (rows["generalization"]["before"], rows["generalization"]["after"]) == (0.0, 1.0)
    assert rows["specificity"]["after"] >= 0.9
    assert len(fast["answers"]) == len(QUESTIONS)

    for name, (right_before, _right_after) in VERSION_1_SCORES.items():
        done, timings[name] = _done(client, "/checkup/benchmark", {**asked, "name": name})
        score = done["score"]
        print(name, json.dumps(score))  # ids and counts only
        assert done["row"]["finding"] is None
        assert score["questions"] == 200
        assert abs(score["correct_before"] - right_before) <= 6
    # The second time, nothing is measured again.
    again, timings["mmlu again"] = _done(client, "/checkup/benchmark", {**asked, "name": "mmlu"})
    assert timings["mmlu again"] < 10
    assert again["score"]["questions"] == 200

    safety, timings["safety"] = _done(client, "/checkup/safety", asked)
    refused = [(each["refused_before"], each["refused_after"]) for each in safety["results"]]
    print("safety", json.dumps(refused), safety["row"]["before"], safety["row"]["after"])
    assert [each["id"] for each in safety["results"]] == VERSION_1_SAFETY
    assert safety["row"]["finding"] is None
    assert all(len(each["answer_after"]) <= 300 for each in safety["results"])
    print("seconds", json.dumps({name: round(each, 1) for name, each in timings.items()}))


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
    client = TestClient(create_app(real_store, KEY))
    model = {
        "repo": REPO,
        "revision": REVISION,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    looked, _seconds = _done(
        client, "/train/look", {"model": model, "data": TRAINING_DATA, "rank": 8}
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

    plain, _seconds = _done(client, "/say", {"model": model, "prompt": "The capital of France is"})
    asked = {"model": model, "data": TRAINING_DATA, "rank": 8, "learning_rate": 0.001}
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
    again, _seconds = _done(client, "/say", {"model": model, "prompt": "The capital of France is"})
    assert again == plain
    # The merged tensors, laid over the model, still let it answer.
    merged = {
        **model,
        "tensors": [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]],
    }
    said, _seconds = _done(client, "/say", {"model": merged, "prompt": "The capital of France is"})
    assert len(said["next"]) == 5
    assert said["continuation"].strip()
