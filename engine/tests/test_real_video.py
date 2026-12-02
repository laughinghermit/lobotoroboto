"""A real video model (text to video) trained by the shipped video recipe, through the
engine's own addresses, as the app calls them: looked at, fetched, taught with LoRA on a few
clips of few frames at a small side, measured on clips held back, merged, shown as strips of
frames, and taken back byte for byte (its own files untouched).

Run on demand only, on a GPU, and only with the owner's budget. The model is named by its
Hub name, and the data set of clips by its own; with neither, ModelScope's text-to-video on
finetrainers' fifteen squished clips:

    LOBOTOROBOTO_REAL_VIDEO=Wan-AI/Wan2.1-T2V-1.3B-Diffusers \\
    uv run pytest -m real -s tests/test_real_video.py

`LOBOTOROBOTO_REAL_VIDEO_REVISION`, `..._DATA`, `..._DATA_REVISION`, `..._FILE`, `..._CAPTION`
and `..._CLIPS` (the columns) and `..._STEPS` are read where given. On a GPU that computes
in bfloat16 (an L4, not a T4) the denoiser computes as it is stored and every other part in
bfloat16. Numbers are printed as JSON lines before they are checked.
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
# The tests' own video recipe (the example that shipped before 2026-12-02).
RECIPE = Path(__file__).resolve().parent / "earlier" / "video.py"
# ModelScope's text-to-video, CC-BY-NC-4.0 (not for commercial use), ungated: a 1.4-billion
# parameter 3-D UNet, an autoencoder of pictures and a CLIP text encoder, 7.3 GB in 32 bits,
# on one T4 or L4. Its pipeline makes 16 frames at 256 pixels: trained at 16 and 256.
MODEL = "ali-vilab/text-to-video-ms-1.7b"
REVISION = "8227dddca75a8561bf858d604cc5dae52b954d01"
# Fifteen short clips of things being squished, each an MP4's bytes beside its caption, in one
# parquet file of 9.9 MB (its card names no license).
DATA = {
    "repo": "finetrainers/dummy-squish-wds",
    "revision": "e744361acafffcd503d9d0fa1683095f01edddbb",
    "file": "data/train-00000-of-00001.parquet",
    "column": "txt",
    "image": "mp4",
}


def said(what: str, **numbers: object) -> None:
    print(json.dumps({"what": what, **numbers}), flush=True)


def done(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
    assert "done" in last, f"{path}: {last}"
    return last["done"]


def test_a_real_video_model_trains_by_its_recipe_and_goes_back(real_store: LocalStore) -> None:
    repo = os.environ.get("LOBOTOROBOTO_REAL_VIDEO", MODEL)
    revision = os.environ.get("LOBOTOROBOTO_REAL_VIDEO_REVISION") or (
        REVISION if repo == MODEL else None
    )
    clips = os.environ.get("LOBOTOROBOTO_REAL_VIDEO_DATA") or DATA["repo"]
    ours = clips == DATA["repo"]
    recipe = RECIPE.read_text(encoding="utf-8")
    began = time.monotonic()
    seen = hub.look(repo, real_store, revision)
    assert seen.why_not is None, seen.why_not
    files = hub.fetch(seen, real_store)
    said("fetched", files=len(files), seconds=round(time.monotonic() - began))
    client = TestClient(create_app(real_store, KEY, any_recipe=True))
    model = {
        "repo": repo,
        "revision": seen.revision,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    wanted: dict[str, str] = {
        **({key: value for key, value in DATA.items() if key != "repo"} if ours else {}),
        "repo": clips,
        **(
            {"revision": os.environ["LOBOTOROBOTO_REAL_VIDEO_DATA_REVISION"]}
            if os.environ.get("LOBOTOROBOTO_REAL_VIDEO_DATA_REVISION")
            else {}
        ),
        **(
            {"file": os.environ["LOBOTOROBOTO_REAL_VIDEO_FILE"]}
            if os.environ.get("LOBOTOROBOTO_REAL_VIDEO_FILE")
            else {}
        ),
        **(
            {"column": os.environ["LOBOTOROBOTO_REAL_VIDEO_CAPTION"]}
            if os.environ.get("LOBOTOROBOTO_REAL_VIDEO_CAPTION")
            else {}
        ),
        **(
            {"image": os.environ["LOBOTOROBOTO_REAL_VIDEO_CLIPS"]}
            if os.environ.get("LOBOTOROBOTO_REAL_VIDEO_CLIPS")
            else {}
        ),
    }
    looked = done(
        client, "/train/look", {"model": model, "data": wanted, "rank": 4, "recipe": recipe}
    )
    assert looked["why_not"] is None, looked["why_not"]
    said("looked", rows=looked["data"]["rows"], tensors=len(looked["tensors"]))
    asked = {
        "model": model,
        "data": {
            **wanted,
            "revision": looked["data"]["revision"],
            "file": looked["data"]["file"],
            "column": looked["data"]["column"],
            "image": looked["data"]["image"],
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "recipe": recipe,
    }
    start: dict[str, Any] = {"step": 0, "adapter": None, "optimizer": None}
    steps = int(os.environ.get("LOBOTOROBOTO_REAL_VIDEO_STEPS", "40"))
    taken = time.monotonic()
    stepped = done(client, "/train/steps", {**asked, "from": start, "steps": steps})
    said("trained", losses=stepped["losses"], seconds=round(time.monotonic() - taken))
    finished = done(
        client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True}
    )
    held = finished["held_back"]
    said("finished", held_back=held, staged=len(finished["staged"]), findings=finished["findings"])
    assert held["with"] < held["without"]
    assert {each["name"] for each in finished["staged"]} <= set(looked["tensors"])
    assert finished["pictures"], "the clips made before and after, as strips"
    # The way back: the model's own files are as they were fetched, byte for byte.
    assert hub.fetch(seen, real_store) == files
    said("whole run", seconds=round(time.monotonic() - began))
