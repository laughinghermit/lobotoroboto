"""A teaching with LoRA on one real image model (text to image), as the matrix of language
models has one for each kind (`test_real_matrix.py`), through the engine's own addresses, as
the app calls them:

1. The model is looked at and fetched by its parts, and taught with LoRA on its denoiser
   from a public data set of pictures and captions on the Hub, by name: steps in calls of
   fifty, merged, measured on the pictures held back, with three pictures made before and
   after, and checked by the fast check-up.
2. The way back: the model as it leaves (built by `posting.build`) holds exactly the
   changed tensors, with the bytes the change named, and every other file as the model's
   own; with the change taken back, every file is the model's own again. The model opened
   again with the change kept measures what the merge measured.

Run on demand only, on a GPU:

    LOBOTOROBOTO_REAL_IMAGE=bk-sdm-tiny uv run pytest -m real -s tests/test_real_image.py

with `sana-600m` (flow matching, a transformer) or `segmind-vega` (an SDXL) in its place.

Numbers and counts are printed, each as one JSON line before it is checked, so a run that
stops still leaves what it measured; and the six small pictures, each as a line of its own,
to be looked at.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lobotoroboto_engine import posting, server
from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import training as image_training
from lobotoroboto_engine.image.opening import open_image_model
from lobotoroboto_engine.language.benchmarks import DataFile
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore, sha256_of
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

MODELS = {
    # The smallest Stable Diffusion 1 that diffusers trains with LoRA: Nota AI's
    # BK-SDM-Tiny (0.5 billion parameters in its UNet, text encoder and autoencoder),
    # CreativeML OpenRAIL-M, ungated, every part in safetensors.
    "bk-sdm-tiny": ("nota-ai/bk-sdm-tiny", "0364108e53b7f7f4d2585e817a0b7a83dc261cfa"),
    # The smallest Sana that diffusers trains with LoRA by flow matching: NVIDIA's Sana
    # 600M at 512 pixels (a transformer denoiser of 0.6 billion parameters, Gemma 2 2B as its
    # text encoder, an autoencoder that shrinks a picture 32 times), Apache-2.0, ungated.
    "sana-600m": (
        "Efficient-Large-Model/Sana_600M_512px_diffusers",
        "83d7a190bfd1fd070570a793d2dab5c7a3231b9d",
    ),
    # A small SDXL (two text encoders, sizes as added words): Segmind's Vega, distilled from
    # SDXL to a UNet of 0.75 billion parameters, Apache-2.0, ungated.
    "segmind-vega": ("segmind/Segmind-Vega", "7714c4363e5856ff974a4f4b068e8691f26d0b40"),
}
KIND = os.environ.get("LOBOTOROBOTO_REAL_IMAGE", "bk-sdm-tiny")
REPO, REVISION = MODELS[KIND]
# 755 pictures of The Simpsons with captions written by BLIP (CC BY-NC-SA 4.0), 50 MB.
DATA = {
    "repo": "Norod78/simpsons-blip-captions",
    "revision": "3fe6546a4680db3b29a73ab9b6d8eeb955c7f3c3",
    "file": "data/train-00000-of-00001-869eb753312e0f73.parquet",
    "column": "text",
}
RANK = 4
# diffusers' example's own learning rate.
LEARNING_RATE = float(os.environ.get("LOBOTOROBOTO_REAL_LEARNING_RATE", "0.0001"))
STEPS = int(os.environ.get("LOBOTOROBOTO_REAL_STEPS", "200"))
KEY = "k" * 40


def said(what: str, **numbers: object) -> None:
    """One line of what was measured."""
    print(json.dumps({"kind": KIND, "what": what, **numbers}), flush=True)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def done(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        assert response.status_code == 200
        lines = [json.loads(line) for line in response.iter_lines() if line]
    last = lines[-1]
    assert "done" in last, last
    return last["done"]


def test_an_image_model_is_taught_merged_checked_and_taken_back() -> None:
    root = Path(os.environ.get("LOBOTOROBOTO_TEST_STORE") or tempfile.mkdtemp())
    store = LocalStore(root)
    client = TestClient(server.create_app(store, KEY))
    began = time.monotonic()

    seen = done(client, "/look", {"repo": REPO, "revision": REVISION})
    assert seen["why_not"] is None
    assert seen["kind"] == "image"
    said("looked", files=len(seen["files"]), bytes=seen["size"], family=seen["family"])
    fetched = done(client, "/fetch", {"repo": REPO, "revision": REVISION})
    files = fetched["files"]
    records = tuple(FileRecord(each["path"], each["size"], each["sha256"]) for each in files)
    model = {"repo": REPO, "revision": REVISION, "files": files}
    said("fetched", files=len(files), seconds=round(time.monotonic() - began))

    looked = done(
        client,
        "/train/look",
        {
            "model": model,
            "data": {"repo": DATA["repo"], "revision": DATA["revision"]},
            "rank": RANK,
        },
    )
    assert looked["why_not"] is None, looked["why_not"]
    assert looked["data"]["image"] == "image"
    said(
        "training looked at",
        pictures=looked["data"]["rows"],
        tensors=len(looked["tensors"]),
        parameters=looked["parameters"],
    )

    asked: dict[str, Any] = {
        "model": model,
        "data": DATA,
        "rank": RANK,
        "learning_rate": LEARNING_RATE,
    }
    start: dict[str, Any] = {"step": 0, "adapter": None, "optimizer": None}
    losses: list[float] = []
    while start["step"] < STEPS:
        calls = min(50, STEPS - start["step"])
        stepped = done(client, "/train/steps", {**asked, "from": start, "steps": calls})
        losses += stepped["losses"]
        start = {
            "step": stepped["step"],
            "adapter": stepped["adapter"],
            "optimizer": stepped["optimizer"],
        }
        said(
            "trained",
            step=start["step"],
            mean_loss=sum(stepped["losses"]) / len(stepped["losses"]),
            seconds=round(time.monotonic() - began),
        )

    finished = done(client, "/train/finish", {**asked, "adapter": start["adapter"], "merge": True})
    held = finished["held_back"]
    said(
        "finished",
        held_back=held,
        better=(held["without"] - held["merged"]) / held["without"],
        relative_change=finished["relative_change"],
        staged=len(finished["staged"]),
        findings=len(finished["findings"]),
        rows=finished["rows"],
        pictures=len(finished["pictures"]),
        seconds=round(time.monotonic() - began),
    )
    for index, pictured in enumerate(finished["pictures"]):
        for side in ("before", "after"):
            print(json.dumps({"picture": index, "side": side, "jpeg": pictured[side]}), flush=True)
    assert len(finished["pictures"]) == 3
    assert held["with"] < held["without"]
    assert finished["findings"] == []

    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    fast = done(client, "/checkup/fast", {"model": model, "staged": staged, "made_by": "training"})
    findings = [row for row in fast["rows"] if row["finding"] is not None]
    said("checked", rows=len(fast["rows"]), findings=len(findings), note=fast["text_only"])
    assert fast["text_only"] == image_training.WORDS_DO_NOT_APPLY
    assert findings == []

    # The way back.
    overlays = [Overlay(each["name"], each["sha256"]) for each in staged]
    built = root / "built"
    posting.build(
        store,
        repo=REPO,
        revision=REVISION,
        files=records,
        overlays=overlays,
        into=built,
        telling=quiet(),
    )
    changed = [record.path for record in records if sha256_of(built / record.path) != record.sha256]
    denoiser = "unet/" if any(r.path.startswith("unet/") for r in records) else "transformer/"
    assert changed
    assert all(path.startswith(denoiser) and path.endswith(".safetensors") for path in changed)
    back = root / "back"
    posting.build(
        store,
        repo=REPO,
        revision=REVISION,
        files=records,
        overlays=[],
        into=back,
        telling=quiet(),
    )
    same = all(sha256_of(back / record.path) == record.sha256 for record in records)
    said("way back", files_changed_by_the_commit=changed, all_files_as_they_were_after_revert=same)
    assert same

    # Opened a second time beside the engine's own open copy: on a 24 GB GPU that fits a small
    # model only (Sana 600M in f32 does not; its run says so).
    reopened = open_image_model(store, REPO, REVISION, records, overlays=overlays)
    pictures = pictures_data.pictures_of(
        store, DataFile(DATA["repo"], DATA["revision"], DATA["file"]), DATA["column"]
    )
    _train, held_back = image_training.split(pictures)
    again = image_training.held_back_loss(reopened, pictures, held_back, quiet())
    said("reopened with the commit", held_back=again, seconds=round(time.monotonic() - began))
    # The same numbers, up to what a GPU computes in another order.
    assert abs(again - held["merged"]) <= 1e-3 * held["merged"]
