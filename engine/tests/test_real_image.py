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
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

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
