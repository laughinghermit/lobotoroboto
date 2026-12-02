"""Every kind of text-to-image model diffusers trains with LoRA, each built here from
diffusers' own classes at a tiny size (`conftest.build_image_kind`): SDXL, SD3, FLUX, Sana
and PixArt-Sigma. Each opens, its training is prepared by its own pipeline and passes the
check of one whole step, LoRA attaches to its attention, a training lowers the loss on the
pictures held back, the merge is staged and is what is measured, the pictures are made
before and after, the model is posted with only its denoiser's files changed and the way
back is exact. Nothing here reaches the Hub."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
import torch
from conftest import Tiny, write_pictures

from lobotoroboto_engine import posting
from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image import training
from lobotoroboto_engine.image.opening import ImageOpened, open_image_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import sha256_of
from lobotoroboto_engine.work import Telling

FILE = "data/train-00000-of-00001.parquet"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture
def opened(image_kind: Tiny) -> ImageOpened:
    return open_image_model(
        image_kind.store, image_kind.repo, image_kind.revision, image_kind.files
    )


@pytest.fixture
def pictures(tmp_path: Path) -> pictures_data.Pictures:
    path = write_pictures(tmp_path / "pictures.parquet", 24)
    return pictures_data.read_pictures(path, FILE, None, None)


def test_each_kind_opens_and_its_own_pipeline_prepares_its_training(
    opened: ImageOpened, image_kind: Tiny
) -> None:
    index = pipelines.index_of(image_kind.folder)
    assert pipelines.not_trained(index) is None
    training.refuse_untrainable(opened)
    places = training.places_of(opened)
    assert places
    assert {place.path.rsplit(".", 1)[-1] for place in places} <= {"to_q", "to_k", "to_v", "0"}


def test_each_kind_learns_merges_and_goes_back_exactly(
    opened: ImageOpened, image_kind: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the image example, as a job trains it: steps lower the loss on the pictures held
    back, the merge is staged, pictures are made before and after, and the model is posted
    with only its denoiser's files changed; with the change taken back, none."""
    from conftest import fetched_from, own_recipe  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415
    from test_recipes import DATA, KEY, done, lines_of, model_of  # noqa: PLC0415

    from lobotoroboto_engine import hub  # noqa: PLC0415
    from lobotoroboto_engine.language import data  # noqa: PLC0415
    from lobotoroboto_engine.server import create_app  # noqa: PLC0415

    path = write_pictures(tmp_path / "train.parquet", 24)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")
    monkeypatch.setattr(
        data,
        "listing",
        lambda repo, _revision: data.Listing(
            repo, DATA["revision"], "cc-by-4.0", False, (listed,), None
        ),
    )
    client = TestClient(create_app(image_kind.store, KEY, any_recipe=True))
    asked = {
        "model": model_of(image_kind),
        "data": {**DATA, "column": "text", "image": "image"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": own_recipe("image"),
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 20}))
    assert all(torch.isfinite(torch.tensor(stepped["losses"])))
    ended = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    assert ended["held_back"]["with"] < ended["held_back"]["without"]
    assert ended["staged"]
    assert len(ended["pictures"]) == 3
    assert all(each["before"] and each["after"] for each in ended["pictures"])
    overlays = [Overlay(each["name"], each["after"]) for each in ended["staged"]]
    # Posted, only the denoiser's files change; with the change taken back, none.
    denoiser = opened.index.denoiser.slot
    built = tmp_path / "built"
    posting.build(
        image_kind.store,
        repo=image_kind.repo,
        revision=image_kind.revision,
        files=image_kind.files,
        overlays=overlays,
        into=built,
        telling=quiet(),
    )
    changed = [
        record.path
        for record in image_kind.files
        if sha256_of(built / record.path) != record.sha256
    ]
    assert changed
    assert all(path.startswith(f"{denoiser}/") for path in changed)
    back = tmp_path / "back"
    posting.build(
        image_kind.store,
        repo=image_kind.repo,
        revision=image_kind.revision,
        files=image_kind.files,
        overlays=[],
        into=back,
        telling=quiet(),
    )
    assert all(sha256_of(back / record.path) == record.sha256 for record in image_kind.files)
