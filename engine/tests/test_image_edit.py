"""A model that edits a picture by an instruction, on a tiny InstructPix2Pix pipeline, on
made-up edits: it opens on the image models' one path, the picture to edit is handed to its
own pipeline, a training by the tests' editing recipe stages only its denoiser's tensors,
what it makes of a row is the edited picture, and the way back is exact. A model of words
alone is refused edits in a sentence. Nothing here reaches the Hub."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path

import pytest
import torch
from conftest import Tiny, own_recipe, records_of, write_edits, write_pictures
from fastapi.testclient import TestClient
from PIL import Image
from test_recipes import DATA, KEY, done, lines_of, model_of
from test_video import served

from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import training
from lobotoroboto_engine.image.opening import open_image_model
from lobotoroboto_engine.server import create_app

EDITS = {**DATA, "column": "edit_prompt", "image": "edited_image"}


def test_the_picture_to_edit_and_what_it_should_become_are_found(tmp_path: Path) -> None:
    edits = pictures_data.read_edits(
        write_edits(tmp_path / "edits.parquet", 6), "edits.parquet", None, None
    )
    assert (edits.source, edits.caption, edits.image) == (
        "input_image",
        "edit_prompt",
        "edited_image",
    )
    assert len(edits.images) == len(edits.sources) == 6
    assert edits.captions[0] == "make it blue"
    assert edits.sources[1] != edits.images[1]
    # A file of one column of pictures holds no edit.
    with pytest.raises(pictures_data.Refused, match="fewer than two columns of pictures"):
        pictures_data.read_edits(write_pictures(tmp_path / "p.parquet", 4), "p.parquet", None, None)


def test_the_denoiser_is_handed_the_latents_then_the_picture_s_own(edit_model: Tiny) -> None:
    opened = open_image_model(
        edit_model.store, edit_model.repo, edit_model.revision, edit_model.files
    )
    training.refuse_untrainable(opened)
    parts = training._parts(opened)  # pyright: ignore[reportPrivateUsage]
    side = training.side_of(opened)
    latents = training._latents(  # pyright: ignore[reportPrivateUsage]
        opened, parts, torch.zeros((1, 3, side, side)), torch.Generator().manual_seed(0)
    )
    image = [training._grey(side)]  # pyright: ignore[reportPrivateUsage]
    args, kwargs, _sigma, along = training._call(  # pyright: ignore[reportPrivateUsage]
        opened, parts, ["make it blue"], 50.0, latents, image=image
    )
    given = args[0] if args else kwargs[parts.hidden]
    # In the channels: four of the latents given, then four of the picture's own.
    assert along == 1
    assert given.shape[1] == 2 * latents.shape[1]
    assert torch.equal(given[:, :4], latents)


def test_an_editing_model_trains_by_its_recipe_and_goes_back(
    edit_model: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(write_edits(tmp_path / "edits.parquet", 16), monkeypatch)
    client = TestClient(create_app(edit_model.store, KEY, any_recipe=True))
    text = own_recipe("image_edit")
    model = model_of(edit_model)
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model, "data": {"repo": DATA["repo"]}, "rank": 4, "recipe": text},
        )
    )
    assert looked["why_not"] is None, looked
    assert (looked["data"]["column"], looked["data"]["image"]) == ("edit_prompt", "edited_image")
    asked = {"model": model, "data": EDITS, "rank": 4, "learning_rate": 0.01, "recipe": text}
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 20}))
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    held = finished["held_back"]
    assert held["with"] < held["without"], held
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    assert staged
    assert {each["name"] for each in staged} <= set(looked["tensors"])
    assert finished["pictures"]

    # A row's picture, edited by its instruction, before and with the change laid over.
    tests = [{"row": 0, "data": EDITS}, {"row": 1, "data": EDITS}]
    shown = done(
        lines_of(
            client, "/show", {"model": model, "recipe": text, "inputs": tests, "staged": staged}
        )
    )
    for each in shown["outputs"]:
        assert each["before"]["picture"]
        with Image.open(io.BytesIO(base64.b64decode(each["after"]["output"]))) as picture:
            assert picture.format == "JPEG"
            assert picture.size == (8, 8)
    # An edit needs a picture: a test of words alone is told, not guessed.
    words = lines_of(
        client, "/show", {"model": model, "recipe": text, "inputs": [{"text": "make it red"}]}
    )
    assert "done" not in words[-1]
    assert records_of(edit_model.folder) == edit_model.files


def test_a_model_of_words_alone_is_refused_edits_in_a_sentence(
    image_model: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(write_edits(tmp_path / "edits.parquet", 16), monkeypatch)
    client = TestClient(create_app(image_model.store, KEY, any_recipe=True))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {
                "model": model_of(image_model),
                "data": {"repo": DATA["repo"]},
                "rank": 4,
                "recipe": earlier("image_edit"),
            },
        )
    )
    assert looked["why_not"] == training.EDITS_FOR_WORDS


def earlier(name: str) -> str:
    """An example of one kind that shipped before 2026-12-01, byte for byte: still run on a
    laptop, by which commits that stand were trained."""
    return (Path(__file__).with_name("earlier") / f"{name}.py").read_text(encoding="utf-8")
