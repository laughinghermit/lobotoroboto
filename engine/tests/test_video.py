"""A video model (text to video) on tiny pipelines of three ways a pipeline of clips is made,
on made-up clips: it opens on the image models' one path, its clips are read from frames, an
animated GIF or a video file, a training by the tests' video recipe stages only its
denoiser's tensors, what it makes is shown as one picture (a strip of frames), and the way
back is exact. A model of clips handed pictures, or one of pictures handed clips, is refused
in a sentence. Nothing here reaches the Hub."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import threading
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import (
    VIDEO_KINDS,
    Tiny,
    build_video_kind,
    fetched_from,
    own_recipe,
    records_of,
    stored_video,
    write_clips,
    write_pictures,
)
from fastapi.testclient import TestClient
from PIL import Image
from test_recipes import DATA, KEY, done, lines_of, model_of

from lobotoroboto_engine import hub, recipe
from lobotoroboto_engine.image import data as clips_data
from lobotoroboto_engine.image import training
from lobotoroboto_engine.image.opening import open_image_model
from lobotoroboto_engine.language import data
from lobotoroboto_engine.language.opening import device_to_use
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import sha256_of
from lobotoroboto_engine.work import Telling

# How each tiny kind's clips are kept: every way a data set holds one is read.
HELD = {"unet3d": "gif", "wan": "frames", "ltx": "mp4", "cogvideox": "frames"}

pytestmark = pytest.mark.usefixtures("small_clips")


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def served(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A made-up data set of this one parquet file, in place of fetching one."""
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, _revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-4.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)


@pytest.fixture(params=VIDEO_KINDS)
def video(
    request: pytest.FixtureRequest, video_kind_folders: dict[str, Path], tmp_path: Path
) -> Tiny:
    return stored_video(video_kind_folders, str(request.param), tmp_path)


def kind_of(tiny: Tiny) -> str:
    return tiny.repo.rsplit("-", 1)[-1]


def a_strip(output: object, *, frames: int = 5) -> tuple[int, int]:
    """The size of a strip `show` made: a JPEG of `frames` square frames side by side."""
    assert isinstance(output, str)
    assert output
    with Image.open(io.BytesIO(base64.b64decode(output))) as picture:
        assert picture.format == "JPEG"
        width, height = picture.size
    assert width == frames * height
    return width, height


def test_clips_are_read_from_frames_animated_pictures_and_video_files(tmp_path: Path) -> None:
    for kind in ("frames", "gif", "mp4"):
        path = write_clips(tmp_path / f"{kind}.parquet", 6, kind=kind)
        clips = clips_data.read_clips(path, "train.parquet", None, None)
        assert (clips.clip, clips.caption, len(clips.clips)) == ("video", "text", 6)
        assert len(clips.clips[0]) == (8 if kind == "frames" else 1)
        clip = clips_data.decoded_clip(clips.clips[0], 8, 5)
        assert clip.shape == (3, 5, 8, 8)
        assert float(clip.min()) >= -1.0
        assert float(clip.max()) <= 1.0
        # The square moves: its first and last frames differ.
        assert not torch.allclose(clip[:, 0], clip[:, -1], atol=0.05)
        # A clip of fewer frames than asked repeats its last.
        longer = clips_data.decoded_clip(clips.clips[0], 8, 12)
        assert torch.equal(longer[:, -1], longer[:, -2])


def test_a_file_with_no_clips_is_refused_in_a_sentence(tmp_path: Path) -> None:
    import pyarrow  # noqa: PLC0415
    import pyarrow.parquet  # noqa: PLC0415

    path = tmp_path / "words.parquet"
    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    writer.write_table(arrow.table({"text": ["a", "b"]}), path)
    with pytest.raises(recipe.Refused) as refused:
        clips_data.read_clips(path, "words.parquet", None, None)
    assert refused.value.reason == clips_data.NO_CLIPS.format(file="words.parquet")


def test_a_video_model_is_read_from_its_own_pipeline(video: Tiny) -> None:
    opened = open_image_model(video.store, video.repo, video.revision, video.files)
    assert training.makes_clips(opened)
    clip = training.clip_of(opened)
    assert clip is not None
    # Five frames: one first frame and one step of four where the autoencoder shrinks time
    # by four, or five pictures where it reads one at a time.
    assert clip.frames == 5
    assert clip.apart == (kind_of(video) == "unet3d")
    parts = training._parts(opened)  # pyright: ignore[reportPrivateUsage]
    # Its latents laid out as its own pipeline lays them: frame before channel where it makes
    # them so (as CogVideoX's does), read from the pipeline alone.
    assert parts.clip is not None
    assert parts.clip.frames_first == (kind_of(video) == "cogvideox")
    if not parts.flow:
        # The noise of each step is the model's own schedule's, shifted where it shifts it.
        own = opened.pipeline.scheduler.alphas_cumprod
        assert torch.allclose(parts.schedule.alphas_cumprod, own.float())
    training.refuse_untrainable(opened)
    assert training.places_of(opened)
    # Only the denoiser's tensors are named by a change.
    assert opened.denoiser.held is not None
    assert opened.denoiser.held <= set(opened.denoiser.model.state_dict())


def test_a_point_of_the_schedule_is_set_where_the_pipeline_takes_none(video: Tiny) -> None:
    opened = open_image_model(video.store, video.repo, video.revision, video.files)
    parts = training._parts(opened)  # pyright: ignore[reportPrivateUsage]
    side = training.side_of(opened)
    pixels = torch.zeros((1, 3, 5, side, side))
    latents = training._latents(opened, parts, pixels, torch.Generator().manual_seed(0))  # pyright: ignore[reportPrivateUsage]
    laid = training._laid_out(opened, latents, parts)  # pyright: ignore[reportPrivateUsage]
    seen: list[float] = []
    for at in (0.2, 0.8) if parts.flow else (20.0, 80.0):
        training._call(opened, parts, ["a red circle"], at, laid)  # pyright: ignore[reportPrivateUsage]
        seen.append(float(parts.schedule.sigmas[0] if parts.flow else parts.schedule.timesteps[0]))
    # Each point is its own: training does not run at one noise.
    assert seen[0] < seen[1]
    if not parts.flow:
        assert seen == [20.0, 80.0]
    # The schedule is left as it was found.
    assert "set_timesteps" not in vars(parts.schedule)
    assert opened.pipeline.scheduler is not parts.schedule


def test_a_video_model_trains_by_its_recipe_and_goes_back(
    video: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(write_clips(tmp_path / "clips.parquet", 16, kind=HELD[kind_of(video)]), monkeypatch)
    client = TestClient(create_app(video.store, KEY, any_recipe=True))
    text = own_recipe("video")
    model = model_of(video)
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model, "data": {"repo": DATA["repo"]}, "rank": 4, "recipe": text},
        )
    )
    assert looked["why_not"] is None, looked
    assert (looked["data"]["column"], looked["data"]["image"]) == ("text", "video")
    assert looked["recipe"] == hashlib.sha256(text.encode()).hexdigest()
    assert looked["tensors"]
    asked = {
        "model": model,
        "data": {**DATA, "column": "text", "image": "video"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": text,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 4}))
    assert stepped["step"] == 4
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    held = finished["held_back"]
    assert all(math.isfinite(held[each]) for each in ("without", "with", "merged")), held
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    assert staged
    assert {each["name"] for each in staged} <= set(looked["tensors"])
    # What it made before and after is one picture each: a strip of frames.
    assert finished["kind"] == "image"
    assert finished["pictures"]
    for each in finished["pictures"]:
        assert a_strip(each["before"]) == a_strip(each["after"])

    # Its tests: each row through the recipe's `show`, before and with the change laid over.
    rows = {**DATA, "column": "text", "image": "video"}
    tests = [{"row": 0, "data": rows}, {"text": "a blue square"}]
    shown = done(
        lines_of(
            client, "/show", {"model": model, "recipe": text, "inputs": tests, "staged": staged}
        )
    )
    assert len(shown["outputs"]) == 2
    for each in shown["outputs"]:
        assert each["before"]["picture"]
        assert each["after"]["picture"]
        assert a_strip(each["before"]["output"]) == a_strip(each["after"]["output"])
    assert len(shown["changed"]) == len(staged)

    # The way back: its own files are untouched, and opened without the change it measures
    # what it measured before the training, exactly.
    assert records_of(video.folder) == video.files
    loaded = recipe.load(video.store, text, any_recipe=True)
    given = recipe.Model(
        folder=video.folder,
        repo=video.repo,
        revision=video.revision,
        store=video.store,
        files=tuple(video.files),
        overlays=(),
        device_map=None,
        device=device_to_use(),
    )
    opened = loaded.call("open", given)
    every = recipe.rows_of(
        loaded,
        opened,
        recipe.Data(
            video.store,
            data.DataFile(DATA["repo"], DATA["revision"], DATA["file"]),
            tmp_path / "clips.parquet",
            "text",
            "video",
        ),
    )
    _train, held_back = recipe.split(loaded, every)
    assert recipe.measure(loaded, opened, held_back, quiet()) == held["without"]


def test_the_image_recipe_on_a_video_model_is_refused_in_a_sentence(
    video_kind_folders: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored_video(video_kind_folders, "wan", tmp_path)
    path = write_pictures(tmp_path / "pictures.parquet", 16)
    served(path, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {
                "model": model_of(tiny),
                "data": {"repo": DATA["repo"]},
                "rank": 4,
                "recipe": earlier("image"),
            },
        )
    )
    assert looked["why_not"] == training.PICTURES_FOR_CLIPS


def test_the_video_recipe_on_an_image_model_is_refused_in_a_sentence(
    image_model: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(write_clips(tmp_path / "clips.parquet", 16), monkeypatch)
    client = TestClient(create_app(image_model.store, KEY, any_recipe=True))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {
                "model": model_of(image_model),
                "data": {"repo": DATA["repo"]},
                "rank": 4,
                "recipe": earlier("video"),
            },
        )
    )
    assert looked["why_not"] == training.CLIPS_FOR_PICTURES


# ---------------------------------------------------------------------------------------
# Data sets of loose files: a folder of clips (or pictures) and a `metadata.jsonl` beside
# them that names each by `file_name`, as the Hub lays one out; or a column of a file's bytes
# as they are.


def loose(folder: Path, kind: str = "mp4", count: int = 16) -> Path:
    """A made-up data set of loose files, as the Hub keeps one: `videos/<n>.mp4` (or
    `images/<n>.png`) and `metadata.jsonl` naming each by `file_name`, with its caption."""
    import json  # noqa: PLC0415

    import pyarrow.parquet  # noqa: PLC0415

    folder.mkdir(parents=True, exist_ok=True)
    written = write_clips(folder / "held.parquet", count, kind=kind)
    reader: Any = pyarrow.parquet
    rows = reader.read_table(written).to_pylist()
    written.unlink()
    lines: list[str] = []
    for index, row in enumerate(rows):
        suffix = "mp4" if kind == "mp4" else "gif"
        name = f"videos/{index}.{suffix}"
        (folder / "videos").mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(row["video"]["bytes"])
        lines.append(json.dumps({"file_name": name, "text": row["text"]}))
    (folder / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def served_folder(folder: Path, monkeypatch: pytest.MonkeyPatch, chosen: str) -> None:
    """A made-up data set of every file in a folder, in place of the Hub."""
    listed = tuple(
        hub.Listed(str(path.relative_to(folder)), path.stat().st_size, sha256_of(path), "")
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    )

    def fetched(_store: Any, wanted: data.DataFile) -> Path:
        return folder / wanted.file

    def listing(repo: str, _revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-4.0", False, listed, None)

    monkeypatch.setattr(data, "data_file", fetched)
    monkeypatch.setattr(data, "listing", listing)
    assert any(each.path == chosen for each in listed)


def test_clips_kept_as_loose_files_are_fetched_from_the_same_data_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = loose(tmp_path / "set")
    served_folder(folder, monkeypatch, "metadata.jsonl")
    given = recipe.Data(
        recipe.LocalStore(tmp_path / "store"),
        data.DataFile(DATA["repo"], DATA["revision"], "metadata.jsonl"),
        folder / "metadata.jsonl",
        None,
        None,
    )
    clips = recipe.read_clips(given)
    assert (clips.clip, clips.caption, len(clips.clips)) == ("file_name", "text", 16)
    assert clips.clips[3] == ((folder / "videos/3.mp4").read_bytes(),)
    assert clips_data.decoded_clip(clips.clips[3], 8, 5).shape == (3, 5, 8, 8)
    # Without the engine's own fetching, a row that names a file is said, not guessed.
    with pytest.raises(recipe.Refused) as refused:
        clips_data.read_clips(folder / "metadata.jsonl", "metadata.jsonl", None, None)
    assert refused.value.reason == clips_data.NO_FETCHING.format(file="metadata.jsonl")


def test_a_row_names_no_file_outside_the_data_set(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    path = tmp_path / "metadata.jsonl"
    path.write_text(json.dumps({"file_name": "../../secret.mp4", "text": "a"}) + "\n")
    asked: list[str] = []

    def fetch(name: str) -> bytes | None:
        asked.append(name)
        return None

    with pytest.raises(recipe.Refused, match="hold no clip"):
        clips_data.read_clips(path, "sub/metadata.jsonl", None, None, fetch)
    assert asked == []


def test_clips_kept_as_a_column_of_bytes_are_read(tmp_path: Path) -> None:
    import pyarrow  # noqa: PLC0415
    import pyarrow.parquet  # noqa: PLC0415

    held = clips_data.read_clips(
        write_clips(tmp_path / "held.parquet", 4, kind="mp4"), "x.parquet", None, None
    )
    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    path = tmp_path / "plain.parquet"
    # As a data set written from WebDataset's shards keeps them: `mp4` bytes and `txt`.
    writer.write_table(
        arrow.table({"mp4": [each[0] for each in held.clips], "txt": list(held.captions)}), path
    )
    clips = clips_data.read_clips(path, "plain.parquet", None, None)
    assert (clips.clip, clips.caption) == ("mp4", "txt")
    assert clips.clips == held.clips


def test_pictures_kept_as_loose_files_are_fetched_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json  # noqa: PLC0415

    import pyarrow.parquet  # noqa: PLC0415

    folder = tmp_path / "set"
    (folder / "train").mkdir(parents=True)
    reader: Any = pyarrow.parquet
    rows = reader.read_table(write_pictures(tmp_path / "p.parquet", 5)).to_pylist()
    lines = []
    for index, row in enumerate(rows):
        (folder / f"train/{index}.png").write_bytes(row["image"]["bytes"])
        lines.append(json.dumps({"file_name": f"{index}.png", "text": row["text"]}))
    (folder / "train/metadata.jsonl").write_text("\n".join(lines) + "\n")
    served_folder(folder, monkeypatch, "train/metadata.jsonl")
    given = recipe.Data(
        recipe.LocalStore(tmp_path / "store"),
        data.DataFile(DATA["repo"], DATA["revision"], "train/metadata.jsonl"),
        folder / "train/metadata.jsonl",
        None,
        None,
    )
    pictures = recipe.read_pictures(given)
    assert (pictures.image, len(pictures.images)) == ("file_name", 5)
    assert pictures.images[2] == (folder / "train/2.png").read_bytes()


def test_a_video_model_trains_on_loose_files(
    video_kind_folders: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored_video(video_kind_folders, "wan", tmp_path)
    served_folder(loose(tmp_path / "set"), monkeypatch, "metadata.jsonl")
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    text = own_recipe("video")
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model_of(tiny), "data": {"repo": DATA["repo"]}, "rank": 4, "recipe": text},
        )
    )
    assert looked["why_not"] is None, looked
    assert (looked["data"]["file"], looked["data"]["image"]) == ("metadata.jsonl", "file_name")
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "file": "metadata.jsonl", "column": "text", "image": "file_name"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": text,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 2}))
    assert stepped["step"] == 2


@pytest.fixture(scope="module")
def image_to_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("video-cogvideox-i2v") / "tiny"
    folder.mkdir()
    build_video_kind(folder, "cogvideox_i2v")
    return folder


def test_a_model_that_makes_a_clip_from_a_picture_starts_from_each_clip_s_first_frame(
    image_to_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pipeline whose own call takes a picture (image to video) is taught each clip from its
    own first frame, with its latents laid out frame before channel as its pipeline lays them;
    its test's input is a row, and a test's text alone is said not to do."""
    tiny = stored_video({"cogvideox_i2v": image_to_video}, "cogvideox_i2v", tmp_path)
    served(write_clips(tmp_path / "clips.parquet", 16, kind="frames"), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    text = own_recipe("video")
    model = model_of(tiny)
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model, "data": {"repo": DATA["repo"]}, "rank": 4, "recipe": text},
        )
    )
    assert looked["why_not"] is None, looked
    assert "first frame" in looked["data"]["sample"][0]
    asked = {
        "model": model,
        "data": {**DATA, "column": "text", "image": "video"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": text,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 2}))
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    assert math.isfinite(finished["held_back"]["merged"])
    assert finished["pictures"]
    rows = {**DATA, "column": "text", "image": "video"}
    shown = done(
        lines_of(
            client, "/show", {"model": model, "recipe": text, "inputs": [{"row": 0, "data": rows}]}
        )
    )
    assert shown["outputs"][0]["before"]["picture"]
    said = lines_of(
        client, "/show", {"model": model, "recipe": text, "inputs": [{"text": "a blue square"}]}
    )[-1]
    assert "Name it by `row`" in str(said), said
    assert records_of(tiny.folder) == tiny.files


def earlier(name: str) -> str:
    """An example of one kind that shipped before 2026-12-01, byte for byte: still run on a
    laptop, by which commits that stand were trained."""
    return (Path(__file__).with_name("earlier") / f"{name}.py").read_text(encoding="utf-8")
