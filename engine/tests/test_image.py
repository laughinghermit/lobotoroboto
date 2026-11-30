"""An image model (text to image) on the tiny pipeline, on made-up pictures: it opens, LoRA
attaches to its denoiser, a training lowers the loss on the pictures held back, the merge is
staged, the model is posted with every other file as it was, and the way back is exact.
Nothing here reaches the Hub."""

from __future__ import annotations

import base64
import io
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import Tiny, write_pictures
from PIL import Image

from lobotoroboto_engine import hub, posting
from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image import training
from lobotoroboto_engine.image.opening import ImageOpened, open_image_model
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, sha256_of
from lobotoroboto_engine.work import Telling

FILE = "data/train-00000-of-00001.parquet"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture
def opened(image_model: Tiny) -> ImageOpened:
    return open_image_model(
        image_model.store, image_model.repo, image_model.revision, image_model.files
    )


@pytest.fixture
def pictures(tmp_path: Path) -> pictures_data.Pictures:
    path = write_pictures(tmp_path / "pictures.parquet", 24)
    return pictures_data.read_pictures(path, FILE, None, None)


def trained(
    opened: ImageOpened,
    image_model: Tiny,
    pictures: pictures_data.Pictures,
    count: int,
    start: Start | None = None,
) -> training.Stepped:
    return training.steps(
        opened,
        image_model.store,
        pictures,
        rank=4,
        learning_rate=1e-2,
        start=start or Start(0, None, None),
        count=count,
        telling=quiet(),
    )


def test_an_image_model_opens_with_its_denoiser_as_the_open_model(opened: ImageOpened) -> None:
    assert opened.index.kind == "StableDiffusionPipeline"
    assert opened.index.denoiser.slot == "unet"
    assert opened.denoiser.family == "StableDiffusionPipeline"
    assert opened.denoiser.stored_as == "F32"
    assert opened.denoiser.ran is not None
    assert opened.denoiser.ran.library.startswith("diffusers ")
    assert opened.resolution == 8
    # Every tensor a change names is one of the denoiser's own files.
    assert opened.denoiser.held == {name for name, _ in opened.denoiser.model.named_parameters()}
    assert not any(part.requires_grad for part in opened.denoiser.model.parameters())


def test_lora_sits_on_the_attention_of_every_block(opened: ImageOpened) -> None:
    places = training.places_of(opened)
    leaves = {place.path.rsplit(".", 1)[-1] for place in places}
    assert leaves == {"to_q", "to_k", "to_v", "0"}
    # Four blocks of attention (one down, one in the middle, two up), each a self- and a
    # cross-attention of four projections.
    assert len(places) == 4 * 2 * 4
    assert all(place.weight in (opened.denoiser.held or ()) for place in places)


def test_the_pictures_and_their_captions_are_found_from_the_file(tmp_path: Path) -> None:
    described = pictures_data.read_pictures(
        write_pictures(tmp_path / "a.parquet", 9), FILE, None, None
    )
    plain = pictures_data.read_pictures(
        write_pictures(tmp_path / "b.parquet", 9, described=False), FILE, None, None
    )
    for found in (described, plain):
        assert (found.image, found.caption) == ("image", "text")
        assert len(found.images) == 9
    assert described.captions[1] == "a blue square"
    picture = pictures_data.decoded(described.images[0], 8)
    assert tuple(picture.shape) == (3, 8, 8)
    assert float(picture.min()) >= -1.0
    assert float(picture.max()) <= 1.0


def test_a_file_with_no_pictures_or_no_captions_is_refused(tmp_path: Path) -> None:
    import pyarrow  # noqa: PLC0415
    import pyarrow.parquet  # noqa: PLC0415

    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    texts = tmp_path / "texts.parquet"
    writer.write_table(arrow.Table.from_pylist([{"text": "a"}]), texts)
    with pytest.raises(Refused, match="no column of pictures"):
        pictures_data.read_pictures(texts, FILE, None, None)
    numbers = tmp_path / "numbers.parquet"
    writer.write_table(
        arrow.Table.from_pylist([{"image": {"bytes": b"x", "path": "x"}, "n": 1}]), numbers
    )
    with pytest.raises(Refused, match="no column of captions"):
        pictures_data.read_pictures(numbers, FILE, None, None)
    with pytest.raises(Refused, match=r"\.parquet file only"):
        pictures_data.read_pictures(texts, "data/train.jsonl", None, None)


def test_a_picture_too_large_is_refused_before_it_is_decoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = io.BytesIO()
    Image.new("RGB", (40, 40)).save(written, format="PNG")
    monkeypatch.setattr(pictures_data, "MOST_PIXELS", 1000)
    with pytest.raises(Refused, match="larger than this version reads"):
        pictures_data.decoded(written.getvalue(), 8)
    with pytest.raises(Refused, match="cannot be read"):
        pictures_data.decoded(b"not a picture", 8)


def test_training_lowers_the_loss_on_the_held_back_pictures(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    _train, held_back = training.split(pictures)
    before = training.held_back_loss(opened, pictures, held_back, quiet())
    # The same noise every time: measured twice, it is the same number.
    assert training.held_back_loss(opened, pictures, held_back, quiet()) == before
    stepped = trained(opened, image_model, pictures, 30)
    assert len(stepped.losses) == 30
    places = training.places_of(opened)
    from lobotoroboto_engine.language.training import adapted, adapter_of  # noqa: PLC0415

    adapter = adapter_of(image_model.store, stepped.adapter, places, 4)
    with adapted(opened.denoiser, places, adapter, 4, alpha=4):
        after = training.held_back_loss(opened, pictures, held_back, quiet())
    assert after < before
    # The open model ends as it began.
    assert training.held_back_loss(opened, pictures, held_back, quiet()) == before


def test_ten_steps_at_once_are_five_and_five(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    once = trained(opened, image_model, pictures, 10)
    half = trained(opened, image_model, pictures, 5)
    twice = trained(
        opened, image_model, pictures, 5, Start(half.step, half.adapter, half.optimizer)
    )
    assert (twice.step, twice.adapter, twice.optimizer) == (10, once.adapter, once.optimizer)
    assert half.losses + twice.losses == once.losses


def test_a_finished_training_is_merged_and_draws_three_pictures_before_and_after(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    stepped = trained(opened, image_model, pictures, 30)
    ended = training.finish(
        opened,
        image_model.store,
        pictures,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    held = ended.held_back
    assert held["merged"] is not None
    assert held["with"] is not None
    assert held["without"] is not None
    assert held["with"] < held["without"]
    assert ended.findings == ()
    assert ended.rows == {"trained": 21, "held_back": 3}
    assert ended.kind == "image"
    # One tensor for each projection, every one of them the denoiser's own.
    assert {each.name for each in ended.staged} == {
        place.weight for place in training.places_of(opened)
    }
    assert len(ended.pictures) == 3
    for pictured in ended.pictures:
        for made in (pictured.before, pictured.after):
            picture = Image.open(io.BytesIO(base64.b64decode(made)))
            assert picture.format == "JPEG"
            assert picture.size == (8, 8)
    # Made again, from the same seed, the pictures are the same.
    again = training.finish(
        opened,
        image_model.store,
        pictures,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    assert again.pictures == ended.pictures
    assert again.staged == ended.staged


def test_a_picture_the_models_safety_checker_blacked_out_is_withheld() -> None:
    black = Image.new("RGB", (8, 8))

    def pipeline(caption: str, **_settings: Any) -> SimpleNamespace:
        return SimpleNamespace(images=[black], nsfw_content_detected=[caption == "flagged"])

    def unchecked(_caption: str, **_settings: Any) -> SimpleNamespace:
        return SimpleNamespace(images=[black], nsfw_content_detected=None)

    opened: Any = SimpleNamespace(resolution=8, pipeline=pipeline)
    made = training.drawn(opened, ["flagged", "fine"])
    assert made[0] == ""
    assert Image.open(io.BytesIO(base64.b64decode(made[1]))).format == "JPEG"
    # A pipeline with no safety checker says nothing, and every picture is kept.
    opened = SimpleNamespace(resolution=8, pipeline=unchecked)
    assert all(training.drawn(opened, ["flagged"]))


def test_the_merged_model_is_what_is_measured_and_opens_again_with_it(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    stepped = trained(opened, image_model, pictures, 20)
    ended = training.finish(
        opened,
        image_model.store,
        pictures,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    overlays = [Overlay(each.name, each.after) for each in ended.staged]
    _train, held_back = training.split(pictures)
    with staged_over(opened.denoiser, image_model.store, overlays):
        staged = training.held_back_loss(opened, pictures, held_back, quiet())
    reopened = open_image_model(
        image_model.store,
        image_model.repo,
        image_model.revision,
        image_model.files,
        overlays=overlays,
    )
    assert training.held_back_loss(reopened, pictures, held_back, quiet()) == staged
    assert staged == ended.held_back["merged"]


def test_it_is_posted_with_every_other_file_as_it_was_and_the_way_back_is_exact(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures, tmp_path: Path
) -> None:
    stepped = trained(opened, image_model, pictures, 10)
    ended = training.finish(
        opened,
        image_model.store,
        pictures,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    overlays = [Overlay(each.name, each.after) for each in ended.staged]
    built = tmp_path / "built"
    written = posting.build(
        image_model.store,
        repo=image_model.repo,
        revision=image_model.revision,
        files=image_model.files,
        overlays=overlays,
        into=built,
        telling=quiet(),
    )
    assert sorted(written) == sorted(record.path for record in image_model.files)
    changed = "unet/diffusion_pytorch_model.safetensors"
    for record in image_model.files:
        same = sha256_of(built / record.path) == record.sha256
        assert same == (record.path != changed), record.path
    # In the changed file, each staged tensor is the kept one, and every other is as it was.
    import safetensors.torch  # noqa: PLC0415

    load_file: Any = getattr(safetensors.torch, "load_file")  # noqa: B009

    was = load_file(image_model.folder / changed)
    now = load_file(built / changed)
    staged = {each.name: each.after for each in ended.staged}
    assert set(was) == set(now)
    for name in was:
        if name in staged:
            assert tensors.sha256_of_tensor(now[name]) == staged[name]
        else:
            assert torch.equal(now[name], was[name]), name
    # The way back: the model as it was is its own files, byte for byte.
    back = tmp_path / "back"
    posting.build(
        image_model.store,
        repo=image_model.repo,
        revision=image_model.revision,
        files=image_model.files,
        overlays=[],
        into=back,
        telling=quiet(),
    )
    for record in image_model.files:
        assert sha256_of(back / record.path) == record.sha256


def test_a_tensor_is_named_in_the_denoisers_files_only(image_model: Tiny) -> None:
    # The autoencoder and the UNet both have `conv_in.weight`: a change names the UNet's.
    found = tensors.original(image_model.folder, image_model.files, "conv_in.weight")
    import safetensors.torch  # noqa: PLC0415

    load_file: Any = getattr(safetensors.torch, "load_file")  # noqa: B009

    unet = load_file(image_model.folder / "unet/diffusion_pytorch_model.safetensors")
    assert torch.equal(found, unet["conv_in.weight"])
    with pytest.raises(Refused, match="no tensor named"):
        tensors.original(
            image_model.folder, image_model.files, "text_model.final_layer_norm.weight"
        )


def test_an_image_model_of_another_kind_of_noise_is_not_trained(
    opened: ImageOpened, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A schedule that predicts the sample itself is neither of the two the examples teach.
    monkeypatch.setitem(opened.pipeline.scheduler.config, "prediction_type", "sample")
    with pytest.raises(Refused) as refused:
        training.refuse_untrainable(opened)
    assert refused.value.reason == training.NO_SCHEDULE


def test_a_pipeline_that_reads_its_denoisers_answer_otherwise_is_not_trained(
    opened: ImageOpened, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As though its pipeline turned the answer round before its scheduler read it.
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler  # noqa: PLC0415

    own: Any = getattr(DDPMScheduler, "step")  # noqa: B009  (the library's own types)

    def turned(self: Any, model_output: Any, *args: Any, **kwargs: Any) -> Any:
        return own(self, -model_output, *args, **kwargs)

    monkeypatch.setattr(DDPMScheduler, "step", turned)
    with pytest.raises(Refused, match="one step of it ends elsewhere"):
        training.refuse_untrainable(opened)


def test_a_pipeline_that_hands_its_denoiser_other_latents_is_not_trained(
    opened: ImageOpened,
    image_model: Tiny,
    pictures: pictures_data.Pictures,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As though its pipeline scaled the latents it was given before its denoiser read them.
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler  # noqa: PLC0415

    def scaled(_self: Any, sample: Any, *_args: Any, **_kwargs: Any) -> Any:
        return sample * 2

    monkeypatch.setattr(DDPMScheduler, "scale_model_input", scaled)
    with pytest.raises(Refused, match="not handed the latents it was given"):
        trained(opened, image_model, pictures, 1)


def test_only_the_parts_files_in_safetensors_are_fetched() -> None:
    listing = [
        hub.Listed(path, 1, None, "0" * 40)
        for path in (
            "model_index.json",
            "README.md",
            "v1-5.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "unet/diffusion_pytorch_model.bin",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
            "scheduler/scheduler_config.json",
            "scheduler/.ipynb_checkpoints/scheduler_config-checkpoint.json",
        )
    ]
    index = pipelines.read_index(
        {
            "_class_name": "StableDiffusionPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "scheduler": ["diffusers", "PNDMScheduler"],
            "safety_checker": [None, None],
        }
    )
    assert [file.path for file in pipelines.wanted(listing, index)] == [
        "model_index.json",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "tokenizer/merges.txt",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "scheduler/scheduler_config.json",
    ]
    only_bin = [file for file in listing if file.path != "unet/diffusion_pytorch_model.safetensors"]
    only_bin = [file for file in only_bin if "fp16" not in file.path]
    with pytest.raises(Refused, match="unet is not in safetensors"):
        pipelines.wanted(only_bin, index)
    # A part kept only in a variant of copy in safetensors (`.fp16`, as many SDXL copies keep
    # their text encoders) is fetched in that copy, and every other part in its plain one.
    variant = [file for file in listing if file.path != "text_encoder/model.safetensors"]
    variant.append(hub.Listed("text_encoder/model.fp16.safetensors", 1, None, "0" * 40))
    fetched = [file.path for file in pipelines.wanted(variant, index)]
    assert "text_encoder/model.fp16.safetensors" in fetched
    assert "unet/diffusion_pytorch_model.safetensors" in fetched
    assert "unet/diffusion_pytorch_model.fp16.safetensors" not in fetched
    assert pipelines.variant_of(pipelines.wanted(variant, index)) == "fp16"
    assert pipelines.variant_of(pipelines.wanted(listing, index)) is None
    # Two parts in copies of two kinds are not opened.
    two = [file for file in variant if file.path != "vae/diffusion_pytorch_model.safetensors"]
    two.append(hub.Listed("vae/diffusion_pytorch_model.bf16.safetensors", 1, None, "0" * 40))
    with pytest.raises(Refused, match="copies of different kinds"):
        pipelines.wanted(two, index)


def test_an_image_model_whose_part_is_kept_in_a_variant_opens_and_trains(
    image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    folder = image_model.folder
    (folder / "text_encoder/model.safetensors").rename(
        folder / "text_encoder/model.fp16.safetensors"
    )
    from conftest import records_of  # noqa: PLC0415

    files = records_of(folder)
    opened = open_image_model(image_model.store, image_model.repo, image_model.revision, files)
    stepped = trained(opened, image_model, pictures, 2)
    assert len(stepped.losses) == 2


def test_a_part_of_the_models_own_code_is_refused() -> None:
    with pytest.raises(Refused, match="code of its own for its unet"):
        pipelines.read_index(
            {"_class_name": "X", "unet": ["my_models.unet", "Mine"], "vae": ["diffusers", "A"]}
        )


def test_a_language_models_tensors_are_named_as_before(tiny: Tiny) -> None:
    records = pipelines.addressed(tiny.folder, tiny.files)
    assert [record.path for record in records] == [
        record.path for record in tiny.files if record.path.endswith(".safetensors")
    ]
    assert isinstance(records[0], FileRecord)


def test_an_image_model_is_looked_at_and_fetched_by_its_parts(
    image_model: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = image_model.folder
    siblings = [
        SimpleNamespace(
            rfilename=record.path,
            size=record.size,
            lfs=None,
            blob_id=hub.git_blob_of(folder / record.path),
        )
        for record in image_model.files
    ]
    # Files a repository of an image model also holds, which are never fetched.
    siblings += [
        SimpleNamespace(rfilename=path, size=3, lfs=None, blob_id="0" * 40)
        for path in ("unet/diffusion_pytorch_model.bin", "README.md")
    ]
    info = SimpleNamespace(
        sha=image_model.revision,
        siblings=siblings,
        gated=False,
        card_data={"license": "creativeml-openrail-m"},
        safetensors=None,
    )

    class Api:
        def model_info(self, *_args: object, **_kwargs: object) -> object:
            return info

    monkeypatch.setattr(hub, "HfApi", Api)
    seen = hub.look(image_model.repo, image_model.store, image_model.revision)
    assert seen.why_not is None
    assert seen.kind == "image"
    assert seen.family == "StableDiffusionPipeline"
    assert seen.license == "creativeml-openrail-m"
    assert {file.path for file in seen.files} == {record.path for record in image_model.files}
    assert set(hub.fetch(seen, image_model.store, here_only=True)) == set(image_model.files)
    info.gated = "manual"
    assert hub.look(image_model.repo, image_model.store).why_not == hub.GATED_OR_PRIVATE


def test_a_mounted_image_model_opens_trains_and_is_posted_through_its_view(
    image_model: Tiny, pictures: pictures_data.Pictures, tmp_path: Path
) -> None:
    import shutil  # noqa: PLC0415

    # A job mounts the whole repository, which holds more than the records name.
    mount = tmp_path / "mount"
    shutil.copytree(image_model.folder, mount)
    (mount / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"another copy")
    (mount / "README.md").write_text("a card")
    store = LocalStore(tmp_path / "job-store", {(image_model.repo, image_model.revision): mount})
    opened = open_image_model(store, image_model.repo, image_model.revision, image_model.files)
    stepped = training.steps(
        opened,
        store,
        pictures,
        rank=4,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=5,
        telling=quiet(),
    )
    ended = training.finish(
        opened, store, pictures, rank=4, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    overlays = [Overlay(each.name, each.after) for each in ended.staged]
    built = tmp_path / "built"
    written = posting.build(
        store,
        repo=image_model.repo,
        revision=image_model.revision,
        files=image_model.files,
        overlays=overlays,
        into=built,
        telling=quiet(),
    )
    assert sorted(written) == sorted(record.path for record in image_model.files)
    assert not (built / "README.md").exists()
    changed = [
        record.path
        for record in image_model.files
        if sha256_of(built / record.path) != record.sha256
    ]
    assert changed == ["unet/diffusion_pytorch_model.safetensors"]
    found = tensors.original(mount, image_model.files, ended.staged[0].name)
    assert tuple(found.shape) == tuple(ended.staged[0].shape)


def test_an_adapter_kept_beside_an_image_model_is_one_peft_reads_onto_its_unet(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    from peft import PeftModel  # noqa: PLC0415  (only to prove the folder is PEFT's own)

    stepped = trained(opened, image_model, pictures, 10)
    ended = training.finish(
        opened,
        image_model.store,
        pictures,
        rank=4,
        adapter=stepped.adapter,
        merge=False,
        telling=quiet(),
    )
    assert ended.staged == ()
    assert ended.held_back["merged"] is None
    folder = image_model.store.peft(stepped.adapter)
    # The same input through the open model with the engine's adapter, and through a fresh
    # copy of its UNet with PEFT's reading of the folder, gives the same prediction.
    places = training.places_of(opened)
    from lobotoroboto_engine.language.training import adapted, adapter_of  # noqa: PLC0415

    unet: Any = opened.denoiser.model
    torch.manual_seed(0)
    noisy = torch.randn(1, 4, 8, 8)
    words = torch.randn(1, 16, 8)
    step = torch.tensor([10])
    adapter = adapter_of(image_model.store, stepped.adapter, places, 4)
    with torch.no_grad(), adapted(opened.denoiser, places, adapter, 4, alpha=4):
        ours = unet(noisy, step, words, return_dict=False)[0]
    kind: Any = unet.__class__
    copy: Any = kind.from_config(unet.config)
    copy.load_state_dict(unet.state_dict())
    peft_model: Any = PeftModel.from_pretrained(copy, str(folder))
    with torch.no_grad():
        theirs = peft_model(noisy, step, words, return_dict=False)[0]
    assert torch.allclose(ours, theirs, atol=1e-6)
    with torch.no_grad():
        plain = unet(noisy, step, words, return_dict=False)[0]
    assert not torch.allclose(plain, ours)


def test_a_model_that_predicts_the_velocity_is_taught_against_it(
    opened: ImageOpened, image_model: Tiny, pictures: pictures_data.Pictures
) -> None:
    # As Stable Diffusion 2 at 768 pixels is: its scheduler says `v_prediction`.
    opened.pipeline.scheduler.register_to_config(prediction_type="v_prediction")
    _train, held_back = training.split(pictures)
    before = training.held_back_loss(opened, pictures, held_back, quiet())
    stepped = trained(opened, image_model, pictures, 30)
    places = training.places_of(opened)
    from lobotoroboto_engine.language.training import adapted, adapter_of  # noqa: PLC0415

    adapter = adapter_of(image_model.store, stepped.adapter, places, 4)
    with adapted(opened.denoiser, places, adapter, 4, alpha=4):
        after = training.held_back_loss(opened, pictures, held_back, quiet())
    assert after < before
    # What it is measured against is the velocity, not the noise.
    opened.pipeline.scheduler.register_to_config(prediction_type="epsilon")
    assert training.held_back_loss(opened, pictures, held_back, quiet()) != before


def test_a_kind_of_image_model_that_is_not_trained_is_not_opened() -> None:
    base = {
        "_class_name": "StableDiffusionPipeline",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "scheduler": ["diffusers", "PNDMScheduler"],
    }
    assert pipelines.not_trained(pipelines.read_index(base)) is None
    # Two text encoders (SDXL) and a transformer of flow matching (SD3) are trained.
    sdxl = {**base, "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"]}
    assert pipelines.not_trained(pipelines.read_index(sdxl)) is None
    flow = {
        "_class_name": "StableDiffusion3Pipeline",
        "transformer": ["diffusers", "SD3Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    assert pipelines.not_trained(pipelines.read_index(flow)) is None
    # One that works on the pixels themselves, with no autoencoder (as DeepFloyd IF does),
    # or reads no words (as a decoder of picture embeddings does), is not.
    pixels = {key: value for key, value in base.items() if key != "vae"}
    assert pipelines.not_trained(pipelines.read_index(pixels)) == pipelines.TRAINS_ONLY
    no_words = {
        key: value for key, value in base.items() if key not in ("text_encoder", "tokenizer")
    }
    assert pipelines.not_trained(pipelines.read_index(no_words)) == pipelines.TRAINS_ONLY


def test_an_image_model_whose_denoiser_is_stored_quantized_is_refused(image_model: Tiny) -> None:
    import json  # noqa: PLC0415

    from conftest import records_of  # noqa: PLC0415

    path = image_model.folder / "unet/config.json"
    said = json.loads(path.read_text(encoding="utf-8"))
    said["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    path.write_text(json.dumps(said), encoding="utf-8")
    files = records_of(image_model.folder)
    with pytest.raises(Refused) as refused:
        open_image_model(image_model.store, image_model.repo, image_model.revision, files)
    assert refused.value.reason == pipelines.QUANTIZED.format(part="unet", method="bitsandbytes")


def test_a_pipeline_that_reads_words_through_a_processor_is_judged_once_open() -> None:
    # As Qwen-Image 2.1 is: a processor of words in the place of a tokenizer.
    said = {
        "_class_name": "SomePipeline",
        "transformer": ["diffusers", "SomeTransformer"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "SomeModel"],
        "processor": ["transformers", "SomeProcessor"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    assert pipelines.not_trained(pipelines.read_index(said)) is None


# Code of a model's own, written here: a UNet and a pipeline that are diffusers' own under
# other names, as a model that ships its own classes keeps them.
_OWN_UNET = """from diffusers import UNet2DConditionModel


class MyUNet(UNet2DConditionModel):
    pass
"""
_OWN_PIPELINE = """from diffusers import StableDiffusionPipeline


class MyPipeline(StableDiffusionPipeline):
    pass
"""


def _of_its_own_code(image_model: Tiny, *, pipeline: bool = True, unet: bool = True) -> None:
    import json  # noqa: PLC0415

    folder = image_model.folder
    said = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    said["unet"] = ["my_unet", "MyUNet"]
    said["_class_name"] = ["my_pipeline", "MyPipeline"]
    (folder / "model_index.json").write_text(json.dumps(said), encoding="utf-8")
    if unet:
        (folder / "unet/my_unet.py").write_text(_OWN_UNET, encoding="utf-8")
    if pipeline:
        (folder / "my_pipeline.py").write_text(_OWN_PIPELINE, encoding="utf-8")


def test_an_image_model_that_only_its_own_code_opens_runs_it_as_published(
    image_model: Tiny, pictures: pictures_data.Pictures, tmp_path: Path
) -> None:
    from conftest import records_of  # noqa: PLC0415

    _of_its_own_code(image_model)
    files = records_of(image_model.folder)
    listing = [hub.Listed(record.path, record.size, None, "0" * 40) for record in files]
    listing.append(hub.Listed("README.md", 1, None, "0" * 40))
    index = pipelines.index_of(image_model.folder)
    assert index.code == "my_pipeline"
    assert index.own_code() == ("my_pipeline.py", "unet/my_unet.py")
    fetched = {file.path for file in pipelines.wanted(listing, index)}
    assert {"my_pipeline.py", "unet/my_unet.py"} <= fetched
    assert "README.md" not in fetched
    opened = open_image_model(image_model.store, image_model.repo, image_model.revision, files)
    assert type(opened.pipeline).__name__ == "MyPipeline"
    assert type(opened.denoiser.model).__name__ == "MyUNet"
    stepped = trained(opened, image_model, pictures, 2)
    assert len(stepped.losses) == 2
    # Posted, its code goes with it, byte for byte.
    built = tmp_path / "built"
    posting.build(
        image_model.store,
        repo=image_model.repo,
        revision=image_model.revision,
        files=files,
        overlays=[],
        into=built,
        telling=quiet(),
    )
    for path in ("my_pipeline.py", "unet/my_unet.py"):
        assert (built / path).read_bytes() == (image_model.folder / path).read_bytes()


def test_an_image_model_whose_own_code_is_not_among_its_files_is_refused(
    image_model: Tiny,
) -> None:
    from conftest import records_of  # noqa: PLC0415

    _of_its_own_code(image_model, unet=False)
    files = records_of(image_model.folder)
    with pytest.raises(Refused) as refused:
        open_image_model(image_model.store, image_model.repo, image_model.revision, files)
    assert refused.value.reason == pipelines.OWN_CODE.format(part="unet")


def test_a_pipeline_that_is_not_diffusers_own_and_names_no_code_is_refused(
    image_model: Tiny,
) -> None:
    import json  # noqa: PLC0415

    from conftest import records_of  # noqa: PLC0415

    path = image_model.folder / "model_index.json"
    said = json.loads(path.read_text(encoding="utf-8"))
    said["_class_name"] = "SomeoneElsesPipeline"
    path.write_text(json.dumps(said), encoding="utf-8")
    files = records_of(image_model.folder)
    with pytest.raises(Refused) as refused:
        open_image_model(image_model.store, image_model.repo, image_model.revision, files)
    assert refused.value.reason == pipelines.NOT_DIFFUSERS.format(kind="SomeoneElsesPipeline")


def test_an_autoencoder_that_reads_no_single_picture_is_refused_in_a_sentence(
    opened: ImageOpened, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As one made for the frames of a video is, which asks for five dimensions.
    def frames_only(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("expected 5 dimensions")

    monkeypatch.setattr(opened.pipeline.vae, "encode", frames_only)
    with pytest.raises(Refused, match="does not read a picture as one"):
        training.refuse_untrainable(opened)
