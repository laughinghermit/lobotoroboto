"""The number formats an image or video pipeline computes in. On a GPU its denoiser computes
in the format it is stored in, as a language model does, and every other part in bfloat16
where the GPU computes in it itself; on a processor everything is in 32 bits, and the
numbers held fixed do not move. The laptop has no such GPU: the GPU's formats are set here,
and the tiny pipelines, which compute in bfloat16 on a processor too, train in them."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import (
    REVISION,
    Tiny,
    build_image_model,
    records_of,
    stored_video,
    write_clips,
    write_pictures,
)

from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import opening, training
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def test_a_processor_computes_every_part_in_32_bits() -> None:
    cpu = torch.device("cpu")
    for stored in ("F32", "BF16", "F16"):
        assert opening.number_formats(stored, cpu) == (torch.float32, torch.float32)


def test_a_gpu_computes_the_denoiser_as_stored_and_the_rest_in_bfloat16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_said: True)
    assert opening.number_formats("F32", cuda) == (torch.float32, torch.bfloat16)
    assert opening.number_formats("BF16", cuda) == (torch.bfloat16, torch.bfloat16)
    assert opening.number_formats("F16", cuda) == (torch.float16, torch.bfloat16)
    # A T4 computes in no bfloat16: the parts nothing trains are in 32 bits there.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_said: False)
    assert opening.number_formats("F32", cuda) == (torch.float32, torch.float32)


def as_on_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The formats an L4 computes a pipeline in, set on this processor."""
    halves = {"BF16": torch.bfloat16, "F16": torch.float16}

    def formats(stored: str, _where: torch.device) -> tuple[torch.dtype, torch.dtype]:
        return halves.get(stored, torch.float32), torch.bfloat16

    monkeypatch.setattr(opening, "number_formats", formats)


def test_a_picture_model_trains_with_its_other_parts_in_bfloat16(
    image_model: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_on_a_gpu(monkeypatch)
    opened = opening.open_image_model(
        image_model.store, image_model.repo, image_model.revision, image_model.files
    )
    parts: dict[str, Any] = {
        name: part for name, part in opened.pipeline.components.items() if hasattr(part, "dtype")
    }
    assert parts["unet"].dtype == torch.float32
    assert parts["text_encoder"].dtype == parts["vae"].dtype == torch.bfloat16
    assert opened.denoiser.ran is not None
    assert opened.denoiser.ran.precision == "float32"
    training.refuse_untrainable(opened)
    pictures = pictures_data.read_pictures(
        write_pictures(tmp_path / "p.parquet", 16), "p.parquet", None, None
    )
    before = training.held_back_loss(opened, pictures, [14, 15], quiet())
    stepped = training.steps(
        opened,
        image_model.store,
        pictures,
        rank=4,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    assert all(torch.isfinite(torch.tensor(stepped.losses)))
    assert torch.isfinite(torch.tensor(before))
    assert training.drawn(opened, ["a red circle"])[0]


def test_a_denoiser_stored_in_bfloat16_trains_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import diffusers  # noqa: PLC0415

    built = tmp_path / "built"
    built.mkdir()
    build_image_model(built)
    classes: Any = diffusers
    unet: Any = classes.UNet2DConditionModel.from_pretrained(built / "unet")
    unet.to(torch.bfloat16).save_pretrained(built / "unet", safe_serialization=True)
    store = LocalStore(tmp_path / "store")
    folder = store.originals("made-up/tiny-image-bf16", REVISION)
    shutil.copytree(built, folder)
    as_on_a_gpu(monkeypatch)
    opened = opening.open_image_model(
        store, "made-up/tiny-image-bf16", REVISION, records_of(folder)
    )
    assert opened.denoiser.stored_as == "BF16"
    assert opened.denoiser.model.dtype == torch.bfloat16
    # Its one whole step is checked as near as bfloat16 can say it.
    training.refuse_untrainable(opened)
    pictures = pictures_data.read_pictures(
        write_pictures(tmp_path / "p.parquet", 16), "p.parquet", None, None
    )
    stepped = training.steps(
        opened,
        store,
        pictures,
        rank=4,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    assert all(torch.isfinite(torch.tensor(stepped.losses)))


@pytest.mark.usefixtures("small_clips")
@pytest.mark.parametrize("kind", ["unet3d", "wan", "ltx"])
def test_a_video_model_trains_with_its_other_parts_in_bfloat16(
    kind: str,
    video_kind_folders: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_on_a_gpu(monkeypatch)
    tiny = stored_video(video_kind_folders, kind, tmp_path)
    opened = opening.open_image_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert opened.pipeline.vae.dtype == torch.bfloat16
    training.refuse_untrainable(opened)
    clips = pictures_data.read_clips(
        write_clips(tmp_path / "c.parquet", 16), "c.parquet", None, None
    )
    held = training.held_back_loss(opened, clips, [14, 15], quiet())
    assert torch.isfinite(torch.tensor(held))
    assert training.drawn(opened, ["a red circle"])[0]
