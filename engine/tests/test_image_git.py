"""git's verbs that leave the computer or come into it, on an image model, with a made-up
Hub: a push (posting) and a pull request send its changed denoiser's files and leave every
other file byte for byte, and a pull reads the tensors of its denoiser alone, part by part,
never across its parts (the autoencoder and the UNet both have a `conv_in.weight`). Every
kind of image model diffusers trains is pushed and sent; the pull is on Stable Diffusion 1,
whose names collide across its parts."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import safetensors
import safetensors.torch
import torch
from conftest import Tiny
from test_posting import TO as POSTED_TO
from test_posting import MadeUpHub
from test_pull_request import ENTRY, HEAD, MadeUpPullRequestHub
from test_pull_request import TO as REQUESTED_TO

from lobotoroboto_engine import posting, pulling
from lobotoroboto_engine.hub import git_blob_of
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.posting import MARK
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, sha256_of
from lobotoroboto_engine.work import Telling

NEWER = "9" * 40
UNET = "unet/diffusion_pytorch_model.safetensors"
VAE = "vae/diffusion_pytorch_model.safetensors"
_open = cast(Any, safetensors).safe_open
_save = cast(Any, safetensors.torch).save_file
_load = cast(Any, safetensors.torch.load)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def denoiser_file(model: Tiny) -> FileRecord:
    index = pipelines.index_of(model.folder)
    return pipelines.weight_files(model.files, index)[0]


def a_change(model: Tiny) -> tuple[str, str, torch.Tensor]:
    """One tensor of the denoiser's, made something else and kept: its name, its
    fingerprint and its numbers."""
    record = denoiser_file(model)
    with _open(model.folder / record.path, framework="pt") as reader:
        name = next(k for k in reader.keys() if k.endswith(".weight"))  # noqa: SIM118
    own = tensors.original(model.folder, model.files, name)
    made = (own.float() + 0.5).to(own.dtype)
    return name, tensors.keep(model.store, made), made


def test_a_push_sends_the_changed_denoiser_and_every_other_file_as_it_was(
    image_kind: Tiny,
) -> None:
    name, kept, made = a_change(image_kind)
    hub = MadeUpHub()
    posting.post(
        image_kind.store,
        repo=image_kind.repo,
        revision=image_kind.revision,
        files=image_kind.files,
        overlays=[Overlay(name, kept)],
        to=POSTED_TO,
        license_name="apache-2.0",
        body="# The record\n",
        hub=hub,
        telling=quiet(),
    )
    sent = hub.uploads[-1]
    assert set(sent) == {record.path for record in image_kind.files} | {"README.md", MARK}
    changed = denoiser_file(image_kind).path
    for record in image_kind.files:
        if record.path != changed:
            assert sent[record.path] == (image_kind.folder / record.path).read_bytes()
    after = cast(dict[str, torch.Tensor], _load(sent[changed]))
    before = cast(dict[str, torch.Tensor], _load((image_kind.folder / changed).read_bytes()))
    assert set(after) == set(before)
    for tensor, numbers in before.items():
        assert torch.equal(after[tensor], made if tensor == name else numbers), tensor


def test_a_pull_request_sends_the_changed_denoisers_file_alone(image_kind: Tiny) -> None:
    name, kept, made = a_change(image_kind)
    hub = MadeUpPullRequestHub(image_kind)
    posting.open_pull_request(
        image_kind.store,
        repo=image_kind.repo,
        revision=image_kind.revision,
        files=image_kind.files,
        overlays=[Overlay(name, kept)],
        to=REQUESTED_TO,
        title="pictures: 1 commit",
        description="# The log\n",
        log={ENTRY: "# Commit\n"},
        log_at=HEAD,
        read_by_all=False,
        hub=hub,
        telling=quiet(),
    )
    [sent] = hub.sent
    changed = denoiser_file(image_kind).path
    assert set(sent["files"]) == {changed, ENTRY}
    after = cast(dict[str, torch.Tensor], _load(sent["files"][changed]))
    assert torch.equal(after[name], made)


# ---------------------------------------------------------------------------------------
# Pull


def newer(model: Tiny, tmp: Path, changes: dict[str, dict[str, torch.Tensor]]) -> Path:
    """The newer revision as another person's merged work leaves it: some tensors of some of
    its files changed."""
    folder = tmp / "newer"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(model.folder, folder)
    for path, changed in changes.items():
        with _open(model.folder / path, framework="pt") as reader:
            named = {k: reader.get_tensor(k) for k in reader.keys()}  # noqa: SIM118
            metadata = reader.metadata()
        named.update(changed)
        (folder / path).unlink()
        _save(named, folder / path, metadata=metadata)
    return folder


def compared(
    model: Tiny, folder: Path, overlays: list[Overlay], to: str = NEWER
) -> pulling.PullCompared:
    def fetch(path: str, into: Path) -> None:
        goes = into / path
        goes.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / path, goes)

    listed = tuple(
        pulling.Listed(
            each.path,
            (folder / each.path).stat().st_size,
            sha256_of(folder / each.path) if each.path.endswith(".safetensors") else None,
            git_blob_of(folder / each.path),
        )
        for each in model.files
    )
    return pulling.compare(
        model.store,
        repo=model.repo,
        revision=model.revision,
        files=model.files,
        overlays=overlays,
        to_revision=to,
        to_files=listed,
        fetch=fetch,
        telling=quiet(),
    )


def own(model: Tiny, path: str, name: str) -> torch.Tensor:
    with _open(model.folder / path, framework="pt") as reader:
        return cast(torch.Tensor, reader.get_tensor(name))


def test_a_pull_reads_the_denoisers_tensors_alone(image_model: Tiny, tmp_path: Path) -> None:
    # Theirs changed the UNet's `conv_in.weight`; the autoencoder's of that name is as it was.
    theirs = own(image_model, UNET, "conv_in.weight") + 0.25
    mine_name = "conv_out.weight"
    mine = tensors.keep(image_model.store, own(image_model, UNET, mine_name) + 0.5)
    folder = newer(image_model, tmp_path, {UNET: {"conv_in.weight": theirs}})
    done = compared(image_model, folder, [Overlay(mine_name, mine)])
    assert [each.name for each in done.coming] == ["conv_in.weight"]
    assert torch.equal(tensors.fetch(image_model.store, done.coming[0].after), theirs)
    assert done.kept == (mine_name,)
    assert done.collisions == ()
    assert done.stored


def test_a_pull_where_another_part_changed_is_refused_in_a_sentence(
    image_model: Tiny, tmp_path: Path
) -> None:
    changed = own(image_model, VAE, "encoder.conv_in.weight") + 0.25
    folder = newer(image_model, tmp_path, {VAE: {"encoder.conv_in.weight": changed}})
    with pytest.raises(Refused) as refused:
        compared(image_model, folder, [])
    assert "the weights of its vae" in refused.value.reason
    assert "denoiser alone" in refused.value.reason


def test_a_part_whose_settings_changed_only_in_the_librarys_version_comes_along(
    image_model: Tiny, tmp_path: Path
) -> None:
    def bumped(path: str) -> str:
        said = json.loads((image_model.folder / path).read_text(encoding="utf-8"))
        said["_diffusers_version"] = "9.9.9"
        return json.dumps(said)

    theirs = own(image_model, UNET, "conv_in.weight") + 0.25
    folder = newer(image_model, tmp_path, {UNET: {"conv_in.weight": theirs}})
    (folder / "unet/config.json").write_text(bumped("unet/config.json"), encoding="utf-8")
    (folder / "model_index.json").write_text(bumped("model_index.json"), encoding="utf-8")
    done = compared(image_model, folder, [])
    assert [each.name for each in done.coming] == ["conv_in.weight"]
    # A changed schedule of noise is what the model is measured with: refused.
    said = json.loads((image_model.folder / "scheduler/scheduler_config.json").read_text())
    said["beta_end"] = 0.03
    folder = newer(image_model, tmp_path / "again", {UNET: {"conv_in.weight": theirs}})
    (folder / "scheduler/scheduler_config.json").write_text(json.dumps(said), encoding="utf-8")
    with pytest.raises(Refused, match="schedule of noise"):
        compared(image_model, folder, [], "8" * 40)
