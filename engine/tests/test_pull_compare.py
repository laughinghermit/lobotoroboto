"""A pull that brings in what others merged: the newer revision read tensor by tensor.

Held on the tiny llama and on every other family the tests build (`other`), so that nothing
in it rests on how one family names its tensors.
"""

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

from lobotoroboto_engine import posting, pulling
from lobotoroboto_engine.hub import git_blob_of
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, sha256_of
from lobotoroboto_engine.work import Telling

NEWER = "c" * 40
_open = cast(Any, safetensors).safe_open
_save = cast(Any, safetensors.torch).save_file


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def weights_of(model: Tiny) -> FileRecord:
    return next(each for each in model.files if each.path.endswith(".safetensors"))


def layered(model: Tiny) -> list[str]:
    """The tensors of the model's weights that lie in a numbered layer, in file order."""
    with _open(model.folder / weights_of(model).path, framework="pt") as reader:
        return [k for k in reader.keys() if any(p.isdigit() for p in k.split("."))]  # noqa: SIM118


def own(model: Tiny, name: str) -> torch.Tensor:
    return tensors.original(model.folder, model.files, name)


def moved(tensor: torch.Tensor, by: float) -> torch.Tensor:
    return (tensor.float() + by).to(tensor.dtype)


def newer(model: Tiny, tmp: Path, changes: dict[str, torch.Tensor], **edits: object) -> Path:
    """The newer revision as another person's merged work leaves it: the model's own files,
    with some tensors changed whole, and any file of text replaced."""
    folder = tmp / "newer"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(model.folder, folder)
    record = weights_of(model)
    with _open(model.folder / record.path, framework="pt") as reader:
        named = {k: reader.get_tensor(k) for k in reader.keys()}  # noqa: SIM118
        metadata = reader.metadata()
    named.update(changes)
    (folder / record.path).unlink()
    _save(named, folder / record.path, metadata=metadata)
    for path, text in edits.items():
        (folder / path.replace("__", ".")).write_text(cast(str, text), encoding="utf-8")
    return folder


def listed(folder: Path, model: Tiny) -> tuple[pulling.Listed, ...]:
    """The newer revision's files as the Hub lists them: a sha256 for the weights only."""
    return tuple(
        pulling.Listed(
            each.path,
            (folder / each.path).stat().st_size,
            sha256_of(folder / each.path) if each.path.endswith(".safetensors") else None,
            git_blob_of(folder / each.path),
        )
        for each in model.files
    )


def fetcher(folder: Path) -> tuple[pulling.Fetcher, list[str]]:
    asked: list[str] = []

    def fetch(path: str, into: Path) -> None:
        asked.append(path)
        goes = into / path
        goes.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / path, goes)

    return fetch, asked


def compared(model: Tiny, folder: Path, overlays: list[Overlay]) -> pulling.PullCompared:
    fetch, _asked = fetcher(folder)
    return pulling.compare(
        model.store,
        repo=model.repo,
        revision=model.revision,
        files=model.files,
        overlays=overlays,
        to_revision=NEWER,
        to_files=listed(folder, model),
        fetch=fetch,
        telling=quiet(),
    )


def as_built(model: Tiny, revision: str, files: tuple[FileRecord, ...], over: list[Overlay]):
    """Every tensor of the model as its files with these laid over make it."""
    into = model.store.root / f"built-{revision[:4]}-{len(over)}"
    posting.build(
        model.store,
        repo=model.repo,
        revision=revision,
        files=files,
        overlays=over,
        into=into,
        telling=quiet(),
    )
    record = weights_of(model)
    with _open(into / record.path, framework="pt") as reader:
        made = {k: reader.get_tensor(k).clone() for k in reader.keys()}  # noqa: SIM118
    shutil.rmtree(into)
    return made


def test_what_others_changed_comes_in_and_this_models_change_stays_laid_over(
    other: Tiny, tmp_path: Path
) -> None:
    mine, theirs, *_ = layered(other)
    kept = tensors.keep(other.store, moved(own(other, mine), 0.5))
    folder = newer(other, tmp_path, {theirs: moved(own(other, theirs), 0.25)})
    done = compared(other, folder, [Overlay(mine, kept)])
    assert [each.name for each in done.coming] == [theirs]
    assert done.kept == (mine,)
    assert done.merged == ()
    assert done.collisions == ()
    assert done.stored
    coming = done.coming[0]
    assert torch.equal(tensors.fetch(other.store, coming.after), moved(own(other, theirs), 0.25))
    # What the check-up measures is what is committed: the old files with this model's change
    # and the staged tensors laid over hold, tensor for tensor, what the new files with the
    # change that stays laid over hold.
    checked = as_built(
        other,
        other.revision,
        other.files,
        [Overlay(mine, kept), Overlay(theirs, coming.after)],
    )
    committed = as_built(other, NEWER, done.files, [Overlay(mine, kept)])
    assert checked.keys() == committed.keys()
    for name, tensor in checked.items():
        assert torch.equal(tensor, committed[name]), name


def test_a_tensor_both_changed_is_a_collision_and_nothing_is_stored(
    other: Tiny, tmp_path: Path
) -> None:
    mine = layered(other)[0]
    kept = tensors.keep(other.store, moved(own(other, mine), 0.5))
    folder = newer(other, tmp_path, {mine: moved(own(other, mine), 0.75)})
    done = compared(other, folder, [Overlay(mine, kept)])
    assert [each.tensor for each in done.collisions] == [mine]
    assert done.coming == ()
    assert not done.stored
    assert not other.store.originals(other.repo, NEWER).exists()


def test_a_change_the_repository_holds_as_its_own_is_merged(tiny: Tiny, tmp_path: Path) -> None:
    mine, theirs, *_ = layered(tiny)
    now = moved(own(tiny, mine), 0.5)
    kept = tensors.keep(tiny.store, now)
    folder = newer(tiny, tmp_path, {mine: now, theirs: moved(own(tiny, theirs), 1.0)})
    done = compared(tiny, folder, [Overlay(mine, kept)])
    assert done.merged == (mine,)
    assert [each.name for each in done.coming] == [theirs]


def test_a_changed_tokenizer_is_refused_in_a_sentence(other: Tiny, tmp_path: Path) -> None:
    theirs = layered(other)[0]
    folder = newer(other, tmp_path, {theirs: moved(own(other, theirs), 0.25)})
    (folder / "tokenizer_config.json").write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(Refused, match="reads and writes text"):
        compared(other, folder, [])
    assert not other.store.originals(other.repo, NEWER).exists()


def test_where_nothing_comes_in_nothing_is_stored(tiny: Tiny, tmp_path: Path) -> None:
    folder = newer(tiny, tmp_path, {})
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["transformers_version"] = "99.0.0"
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    done = compared(tiny, folder, [])
    assert done.coming == ()
    assert not done.stored
    assert not tiny.store.originals(tiny.repo, NEWER).exists()


def test_a_configuration_that_alters_the_model_is_refused(tiny: Tiny, tmp_path: Path) -> None:
    folder = newer(tiny, tmp_path, {})
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["rms_norm_eps"] = 0.5
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(Refused, match="how the model is built"):
        compared(tiny, folder, [])


def test_only_the_librarys_version_in_the_configuration_and_the_generation_defaults_come_along(
    tiny: Tiny, tmp_path: Path
) -> None:
    theirs = layered(tiny)[0]
    folder = newer(tiny, tmp_path, {theirs: moved(own(tiny, theirs), 0.25)})
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["transformers_version"] = "99.0.0"
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if (folder / "generation_config.json").exists():
        (folder / "generation_config.json").write_text('{"temperature": 0.1}', encoding="utf-8")
    done = compared(tiny, folder, [])
    assert [each.name for each in done.coming] == [theirs]
    stored = tiny.store.originals(tiny.repo, NEWER)
    for record in done.files:
        assert sha256_of(stored / record.path) == record.sha256


def test_tensors_of_another_shape_are_refused(other: Tiny, tmp_path: Path) -> None:
    theirs = layered(other)[0]
    wider = torch.zeros((*own(other, theirs).shape[:-1], own(other, theirs).shape[-1] + 1))
    folder = newer(other, tmp_path, {theirs: wider.to(own(other, theirs).dtype)})
    with pytest.raises(Refused, match="other names or shapes"):
        compared(other, folder, [])


def test_a_different_set_of_files_is_refused(tiny: Tiny, tmp_path: Path) -> None:
    folder = newer(tiny, tmp_path, {})
    fetch, _ = fetcher(folder)
    with pytest.raises(Refused, match="does not hold the same files"):
        pulling.compare(
            tiny.store,
            repo=tiny.repo,
            revision=tiny.revision,
            files=tiny.files,
            overlays=[],
            to_revision=NEWER,
            to_files=(*listed(folder, tiny), pulling.Listed("extra.json", 1, None, "1" * 40)),
            fetch=fetch,
            telling=quiet(),
        )


def test_bytes_that_are_not_what_the_hub_records_are_thrown_away(
    tiny: Tiny, tmp_path: Path
) -> None:
    theirs = layered(tiny)[0]
    folder = newer(tiny, tmp_path, {theirs: moved(own(tiny, theirs), 0.25)})
    lied = tuple(
        pulling.Listed(e.path, e.size, "9" * 64, e.blob) if e.sha256 else e
        for e in listed(folder, tiny)
    )
    fetch, _ = fetcher(folder)
    with pytest.raises(Refused, match="not the ones Hugging Face records"):
        pulling.compare(
            tiny.store,
            repo=tiny.repo,
            revision=tiny.revision,
            files=tiny.files,
            overlays=[],
            to_revision=NEWER,
            to_files=lied,
            fetch=fetch,
            telling=quiet(),
        )


def test_compared_again_once_stored_it_fetches_nothing_and_says_the_same(
    other: Tiny, tmp_path: Path
) -> None:
    theirs = layered(other)[0]
    folder = newer(other, tmp_path, {theirs: moved(own(other, theirs), 0.25)})
    first = compared(other, folder, [])
    fetch, asked = fetcher(folder)
    again = pulling.compare(
        other.store,
        repo=other.repo,
        revision=other.revision,
        files=other.files,
        overlays=[],
        to_revision=NEWER,
        to_files=listed(folder, other),
        fetch=fetch,
        telling=quiet(),
    )
    assert asked == []
    assert again == first


def test_what_the_engine_answers_holds_the_fields_the_app_reads(tiny: Tiny, tmp_path: Path) -> None:
    from dataclasses import asdict  # noqa: PLC0415

    folder = newer(tiny, tmp_path, {layered(tiny)[0]: moved(own(tiny, layered(tiny)[0]), 1)})
    answer = asdict(compared(tiny, folder, []))
    # The app's strict shape (`pullCompared`, packages/tools/src/shapes.ts) holds the same.
    assert sorted(answer) == ["collisions", "coming", "files", "kept", "merged", "stored"]
    assert sorted(answer["coming"][0]) == ["after", "dtype", "name", "shape"]
    assert sorted(answer["files"][0]) == ["path", "sha256", "size"]


def test_the_persons_token_goes_to_the_hub_only_where_the_model_is_mounted(
    tiny: Tiny, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from lobotoroboto_engine.server import create_app  # noqa: PLC0415
    from lobotoroboto_engine.store import LocalStore  # noqa: PLC0415

    name = layered(tiny)[0]
    folder = newer(tiny, tmp_path, {name: moved(own(tiny, name), 1)})
    sent: list[str | None] = []

    def fetcher_for(_repo: str, _revision: str, token: str | None) -> pulling.Fetcher:
        sent.append(token)
        return fetcher(folder)[0]

    body = {
        "model": {
            "repo": tiny.repo,
            "revision": tiny.revision,
            "files": [{"path": e.path, "size": e.size, "sha256": e.sha256} for e in tiny.files],
        },
        "revision": NEWER,
        "files": [
            {"path": e.path, "size": e.size, "sha256": e.sha256, "blob": e.blob}
            for e in listed(folder, tiny)
        ],
    }
    key = "k" * 40
    headers = {"x-engine-key": key, "x-hub-token": "hf_a-token-of-the-persons"}
    laptop = TestClient(create_app(tiny.store, key, fetcher_for=fetcher_for))
    with laptop.stream("POST", "/pull/compare", json=body, headers=headers) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert lines[-1]["done"]["coming"][0]["name"] == name
    at = tiny.store.originals(tiny.repo, tiny.revision)
    mounted = LocalStore(tmp_path / "job-store", {(tiny.repo, tiny.revision): at})
    job = TestClient(create_app(mounted, key, fetcher_for=fetcher_for))
    with job.stream("POST", "/pull/compare", json=body, headers=headers) as response:
        assert "done" in [json.loads(line) for line in response.iter_lines() if line][-1]
    assert sent == [None, "hf_a-token-of-the-persons"]
