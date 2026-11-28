"""A pull: comparing a newer revision of a model's repository with what its history makes."""

from __future__ import annotations

import shutil
import threading
from typing import Any, cast

import pytest
import safetensors
import torch
from conftest import Tiny

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, sha256_of
from lobotoroboto_engine.work import Telling

NEWER = "b" * 40


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def changed(model: Tiny) -> tuple[str, str, str]:
    """One tensor of the model's weights made something else: its name, file and sha256."""
    opened: Any = cast(Any, safetensors).safe_open
    record = next(each for each in model.files if each.path.endswith(".safetensors"))
    with opened(model.folder / record.path, framework="pt") as reader:
        name = next(k for k in reader.keys() if any(p.isdigit() for p in k.split(".")))  # noqa: SIM118
    own = tensors.original(model.folder, model.files, name)
    return name, record.path, tensors.keep(model.store, (own.float() + 0.5).to(own.dtype))


def merged_files(model: Tiny, name: str, kept: str) -> tuple[FileRecord, ...]:
    """The newer revision's files as a merged pull request leaves them: this model's build."""
    into = model.store.root / "merged"
    written = posting.build(
        model.store,
        repo=model.repo,
        revision=model.revision,
        files=model.files,
        overlays=[Overlay(name, kept)],
        into=into,
        telling=quiet(),
    )
    made = {path: sha256_of(into / path) for path in written}
    shutil.rmtree(into)
    return tuple(FileRecord(each.path, each.size, made[each.path]) for each in model.files)


def checked(model: Tiny, name: str, kept: str, to_files: tuple[FileRecord, ...]):
    return posting.check_pull(
        model.store,
        repo=model.repo,
        revision=model.revision,
        files=model.files,
        overlays=[Overlay(name, kept)],
        to_revision=NEWER,
        to_files=to_files,
        telling=quiet(),
    )


def test_a_merged_revision_holds_the_change_and_its_files_are_made_ready(other: Tiny) -> None:
    name, _path, kept = changed(other)
    done = checked(other, name, kept, merged_files(other, name, kept))
    assert done.merged == (name,)
    assert done.kept == ()
    assert done.unexplained == ()
    assert done.stored
    # The newer revision's files are in the store, each its sha256 as the Hub records it.
    folder = other.store.originals(other.repo, NEWER)
    after = tensors.original(folder, merged_files(other, name, kept), name)
    assert torch.equal(after, tensors.fetch(other.store, kept))


def test_a_revision_that_left_the_file_as_it_was_keeps_the_change_laid_over(tiny: Tiny) -> None:
    name, _path, kept = changed(tiny)
    done = checked(tiny, name, kept, tiny.files)
    assert done.merged == ()
    assert done.kept == (name,)
    assert done.unexplained == ()


def test_a_file_changed_otherwise_is_named_with_this_models_tensors_in_it(tiny: Tiny) -> None:
    name, path, kept = changed(tiny)
    odd = tuple(
        FileRecord(each.path, each.size, "9" * 64 if each.path == path else each.sha256)
        for each in tiny.files
    )
    done = checked(tiny, name, kept, odd)
    assert done.merged == ()
    assert [(each.path, each.tensors) for each in done.unexplained] == [(path, (name,))]
    assert not done.stored
    assert not tiny.store.originals(tiny.repo, NEWER).exists()


def test_a_revision_of_other_files_is_refused(tiny: Tiny) -> None:
    name, _path, kept = changed(tiny)
    with pytest.raises(Refused, match="does not hold the same files"):
        checked(tiny, name, kept, (*tiny.files, FileRecord("extra.safetensors", 1, "1" * 64)))


def test_what_the_engine_answers_holds_the_four_fields_the_app_reads(tiny: Tiny) -> None:
    from dataclasses import asdict  # noqa: PLC0415

    name, _path, kept = changed(tiny)
    answer = asdict(checked(tiny, name, kept, tiny.files))
    # The app's strict shape (`pullChecked`, packages/tools/src/shapes.ts) holds the same.
    assert sorted(answer) == ["kept", "merged", "stored", "unexplained"]
    assert answer["unexplained"] == ()
