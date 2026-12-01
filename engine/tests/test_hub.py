from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import Tiny, next_logits

from lobotoroboto_engine.hub import (
    GATED_OR_PRIVATE,
    Listed,
    Look,
    facts_of,
    fetch,
    git_blob_of,
    indexed_in,
    look,
    wanted,
)
from lobotoroboto_engine.language.families import layers_of
from lobotoroboto_engine.language.opening import open_model
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore, sha256_of


def listed(path: str) -> Listed:
    return Listed(path=path, size=1, sha256=None, blob="0" * 40)


def test_a_models_raw_facts_are_its_configuration_its_formats_and_the_top_of_its_repository(
    tmp_path: Path,
) -> None:
    """What an agent writes a recipe from, for any kind of model: the configuration as it
    is, the parameters in each number format as the Hub counts them, and the files and
    folders at the top of the repository (2026-11-30)."""
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Net"], "hidden": 8}))
    listing = [listed("config.json"), listed("model.safetensors"), listed("unet/config.json")]
    found = facts_of(listing, {"BF16": 10, "F32": 2}, tmp_path)
    assert found.configuration == "config.json"
    assert found.settings == {"architectures": ["Net"], "hidden": 8}
    assert found.formats == {"BF16": 10, "F32": 2}
    assert [each.path for each in found.repository] == ["config.json", "model.safetensors"]
    assert found.folders == ("unet",)
    # A pipeline's index comes first; nothing fetched, nothing read.
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "Pipe"}))
    assert facts_of(listing, None, tmp_path).configuration == "model_index.json"
    unread = facts_of(listing, None, None)
    assert (unread.configuration, unread.settings, unread.formats) == (None, None, {})


def test_only_the_configuration_the_tokenizer_and_safetensors_weights_are_wanted() -> None:
    repository = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model.safetensors.index.json",
        # None of these is ever fetched:
        "modeling_custom.py",
        "pytorch_model.bin",
        "onnx/model.onnx",
        "onnx/model.safetensors",
        "adapter_model.safetensors",
        "README.md",
        "vocab.bin",
        ".gitattributes",
    ]
    chosen = {file.path for file in wanted([listed(path) for path in repository])}
    assert chosen == set(repository[:8])


def test_weights_whose_pieces_are_numbered_with_six_digits_are_weights_too() -> None:
    # DeepSeek's and Kimi's repositories number their pieces with six digits.
    repository = [
        "config.json",
        "model-00001-of-000163.safetensors",
        "model-000163-of-000163.safetensors",
    ]
    chosen = {file.path for file in wanted([listed(path) for path in repository])}
    assert chosen == set(repository)


def test_weights_named_otherwise_are_wanted_where_the_index_names_them(tmp_path: Path) -> None:
    # Apertus 1.5's repository names its weights after its parts.
    repository = [
        "config.json",
        "model.safetensors.index.json",
        "model-apertus-model-00001-of-00004.safetensors",
        "model-wavtokenizer-model.safetensors",
        "consolidated.safetensors",
        "nested/model-apertus.safetensors",
    ]
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "a.weight": "model-apertus-model-00001-of-00004.safetensors",
                    "b.weight": "model-wavtokenizer-model.safetensors",
                    "c.weight": "nested/model-apertus.safetensors",
                }
            }
        )
    )
    indexed = indexed_in(index)
    chosen = {file.path for file in wanted([listed(path) for path in repository], indexed=indexed)}
    # Only what the index names, at the top of the repository; nothing it does not name.
    assert chosen == set(repository[:4])
    assert {file.path for file in wanted([listed(path) for path in repository])} == set(
        repository[:2]
    )
    index.write_text("not an index")
    assert indexed_in(index) == frozenset()


def test_gits_name_for_a_files_bytes_is_what_git_itself_says(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b'{"model_type": "llama"}\n')
    expected = hashlib.sha1(b"blob 24\0" + path.read_bytes(), usedforsecurity=False).hexdigest()
    assert git_blob_of(path) == expected
    git = subprocess.run(
        ["git", "hash-object", str(path)], capture_output=True, text=True, check=True
    )
    assert git_blob_of(path) == git.stdout.strip()


def seen_at(folder: Path, repo: str, revision: str) -> Look:
    """What the Hub would say of the files in a folder: for the tests, read from them."""
    files = tuple(
        Listed(
            path=path.relative_to(folder).as_posix(),
            size=path.stat().st_size,
            sha256=sha256_of(path) if path.suffix == ".safetensors" else None,
            blob=git_blob_of(path),
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    )
    return Look(
        repo=repo,
        revision=revision,
        license=None,
        gated=False,
        files=wanted(files),
        size=sum(file.size for file in files),
        parameters=None,
        family="llama",
        why_not=None,
    )


def no_fetching(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("A mounted model is never fetched.")

    monkeypatch.setattr("lobotoroboto_engine.hub.hf_hub_download", refuse)


def a_whole_repository(tiny: Tiny, tmp_path: Path) -> Path:
    """The tiny model as a mount gives it: the whole repository, with its card, another
    format, a tokenizer file that is never wanted, and code."""
    mount = tmp_path / "mount"
    shutil.copytree(tiny.folder, mount)
    (mount / "README.md").write_text("# A model\n")
    (mount / "vocab.bin").write_text("{}")
    (mount / "modeling_custom.py").write_text("raise SystemExit('never run')\n")
    (mount / "onnx").mkdir()
    (mount / "onnx" / "model.onnx").write_bytes(b"\x08\x07")
    return mount


def test_a_mounted_model_is_checked_where_it_is_and_never_copied(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_fetching(monkeypatch)
    mount = a_whole_repository(tiny, tmp_path)
    # The store is an empty place elsewhere.
    store = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})
    said: list[str] = []
    records = fetch(seen_at(mount, tiny.repo, tiny.revision), store, said.append)
    # Only the model's own files are checked and recorded, each as it is in the mount.
    assert {record.path: record.sha256 for record in records} == {
        record.path: record.sha256 for record in tiny.files
    }
    assert {line.removeprefix("Checking ") for line in said} == {r.path for r in tiny.files}
    assert all(line.startswith("Checking ") for line in said)
    # Nothing was written into the store.
    assert not (tmp_path / "elsewhere").exists()


def test_a_mounted_model_is_opened_through_what_the_records_name_and_nothing_else(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_fetching(monkeypatch)
    mount = a_whole_repository(tiny, tmp_path)
    store = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})
    # In a folder of its own, the same repository is refused for what else it holds.
    own = LocalStore(tmp_path / "own")
    shutil.copytree(mount, own.originals(tiny.repo, tiny.revision))
    with pytest.raises(Refused, match="which the records do not"):
        open_model(own, tiny.repo, tiny.revision, tiny.files)
    # Mounted, it opens: the library is shown links to the recorded files only.
    view = store.view(tiny.repo, tiny.revision, tiny.files)
    seen = sorted(path.relative_to(view).as_posix() for path in view.rglob("*"))
    assert seen == sorted(record.path for record in tiny.files)
    assert all((view / name).is_symlink() for name in seen)
    assert (view / "model.safetensors").resolve() == (mount / "model.safetensors").resolve()
    opened = open_model(store, tiny.repo, tiny.revision, tiny.files)
    assert next_logits(opened, "The capital of Tanzania is")
    # The mount itself was not touched, and nothing was written into the store.
    assert (mount / "README.md").read_text() == "# A model\n"
    assert not (tmp_path / "elsewhere").exists()


def test_a_view_is_made_anew_each_time(tiny: Tiny, tmp_path: Path) -> None:
    mount = a_whole_repository(tiny, tmp_path)
    store = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})
    view = store.view(tiny.repo, tiny.revision, tiny.files)
    (view / "left_behind.json").write_text("{}")
    again = store.view(tiny.repo, tiny.revision, tiny.files[:1])
    assert again == view
    assert [path.name for path in again.iterdir()] == [tiny.files[0].path]
    # A model that is not mounted has no view.
    with pytest.raises(Refused, match="is not mounted here"):
        store.view(tiny.repo, "f" * 40, tiny.files)


def test_a_mounted_file_changed_behind_the_records_is_refused_at_opening(
    tiny: Tiny, tmp_path: Path
) -> None:
    mount = a_whole_repository(tiny, tmp_path)
    store = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})
    weights = mount / "model.safetensors"
    changed = bytearray(weights.read_bytes())
    changed[-1] ^= 1
    weights.write_bytes(bytes(changed))
    with pytest.raises(Refused, match="bytes differ"):
        open_model(store, tiny.repo, tiny.revision, tiny.files)
    weights.unlink()
    with pytest.raises(Refused, match="is missing from the model's folder"):
        open_model(store, tiny.repo, tiny.revision, tiny.files)


def test_a_mounted_file_that_is_not_as_the_hub_records_it_is_refused_not_fetched(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_fetching(monkeypatch)
    mount = a_whole_repository(tiny, tmp_path)
    seen = seen_at(mount, tiny.repo, tiny.revision)
    store = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})
    # One byte of the weights is another than the one the Hub records.
    weights = mount / "model.safetensors"
    changed = bytearray(weights.read_bytes())
    changed[-1] ^= 1
    weights.write_bytes(bytes(changed))
    with pytest.raises(Refused, match="is not mounted here as Hugging Face records it"):
        fetch(seen, store)
    # And one that is missing.
    weights.unlink()
    with pytest.raises(Refused, match="is not mounted here as Hugging Face records it"):
        fetch(seen, store)


@pytest.mark.real
def test_a_real_model_is_looked_at_fetched_checked_opened_and_asked(
    real_store: LocalStore,
) -> None:
    """SmolLM2-360M, against what version 1 recorded for it: the first piece of
    "Dar es Salaam" at 0.7304 and of "Dodoma" at 0.2068. The first run fetches 724 MB."""
    store = real_store
    seen = look("HuggingFaceTB/SmolLM2-360M-Instruct", store)
    assert seen.can_open
    assert seen.family == "llama"
    assert seen.license == "apache-2.0"
    assert not seen.gated
    assert {file.path for file in seen.files} >= {"config.json", "model.safetensors"}

    lines: list[str] = []
    files = fetch(seen, store, lines.append)
    assert lines
    opened = open_model(store, seen.repo, seen.revision, files)
    assert opened.stored_as == "BF16"
    assert opened.layers == 32

    likely = torch.softmax(torch.tensor(next_logits(opened, "The capital of Tanzania is")), -1)
    first, second = (int(each) for each in likely.topk(2).indices)
    assert opened.tokenizer.decode([first]) == " Dar"
    assert float(likely[first]) == pytest.approx(0.7304, abs=0.002)
    assert opened.tokenizer.decode([second]) == " Dod"
    assert float(likely[second]) == pytest.approx(0.2068, abs=0.002)


@pytest.mark.real
def test_a_model_that_is_not_there_is_refused_in_plain_words(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="No public model"):
        look("made-up-owner-for-a-test/no-such-model", LocalStore(tmp_path))


def the_hub_says(
    monkeypatch: pytest.MonkeyPatch, mount: Path, revision: str, gated: object
) -> list[object]:
    """The Hub's record of the mounted files, without the Hub. Says which token was sent."""
    sent: list[object] = []
    siblings = [
        SimpleNamespace(
            rfilename=path.relative_to(mount).as_posix(),
            size=path.stat().st_size,
            lfs=SimpleNamespace(sha256=sha256_of(path)) if path.suffix == ".safetensors" else None,
            blob_id=git_blob_of(path),
        )
        for path in sorted(mount.rglob("*"))
        if path.is_file()
    ]

    def model_info(_self: object, _repo: str, **asked: object) -> SimpleNamespace:
        sent.append(asked.get("token"))
        return SimpleNamespace(
            sha=revision,
            siblings=siblings,
            gated=gated,
            card_data=None,
            safetensors=None,
        )

    monkeypatch.setattr("lobotoroboto_engine.hub.HfApi.model_info", model_info)
    return sent


def test_a_models_layers_are_what_its_configuration_says_and_nothing_is_guessed() -> None:
    assert layers_of({"num_hidden_layers": 32}) == 32
    # The older way a file is written, as GPT-2's is.
    assert layers_of({"n_layer": 12}) == 12
    assert layers_of({"num_hidden_layers": 4, "n_layer": 12}) == 4
    assert layers_of({}) is None
    assert layers_of({"num_hidden_layers": "32"}) is None
    assert layers_of({"num_hidden_layers": 0}) is None
    assert layers_of({"num_hidden_layers": True}) is None


def test_a_gated_model_is_opened_only_as_its_job_mounted_it_with_the_persons_own_access(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_fetching(monkeypatch)
    mount = a_whole_repository(tiny, tmp_path)
    sent = the_hub_says(monkeypatch, mount, tiny.revision, gated="manual")
    mounted = LocalStore(tmp_path / "elsewhere", {(tiny.repo, tiny.revision): mount})

    # Mounted in the person's own job: their token reads the Hub's record, and it opens.
    seen = look(tiny.repo, mounted, tiny.revision, "a-token-of-the-persons")
    assert seen.gated
    assert seen.why_not is None
    # What the configuration says of its layers (the tiny model has four).
    assert seen.layers == 4
    assert sent == ["a-token-of-the-persons"]
    assert fetch(seen, mounted)

    # Not mounted: the token is not sent at all, and a gated model is not opened.
    sent.clear()
    here = LocalStore(tmp_path / "here")
    assert look(tiny.repo, here, tiny.revision, "a-token-of-the-persons").why_not == (
        GATED_OR_PRIVATE
    )
    # Nor without a revision, nor without a token.
    assert look(tiny.repo, mounted, None, "a-token-of-the-persons").why_not == GATED_OR_PRIVATE
    assert look(tiny.repo, mounted, tiny.revision).why_not == GATED_OR_PRIVATE
    assert sent == [False, False, False]
