from __future__ import annotations

from pathlib import Path

import pytest

from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import (
    FileRecord,
    LocalStore,
    check_files,
    inside,
    mounted_from,
    sha256_of,
)


def test_a_store_is_opened_at_a_file_address(tmp_path: Path) -> None:
    store = LocalStore.at(f"file://{tmp_path}")
    assert store.root == tmp_path


@pytest.mark.parametrize("address", ["https://example.com/store", "gs://bucket", "/just/a/path"])
def test_any_other_address_is_refused(address: str) -> None:
    with pytest.raises(Refused):
        LocalStore.at(address)


def test_a_model_has_its_own_folder_for_each_revision(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    folder = store.originals("owner/name", "a" * 40)
    assert folder == tmp_path / "originals" / "owner" / "name" / ("a" * 40)


def test_a_mounted_model_is_read_where_it_is_mounted(tmp_path: Path) -> None:
    here, other = "a" * 40, "b" * 40
    store = LocalStore.at(f"file://{tmp_path}", f"owner/name@{here}=/model")
    assert store.is_mounted("owner/name", here)
    assert store.originals("owner/name", here) == Path("/model")
    # Another revision of the same model, and any other model, are the store's own.
    assert not store.is_mounted("owner/name", other)
    assert store.originals("owner/name", other) == tmp_path / "originals" / "owner/name" / other
    assert not store.is_mounted("owner/other", here)
    # Nothing mounted is what a laptop has.
    assert LocalStore.at(f"file://{tmp_path}").mounted == {}


def test_several_mounted_models_are_set_apart(tmp_path: Path) -> None:
    one, two = "a" * 40, "b" * 40
    mounted = mounted_from(f"owner/name@{one}=/model ; plain@{two}=/second;")
    assert mounted == {("owner/name", one): Path("/model"), ("plain", two): Path("/second")}


@pytest.mark.parametrize(
    "said",
    [
        "owner/name=/model",  # no revision
        "owner/name@main=/model",  # not an exact revision
        f"owner/name@{'a' * 40}=model",  # not a whole path
        f"../etc@{'a' * 40}=/model",  # not a name on the Hub
        f"owner/name@{'a' * 40}",  # no folder
    ],
)
def test_a_mounted_model_that_is_not_written_whole_is_refused(said: str) -> None:
    with pytest.raises(Refused):
        mounted_from(said)


@pytest.mark.parametrize(
    "repo",
    ["../etc", "owner/../name", "/absolute", "owner/name/extra", ".hidden/name", "", "a b/c"],
)
def test_a_name_that_is_not_a_name_on_the_hub_is_refused(tmp_path: Path, repo: str) -> None:
    with pytest.raises(Refused):
        LocalStore(tmp_path).originals(repo, "a" * 40)


@pytest.mark.parametrize("revision", ["main", "a" * 39, "A" * 40, "../" + "a" * 37])
def test_a_revision_has_to_be_exact(tmp_path: Path, revision: str) -> None:
    with pytest.raises(Refused):
        LocalStore(tmp_path).originals("owner/name", revision)


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "a/../../b", "", "."])
def test_a_path_that_leaves_the_folder_is_refused(tmp_path: Path, path: str) -> None:
    with pytest.raises(Refused):
        inside(tmp_path, path)


def test_files_that_are_the_recorded_ones_pass(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_bytes(b"{}")
    record = FileRecord("config.json", 2, sha256_of(tmp_path / "config.json"))
    check_files(tmp_path, [record])


def test_a_file_changed_behind_the_records_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"0123456789")
    record = FileRecord("weights.safetensors", 10, sha256_of(path))
    path.write_bytes(b"0123456780")  # the same length, one byte different
    with pytest.raises(Refused, match="bytes differ"):
        check_files(tmp_path, [record])


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="missing"):
        check_files(tmp_path, [FileRecord("config.json", 2, "0" * 64)])
