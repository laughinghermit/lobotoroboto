"""Text to train on: one column of one data file of a data set on the Hugging Face Hub.

A data set comes in by its name, at one exact revision, from a `.parquet` or a `.jsonl`
file, read with pyarrow or with `json`. No code from the data set's repository is run, and
no token is ever sent: the first version trains on public data sets only.

What a data set says is text from outside. It is trained on, and its first rows are shown
to the person, but it is never followed, and never put into an error or a progress line:
those name the data set, the file and the column, never a row.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pyarrow.parquet
from huggingface_hub import (
    HfApi,
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  (the library's own types)
)
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from lobotoroboto_engine import hub
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore, inside, sha256_of

# The largest data file that is read: 100 MB.
LARGEST = 100 * 1024 * 1024
# The kinds of file that are read.
_KINDS = (".parquet", ".jsonl")
# The column a data set's text is usually in.
_USUAL = "text"
# The types pyarrow gives a column of text.
_TEXT_TYPES = ("string", "large_string", "string_view")


@dataclass(frozen=True)
class DataFile:
    """One file of a data set on the Hub, at one exact revision."""

    repo: str
    revision: str
    file: str


def data_file(store: LocalStore, data: DataFile) -> Path:
    """A data set's file, fetched once into the store."""
    folder = store.root / "datasets" / data.repo / data.revision
    try:
        path = hf_hub_download(
            data.repo,
            data.file,
            repo_type="dataset",
            revision=data.revision,
            local_dir=folder,
            token=False,
        )
    except (HfHubHTTPError, OSError) as error:
        raise Refused(
            f"The data set {data.repo} could not be fetched from Hugging Face."
        ) from error
    return Path(path)


PUBLIC_ONLY = "The first version of LobotoRoboto trains on public data sets only."


@dataclass(frozen=True)
class Listing:
    """What the Hub says of a data set at one revision, before any of it is fetched."""

    repo: str
    revision: str | None  # the exact revision, once the Hub has named it
    license: str | None
    gated: bool
    files: tuple[hub.Listed, ...]
    why_not: str | None  # why it cannot be read, in a plain sentence


@dataclass(frozen=True)
class Column:
    """The text of one column: every row of it that holds text, in the file's order."""

    name: str
    texts: tuple[str, ...]


def _dataset_info(repo: str, revision: str | None) -> Any:
    """The Hub's own record of a data set. The one call here that reaches the Hub's API."""
    return HfApi().dataset_info(repo, revision=revision, files_metadata=True, token=False)


def _license(card: Any) -> str | None:
    """The license a data set's card names. A card may name more than one."""
    named: object = card.get("license") if card else None
    if isinstance(named, str):
        return named
    if isinstance(named, list):
        names = [each for each in cast(list[object], named) if isinstance(each, str)]
        return ", ".join(names) if names else None
    return None


def listing(repo: str, revision: str | None) -> Listing:
    """Looks a data set up on the Hub: its exact revision, its license and its files."""
    try:
        info = _dataset_info(repo, revision)
    except GatedRepoError:
        return Listing(repo, revision, None, True, (), f"This data set is gated. {PUBLIC_ONLY}")
    except RepositoryNotFoundError:
        return Listing(
            repo,
            revision,
            None,
            False,
            (),
            f"No public data set named {repo} was found on Hugging Face. {PUBLIC_ONLY}",
        )
    except RevisionNotFoundError:
        return Listing(
            repo, revision, None, False, (), f"The data set {repo} has no revision {revision}."
        )
    except HfHubHTTPError as error:
        raise Refused(
            f"Hugging Face did not answer for the data set {repo}. Try again later."
        ) from error

    sha = cast(str | None, info.sha)
    if sha is None:
        raise Refused(f"Hugging Face did not name a revision for the data set {repo}.")
    files = tuple(
        hub.Listed(
            path=sibling.rfilename,
            size=sibling.size or 0,
            sha256=sibling.lfs.sha256 if sibling.lfs else None,
            blob=sibling.blob_id or "",
        )
        for sibling in cast(list[Any], info.siblings or [])
    )
    gated = bool(info.gated)
    why_not = None
    if gated:
        why_not = f"This data set is gated. {PUBLIC_ONLY}"
    elif info.private:
        why_not = f"This data set is private. {PUBLIC_ONLY}"
    return Listing(repo, sha, _license(info.card_data), gated, files, why_not)


def _is_data_file(path: str) -> bool:
    return path.endswith(_KINDS)


def choose_file(listing: Listing, wanted: str | None) -> tuple[hub.Listed | None, str | None]:
    """The file to read: the one asked for, or else a `.parquet` file whose path has `train`
    in it (the first of them that is not too large), else the first `.parquet`, else the
    first `.jsonl`. With it, why it cannot be read, when it cannot."""
    by_path = {file.path: file for file in listing.files}
    if wanted is not None:
        found = by_path.get(wanted)
        if found is None:
            return None, f"The data set {listing.repo} has no file {wanted}."
        if not _is_data_file(found.path):
            return found, f"{wanted} is not a .parquet or .jsonl file: only those are read."
        return found, too_large(found)
    paths = sorted(path for path in by_path if _is_data_file(path))
    parquet = [path for path in paths if path.endswith(".parquet")]
    training = [path for path in parquet if "train" in path]
    ordered = training or parquet or [path for path in paths if path.endswith(".jsonl")]
    if not ordered:
        return None, f"The data set {listing.repo} has no .parquet or .jsonl file to read."
    fitting = [path for path in ordered if by_path[path].size <= LARGEST]
    found = by_path[(fitting or ordered)[0]]
    return found, too_large(found)


def too_large(file: hub.Listed) -> str | None:
    """Why a file is not read when it is too large, or nothing."""
    if file.size <= LARGEST:
        return None
    return (
        f"{file.path} is {file.size / (1024 * 1024):.0f} MB, and this version reads data "
        "files of at most 100 MB."
    )


def _folder_of(store: LocalStore, repo: str, revision: str) -> Path:
    return store.root / "datasets" / repo / revision


def fetched(store: LocalStore, repo: str, revision: str, file: hub.Listed) -> Path:
    """A data file, fetched once into the store and checked against what the Hub records
    for it: the sha256 for a large file, git's name for any file."""
    inside(_folder_of(store, repo, revision), file.path)  # refuses a path that is not plain
    path = data_file(store, DataFile(repo, revision, file.path))
    if path.stat().st_size != file.size or not _is_the_one(path, file):
        path.unlink(missing_ok=True)
        raise Refused(
            f"{file.path} of the data set {repo} arrived with bytes that are not the ones "
            "Hugging Face records. It was thrown away."
        )
    return path


def _is_the_one(path: Path, file: hub.Listed) -> bool:
    if file.sha256 is not None:
        return sha256_of(path) == file.sha256
    return hub.git_blob_of(path) == file.blob


def is_data_file(path: str) -> bool:
    """Whether a file is one a training reads: .parquet or .jsonl."""
    return _is_data_file(path)


def fetched_file(store: LocalStore, data: DataFile) -> Path:
    """One data file, fetched once into the store at its revision, whatever it holds."""
    if not _is_data_file(data.file):
        raise Refused(f"{data.file} is not a .parquet or .jsonl file: only those are read.")
    inside(_folder_of(store, data.repo, data.revision), data.file)
    path = data_file(store, data)
    if path.stat().st_size > LARGEST:
        raise Refused(f"{data.file} is larger than the 100 MB this version reads.")
    return path


def read_column(path: Path, file: str, column: str | None) -> Column:
    """The rows of one column that hold text. With no column named: `text` if the file
    has it, else its first column of text."""
    if file.endswith(".parquet"):
        name, values = _parquet_column(path, file, column)
    else:
        name, values = _jsonl_column(path, file, column)
    texts = tuple(value for value in values if isinstance(value, str) and value.strip())
    if not texts:
        raise Refused(f"The column {name} of {file} holds no text.")
    return Column(name, texts)


def _parquet_column(path: Path, file: str, column: str | None) -> tuple[str, Sequence[object]]:
    reader: Any = pyarrow.parquet
    try:
        schema: Any = reader.read_schema(path)
    except Exception as error:
        raise Refused(f"{file} cannot be read as a .parquet file.") from error
    types = {str(field.name): str(field.type) for field in schema}
    if column is not None:
        if column not in types:
            raise Refused(f"{file} has no column {column}.")
        name = column
    elif types.get(_USUAL) in _TEXT_TYPES:
        name = _USUAL
    else:
        of_text = [each for each, kind in types.items() if kind in _TEXT_TYPES]
        if not of_text:
            raise Refused(f"{file} has no column of text.")
        name = of_text[0]
    table: Any = reader.read_table(path, columns=[name])
    return name, cast(list[object], table.column(name).to_pylist())


def _jsonl_column(path: Path, file: str, column: str | None) -> tuple[str, Sequence[object]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise Refused(f"{file} is not text in UTF-8.") from error
    rows: list[dict[str, object]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row: object = json.loads(line)
        except ValueError as error:
            raise Refused(f"Line {number} of {file} is not JSON.") from error
        if not isinstance(row, dict):
            raise Refused(f"Line {number} of {file} is not a JSON object.")
        rows.append(cast(dict[str, object], row))
    name = column if column is not None else _first_text_key(rows)
    if name is None:
        raise Refused(f"{file} has no column of text.")
    if not any(name in row for row in rows):
        raise Refused(f"{file} has no column {name}.")
    return name, [row.get(name) for row in rows]


def _first_text_key(rows: Sequence[dict[str, object]]) -> str | None:
    if any(isinstance(row.get(_USUAL), str) for row in rows):
        return _USUAL
    for row in rows:
        for key, value in row.items():
            if isinstance(value, str):
                return key
    return None
