"""Where files live.

On a laptop the store is a folder. In a job on Hugging Face it is a folder too: a place of
the person's own that the job mounts. The rest of the engine is handed a store and never a
fixed path.

A model itself need not lie in the store. In a job it is mounted from the Hub at its exact
revision, to be read where it is and never copied. A mounted repository holds more than
the model: its card, other formats, sometimes code. So it is opened through a view: a
folder of links to the files the records name, and to nothing else.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from lobotoroboto_engine.refusal import Refused

# A name on the Hub: `owner/name`, or an old plain `name`. No part may start with a dot.
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FileRecord:
    """One file of a model as the records have it: its path, its size and its sha256."""

    path: str
    size: int
    sha256: str


def sha256_of(path: Path) -> str:
    """The sha256 of a file's bytes."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def mounted_from(said: str) -> dict[tuple[str, str], Path]:
    """Reads which models are mounted, as the engine is told at its start.

    One model is written `owner/name@revision=/folder`, and several are set apart by `;`.
    """
    mounted: dict[tuple[str, str], Path] = {}
    for one in filter(None, (part.strip() for part in said.split(";"))):
        named, _, folder = one.partition("=")
        repo, _, revision = named.partition("@")
        if not (_REPO.fullmatch(repo) and _REVISION.fullmatch(revision)):
            raise Refused(
                "A mounted model is written owner/name@revision=/folder, with its exact "
                f"revision. This is not: {one!r}."
            )
        if not folder.startswith("/"):
            raise Refused(f"A mounted model's folder is a whole path. This is not: {folder!r}.")
        mounted[(repo, revision)] = Path(folder)
    return mounted


class LocalStore:
    """A store that is a folder on this computer."""

    def __init__(self, root: Path, mounted: Mapping[tuple[str, str], Path] | None = None) -> None:
        self.root = root
        # Models that are read where they are mounted, and never copied into the store.
        self.mounted = dict(mounted or {})
        # Where the views of mounted models are made: a folder of this run's own, on this
        # computer's disk, made when the first one is asked for.
        self._views: Path | None = None

    @classmethod
    def at(cls, address: str, mounted: str = "") -> LocalStore:
        """Opens the store at an address. Only `file://` addresses exist so far."""
        parsed = urlparse(address)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            raise Refused(
                f"The store's address has to start with file:// for now. It is {address!r}."
            )
        return cls(Path(unquote(parsed.path)), mounted_from(mounted))

    def is_mounted(self, repo: str, revision: str) -> bool:
        """Whether this revision of a model is mounted, and so is not the store's to write."""
        return (repo, revision) in self.mounted

    def originals(self, repo: str, revision: str) -> Path:
        """The folder that holds one revision of a model, as it came from the Hub."""
        if not _REPO.fullmatch(repo):
            raise Refused(f"{repo!r} is not the name of a model on the Hub.")
        if not _REVISION.fullmatch(revision):
            raise Refused(
                "A model is named by its exact revision, which is forty letters and digits."
            )
        return self.mounted.get((repo, revision)) or self.root / "originals" / repo / revision

    def view(self, repo: str, revision: str, files: Iterable[FileRecord]) -> Path:
        """A folder that holds links to these files of a mounted model, and nothing else.

        It is made anew each time, so nothing stays in it from before. A file that is
        missing from the mount is a link to nothing: whoever checks the files finds it.
        """
        mount = self.mounted.get((repo, revision))
        if mount is None:
            raise Refused(f"{repo} is not mounted here at this revision.")
        if self._views is None:
            self._views = Path(tempfile.mkdtemp(prefix="lobotoroboto-mounted-"))
        view = self._views / hashlib.sha256(f"{repo}@{revision}".encode()).hexdigest()[:16]
        shutil.rmtree(view, ignore_errors=True)
        view.mkdir(parents=True)
        for record in files:
            link = inside(view, record.path)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(inside(mount, record.path))
        return view

    def tensor(self, name: str) -> Path:
        """Where one changed tensor is kept, by its name: the sha256 of what it is."""
        if not _SHA256.fullmatch(name):
            raise Refused("A tensor is named by a sha256, which is 64 letters and digits.")
        return self.root / "tensors" / name[:2] / f"{name}.safetensors"

    def answers(self, name: str) -> Path:
        """Where a model's choices on a benchmark's sample are kept, by a name made from
        the state of the model and from the sample. They never change for one state of a
        model, so they are measured once."""
        if not _SHA256.fullmatch(name):
            raise Refused("Kept answers are named by a sha256, which is 64 letters and digits.")
        return self.root / "answers" / name[:2] / f"{name}.json"

    def adapter(self, name: str) -> Path:
        """Where a trained adapter is kept, by its name: the sha256 of the file's bytes."""
        if not _SHA256.fullmatch(name):
            raise Refused("An adapter is named by a sha256, which is 64 letters and digits.")
        return self.root / "adapters" / name[:2] / f"{name}.safetensors"

    def optimizer(self, name: str) -> Path:
        """Where the optimizer's state of a training is kept, by the sha256 of the file's
        bytes. With its adapter, it is where a training stands."""
        if not _SHA256.fullmatch(name):
            raise Refused(
                "An optimizer's state is named by a sha256, which is 64 letters and digits."
            )
        return self.root / "optimizers" / name[:2] / f"{name}.safetensors"

    def peft(self, name: str) -> Path:
        """The folder that holds an adapter in PEFT's own layout, for other tools to read. It
        is named by the sha256 of the adapter it holds."""
        if not _SHA256.fullmatch(name):
            raise Refused("An adapter is named by a sha256, which is 64 letters and digits.")
        return self.root / "peft" / name

    def forget(
        self,
        *,
        originals: Iterable[tuple[str, str]] = (),
        tensors: Iterable[str] = (),
        adapters: Iterable[str] = (),
        optimizers: Iterable[str] = (),
    ) -> dict[str, int]:
        """Removes files of the store that nobody uses any more, and says how many of each
        kind were really removed.

        Every path comes from the store's own functions above, which refuse a name that is
        not one. All names are checked first, so a bad one removes nothing. A mounted model
        is not the store's to write: it is left alone and not counted. A file that is not
        there is not counted. Statistics kept for a model are not named by its repository
        and revision alone, and are left.
        """
        kept = {(repo, revision) for repo, revision in originals}
        folders = [self.originals(*one) for one in sorted(kept) if not self.is_mounted(*one)]
        files = {
            "tensors": [self.tensor(name) for name in sorted(set(tensors))],
            "adapters": [self.adapter(name) for name in sorted(set(adapters))],
            "optimizers": [self.optimizer(name) for name in sorted(set(optimizers))],
        }
        folders_of_adapters = [self.peft(name) for name in sorted(set(adapters))]
        gone = {"originals": 0, "tensors": 0, "adapters": 0, "optimizers": 0}
        for folder in folders:
            if _removed(folder):
                gone["originals"] += 1
            # The model's folder above, and its owner's, when this leaves them empty.
            for above in (folder.parent, folder.parent.parent):
                if above == self.root / "originals" or not above.is_relative_to(self.root):
                    break
                try:
                    above.rmdir()
                except OSError:
                    break
        for kind, paths in files.items():
            for path in paths:
                if _removed(path):
                    gone[kind] += 1
        for folder in folders_of_adapters:
            _removed(folder)
        return gone


def _removed(path: Path) -> bool:
    """Removes a file, a link or a folder with what is in it. Says whether it was there."""
    if path.is_symlink() or path.is_file():
        path.unlink()
        return True
    if path.is_dir():
        shutil.rmtree(path)
        return True
    return False


def inside(folder: Path, path: str) -> Path:
    """A file inside a folder, given by a plain relative path. Anything else is refused."""
    pure = PurePosixPath(path)
    if pure.is_absolute() or not pure.parts or any(part in ("", ".", "..") for part in pure.parts):
        raise Refused(f"{path!r} is not a plain path inside a model's folder.")
    return folder.joinpath(*pure.parts)


def check_files(folder: Path, files: Iterable[FileRecord]) -> None:
    """Refuses a folder whose files are not, byte for byte, the ones the records name.

    A file that was changed behind the records' back is not opened.
    """
    for record in files:
        path = inside(folder, record.path)
        if not path.is_file():
            raise Refused(f"{record.path} is missing from the model's folder.")
        if path.stat().st_size != record.size or sha256_of(path) != record.sha256:
            raise Refused(
                f"{record.path} is not the file the records name: its bytes differ. "
                "It was changed outside lobotoroboto, so the model is not opened."
            )
