"""The model that was opened last, kept ready for the next call of the same visit.

The engine keeps nothing of its own between calls: every call names the model, its exact
revision and its files. Keeping the last one open only saves opening it again.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence

import torch

from lobotoroboto_engine.image.opening import ImageOpened, open_image_model
from lobotoroboto_engine.language.opening import Attention, Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling


class Warm:
    """Holds one open model at a time: a model fills the memory it is given."""

    def __init__(self) -> None:
        self._key: tuple[object, ...] | None = None
        self._opened: object = None

    def opened(
        self,
        store: LocalStore,
        repo: str,
        revision: str,
        files: Sequence[FileRecord],
        telling: Telling,
        *,
        overlays: Sequence[Overlay] = (),
        attention: Attention | None = None,
    ) -> Opened:
        """The model a call names: the one already open if it is the same, byte for byte,
        and run the same way, and a freshly opened one otherwise."""
        key = _key_of("language", attention, repo, revision, files=files, overlays=overlays)
        if isinstance(self._opened, Opened) and self._key == key:
            return self._opened
        self._let_go()
        telling.say(f"Opening {repo}")
        opened = open_model(store, repo, revision, files, overlays=overlays, attention=attention)
        self._key, self._opened = key, opened
        return opened

    def image(
        self,
        store: LocalStore,
        repo: str,
        revision: str,
        files: Sequence[FileRecord],
        telling: Telling,
        *,
        overlays: Sequence[Overlay] = (),
    ) -> ImageOpened:
        """The image model a call names, kept as a language model is."""
        key = _key_of("image", None, repo, revision, files=files, overlays=overlays)
        if isinstance(self._opened, ImageOpened) and self._key == key:
            return self._opened
        self._let_go()
        telling.say(f"Opening {repo}")
        opened = open_image_model(store, repo, revision, files, overlays=overlays)
        self._key, self._opened = key, opened
        return opened

    def kept(
        self,
        key: tuple[object, ...],
        files: Sequence[FileRecord],
        overlays: Sequence[Overlay],
        make: Callable[[], object],
    ) -> object:
        """What a recipe opened for a call: the one already open if the call names the same
        model, byte for byte, opened by the same recipe the same way; else made afresh."""
        whole = (
            *key,
            tuple(sorted((file.path, file.size, file.sha256) for file in files)),
            tuple(sorted((overlay.name, overlay.sha256) for overlay in overlays)),
        )
        if self._key == whole and self._opened is not None:
            return self._opened
        self._let_go()
        opened = make()
        self._key, self._opened = whole, opened
        return opened

    def _let_go(self) -> None:
        """Lets the old model go before the new one is loaded, so that both never sit in
        memory together. A GPU's memory is given back too."""
        self._key, self._opened = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _key_of(
    kind: str,
    attention: Attention | None,
    repo: str,
    revision: str,
    *,
    files: Sequence[FileRecord],
    overlays: Sequence[Overlay],
) -> tuple[object, ...]:
    """What tells one open model from another: the same, byte for byte, and run the same
    way."""
    return (
        kind,
        attention,
        repo,
        revision,
        tuple(sorted((file.path, file.size, file.sha256) for file in files)),
        tuple(sorted((overlay.name, overlay.sha256) for overlay in overlays)),
    )
