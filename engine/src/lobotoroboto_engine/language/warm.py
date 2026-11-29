"""The model that was opened last, kept ready for the next call of the same visit.

The engine keeps nothing of its own between calls: every call names the model, its exact
revision and its files. Keeping the last one open only saves opening it again.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence

import torch

from lobotoroboto_engine.language.opening import Attention, Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling


class Warm:
    """Holds one open model at a time: a model fills the memory it is given."""

    def __init__(self) -> None:
        self._key: tuple[object, ...] | None = None
        self._opened: Opened | None = None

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
        key = (
            attention,
            repo,
            revision,
            tuple(sorted((file.path, file.size, file.sha256) for file in files)),
            tuple(sorted((overlay.name, overlay.sha256) for overlay in overlays)),
        )
        if self._opened is not None and self._key == key:
            return self._opened
        # Let the old model go before the new one is loaded, so that both never sit in
        # memory together. A GPU's memory is given back too.
        self._key, self._opened = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        telling.say(f"Opening {repo}")
        opened = open_model(store, repo, revision, files, overlays=overlays, attention=attention)
        self._key, self._opened = key, opened
        return opened
