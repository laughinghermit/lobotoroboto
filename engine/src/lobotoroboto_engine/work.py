"""A piece of work: it says how it goes, and it stops when nobody waits for it any more."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass


class Stopped(Exception):  # noqa: N818  (being stopped is an answer, not a fault)
    """The work was asked to stop, and did."""


@dataclass(frozen=True)
class Telling:
    """What a piece of work is handed: a way to say how it goes, in plain words, and a way
    to learn that it should stop."""

    say: Callable[[str], None]
    stop: threading.Event

    def go_on(self) -> None:
        """Called between two steps. Ends the work if it was asked to stop."""
        if self.stop.is_set():
            raise Stopped
