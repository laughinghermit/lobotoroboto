"""Knows when the engine has had nothing to do for long enough to stop.

In a job on a rented GPU every minute is paid for, so an engine that nobody asks anything
of ends itself. On a laptop it never does.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class Idleness:
    """Counts the calls that are being answered, and remembers when the last one ended."""

    def __init__(self, limit: float, clock: Callable[[], float] = time.monotonic) -> None:
        if limit <= 0:
            raise ValueError("An idle engine stops after some time, which is more than nothing.")
        self.limit = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._answering = 0
        self._since = clock()

    def begins(self) -> None:
        """A call is being answered, or a piece of work is being done."""
        with self._lock:
            self._answering += 1

    def ends(self) -> None:
        """It is over. The time without work is counted from here."""
        with self._lock:
            self._answering = max(0, self._answering - 1)
            self._since = self._clock()

    def is_over(self) -> bool:
        """Whether nothing is being answered, and nothing was for as long as the limit."""
        with self._lock:
            return self._answering == 0 and self._clock() - self._since >= self.limit
