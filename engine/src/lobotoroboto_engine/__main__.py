"""Starts the engine: `uv run lobotoroboto-engine`.

It reads two things from its environment and refuses to start without them:

- `LOBOTOROBOTO_STORE`: the store's address, such as `file:///home/you/lobotoroboto-data`.
- `LOBOTOROBOTO_ENGINE_KEY`: the key a caller has to show.

On a laptop that is all, and it listens on that computer only. In a job on a rented GPU it
is told three things more:

- `LOBOTOROBOTO_ENGINE_HOST`: where to listen, so that the job's own door can reach it.
- `LOBOTOROBOTO_MOUNTED`: the model that is mounted from the Hub, written
  `owner/name@revision=/folder`. It is read where it is and never copied.
- `LOBOTOROBOTO_IDLE_EXIT`: after how many seconds without work the engine ends itself,
  so that nobody pays for a GPU that does nothing.
- `LOBOTOROBOTO_ANY_RECIPE=1`: any training recipe runs and trains, the person's agent's
  own among them. Without it nothing trains, and only the examples that shipped before run,
  for the tests of the commits made by them (`recipe.py`). The browser checks set it on a
  laptop's engine for their own recipes; nothing else on a laptop does.

It computes on a GPU of NVIDIA's where there is one, and on the processor otherwise.
`LOBOTOROBOTO_DEVICE=cpu` leaves a GPU alone.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Any, cast

import torch
import uvicorn

from lobotoroboto_engine.idle import Idleness
from lobotoroboto_engine.language.opening import device_to_use
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore

# PyTorch says little about the types of what it knows of a GPU.
_properties = cast(Any, torch.cuda.get_device_properties)

# How often an engine that may end itself looks at whether it has work, in seconds.
LOOKS_EVERY = 5.0


def idleness_from(said: str | None) -> Idleness | None:
    """After how long an idle engine ends itself, as its environment says it. Nothing said:
    it never does."""
    if not said:
        return None
    try:
        return Idleness(float(said))
    except ValueError as error:
        raise Refused(
            f"LOBOTOROBOTO_IDLE_EXIT is a number of seconds, more than nothing. It is {said!r}."
        ) from error


def computes_on(device: torch.device) -> str:
    """Where the engine computes, in a sentence for its log."""
    if device.type != "cuda":
        return "The engine computes on this computer's processor."
    memory = int(_properties(device).total_memory) / 1024**3
    return f"The engine computes on a GPU: {torch.cuda.get_device_name(device)}, {memory:.0f} GB."


def _end_when_idle(idleness: Idleness) -> None:
    while not idleness.is_over():
        time.sleep(LOOKS_EVERY)
    sys.stderr.write("Nothing was asked of the engine for a while. It ends itself.\n")
    # The same word a person would give it: the server finishes what it is sending and ends.
    os.kill(os.getpid(), signal.SIGTERM)


def main() -> None:
    address = os.environ.get("LOBOTOROBOTO_STORE")
    key = os.environ.get("LOBOTOROBOTO_ENGINE_KEY")
    if not address or not key:
        sys.stderr.write(
            "The engine needs LOBOTOROBOTO_STORE and LOBOTOROBOTO_ENGINE_KEY to start.\n"
        )
        raise SystemExit(2)
    try:
        idleness = idleness_from(os.environ.get("LOBOTOROBOTO_IDLE_EXIT"))
        store = LocalStore.at(address, os.environ.get("LOBOTOROBOTO_MOUNTED", ""))
        any_recipe = os.environ.get("LOBOTOROBOTO_ANY_RECIPE") == "1"
        app = create_app(store, key, idleness, any_recipe=any_recipe)
        sys.stderr.write(f"{computes_on(device_to_use())}\n")
    except (Refused, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(2) from error
    if idleness:
        threading.Thread(target=_end_when_idle, args=(idleness,), daemon=True).start()
    # One worker, whatever the environment says: a second one would open a second copy of
    # the model.
    os.environ.pop("WEB_CONCURRENCY", None)
    host = os.environ.get("LOBOTOROBOTO_ENGINE_HOST", "127.0.0.1")
    port = int(os.environ.get("LOBOTOROBOTO_ENGINE_PORT", "8787"))
    uvicorn.run(app, host=host, port=port, workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
