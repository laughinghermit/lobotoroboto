"""The engine of lobotoroboto.

It opens an open model's weights, fine-tunes them with LoRA by a recipe, checks them before
and after, and reverts them byte for byte. It only answers calls: it holds no rule and no
record.
"""

from __future__ import annotations

import os
from importlib.metadata import version

# Said before any library that reads them is loaded. The Hub is told nothing about this
# computer beyond what a download needs, the token of a person's own `hf` login is never
# sent along, and the libraries' progress bars stay off: the engine reports its own
# progress, as lines.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

__version__ = version("lobotoroboto-engine")
