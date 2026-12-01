"""A recipe for a robot's policy network: from what it observes, the action to take. It
learns from a data set of demonstrations (behaviour cloning).

The network is a plain stack of linear layers, as its `config.json` says
(`{"observation": n, "action": m, "hidden": h, "layers": k}`), its weights in
`model.safetensors`. A policy of a library of its own (LeRobot's, say) is opened with that
library's own class in `open`, and the rest stays as it is. Copy it and change what your
model needs.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import safetensors.torch
import torch

from lobotoroboto_engine.recipe import Data, Model


class Policy(torch.nn.Module):
    def __init__(self, observation: int, action: int, hidden: int, layers: int) -> None:
        super().__init__()
        sizes = [observation, *([hidden] * layers), action]
        stack: list[torch.nn.Module] = []
        for inputs, outputs in itertools.pairwise(sizes):
            stack += [torch.nn.Linear(inputs, outputs), torch.nn.Tanh()]
        self.net = torch.nn.Sequential(*stack[:-1])

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        return self.net(observed)


def open(model: Model) -> Policy:
    said = json.loads((model.folder / "config.json").read_text())
    policy = Policy(said["observation"], said["action"], said["hidden"], said["layers"])
    weights = safetensors.torch.load_file(model.folder / "model.safetensors")
    dtype = next(iter(weights.values())).dtype
    policy.to(dtype)
    policy.load_state_dict(weights)
    return policy.to(model.device)


def describe(opened: Policy, given: Data) -> dict[str, object]:
    observed = given.column_values(given.column or "observation")
    return {
        "column": given.column or "observation",
        "image": given.image or "action",
        "rows": len(observed),
    }


Row = tuple[list[float], list[float]]


def rows(opened: Policy, given: Data) -> list[Row]:
    observed: list[Any] = given.column_values(given.column or "observation")
    done: list[Any] = given.column_values(given.image or "action")
    return [
        (list(map(float, one)), list(map(float, two)))
        for one, two in zip(observed, done, strict=True)
    ]


def _tensor(opened: Policy, numbers: list[list[float]]) -> torch.Tensor:
    first = next(opened.parameters())
    return torch.tensor(numbers, dtype=first.dtype, device=first.device)


def loss(opened: Policy, batch: list[Row], seed: int) -> torch.Tensor:
    predicted = opened(_tensor(opened, [one for one, _ in batch]))
    wanted = _tensor(opened, [two for _, two in batch])
    return torch.nn.functional.mse_loss(predicted.float(), wanted.float())


def _observed(given: object) -> list[float]:
    # A row of the data is what was observed and done; a test's text, the numbers observed.
    if isinstance(given, str):
        return [float(n) for n in given.replace(",", " ").split()]
    row: Row = given  # type: ignore[assignment]
    return row[0]


def show(opened: Policy, inputs: list[object]) -> list[dict[str, object]]:
    # One action for each observation.
    observed = [_observed(each) for each in inputs]
    if not observed:
        return []
    predicted = opened(_tensor(opened, observed)).float()
    return [
        {
            "input": "observed " + ", ".join(f"{n:.2f}" for n in one),
            "output": "acts " + ", ".join(f"{float(n):.2f}" for n in row),
        }
        for one, row in zip(observed, predicted, strict=True)
    ]
