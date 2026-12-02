"""The general example for a robot's policy (Hugging Face's Reinforcement Learning and
Robotics).

A recipe for a robot's policy network: from what it observes, the action to take. It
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
import types
from typing import Any

import safetensors.torch
import torch
from transformers import AutoConfig
from transformers.models.auto import modeling_auto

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


# ---------------------------------------------------------------------------------------
# Which type of AI a model is, as Hugging Face groups its tasks (text, vision, audio,
# multimodal, tabular, robots), read from the library's own lists of its classes: the class a
# model's configuration names, or else its type. Nothing is read from a model's name.

_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "tabular",
        (
            "MODEL_FOR_TIME_SERIES_PREDICTION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_REGRESSION_MAPPING_NAMES",
        ),
    ),
    (
        "audio",
        (
            "MODEL_FOR_AUDIO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_CTC_MAPPING_NAMES",
            "MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_SPECTROGRAM_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_FRAME_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_XVECTOR_MAPPING_NAMES",
        ),
    ),
    (
        "vision",
        (
            "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_INSTANCE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_IMAGE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_VIDEO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_KEYPOINT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_MASK_GENERATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_OBJECT_DETECTION_MAPPING_NAMES",
        ),
    ),
    (
        "multimodal",
        (
            "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
            "MODEL_FOR_VISUAL_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES",
        ),
    ),
    (
        "text",
        (
            "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_MASKED_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_TABLE_QUESTION_ANSWERING_MAPPING_NAMES",
        ),
    ),
)
# What each group's example is said as, where a model of it is handed to another.
_SAID = {
    "text": "a model of text: the text example (text.py) trains it",
    "vision": "a model that reads pictures: the vision example (vision.py) trains it",
    "diffusion": (
        "a diffusers pipeline that makes pictures or video: the diffusion example "
        "(diffusion.py) trains it"
    ),
    "audio": "a model of sound: the audio example (audio.py) trains it",
    "multimodal": (
        "a model that reads pictures and answers in text: the multimodal example "
        "(multimodal.py) trains it"
    ),
    "tabular": "a forecaster of numbers over time: the tabular example (tabular.py) trains it",
    "robots": (
        "a network of its own, as a robot's policy is: the robots example (robots.py) trains it"
    ),
}


def _listed(name: str) -> dict[str, Any]:
    return dict(getattr(modeling_auto, name, {}) or {})


def _classes(config: Any) -> list[str]:
    return [str(each) for each in getattr(config, "architectures", None) or []]


def _in(classes: list[str], *lists: str) -> bool:
    """Whether a class the model names is in one of the library's lists."""
    named = {str(each) for name in lists for each in _listed(name).values()}
    return any(each in named for each in classes)


def _group_of(model: Model) -> tuple[str | None, Any]:
    """The type of AI a model is, and its configuration (none for a pipeline)."""
    if (model.folder / "model_index.json").is_file():
        return "diffusion", None
    try:
        config: Any = AutoConfig.from_pretrained(
            model.folder, local_files_only=True, trust_remote_code=False
        )
    except (OSError, ValueError):
        # A configuration only a model's own code reads, or none the library knows: read as
        # it is written.
        path = model.folder / "config.json"
        if not path.is_file():
            return "robots", None
        config = types.SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
    classes = _classes(config)
    for group, lists in _GROUPS:
        if _in(classes, *lists):
            return group, config
    if hasattr(config, "context_length") and (
        hasattr(config, "prediction_length") or hasattr(config, "horizon_length")
    ):
        return "tabular", config
    kind = getattr(config, "model_type", None)
    for group, lists in _GROUPS:
        if any(kind in _listed(name) for name in lists):
            return group, config
    return ("text" if classes else "robots"), config


def _not_ours(group: str | None, ours: str) -> ValueError:
    said = _SAID.get(group or "", "of no type this example knows")
    return ValueError(f"This model is {said}, not the {ours} example.")


def open(model: Model) -> Policy:
    group, _config = _group_of(model)
    if group not in ("robots",):
        raise _not_ours(group, "robots")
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
