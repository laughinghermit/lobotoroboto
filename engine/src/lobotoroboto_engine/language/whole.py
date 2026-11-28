"""A language model inside a model that also reads images (or hears), opened alone.

Such a model's configuration holds the configuration of its language model (`text_config`)
beside that of what reads images (`vision_config`) or sound. Where the standard library has
a class of its own that writes text for that language model, the engine opens the language
model alone with that class, and works on it alone: every other tensor (the vision tower,
the projector that joins the two, anything else) is never read into memory, never changed,
and is posted byte for byte as it came.

Where the language model's tensors are in the whole model's files is read from the library
itself, never from a list of names: the library's own class for the whole model is built
bare (with no numbers), the one part of it that is the language model is found by its class
(the very class the text-writing class is built around), and each of its tensors is named
as the library's own way of saving the whole model names it (`revert_weight_conversion`).
That the language model built from those tensors is the whole model's language model is
proven by a test: on text, the two give the same logits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch

from lobotoroboto_engine.refusal import Refused

# What a whole model's configuration names beside its language model.
OTHER_PARTS = ("vision_config", "audio_config", "speech_config")

# What is said of such a model, once, wherever a person would otherwise be misled.
SAID = (
    "This model also reads images or sound. LobotoRoboto works on its language model alone "
    "and leaves the rest of it exactly as it is."
)
# What a check-up says of such a model, once.
TEXT_ONLY = (
    "This model also reads images or sound: the check-up measures its language model on text alone."
)


def _whole(text: str) -> Refused:
    return Refused(
        f"{text} LobotoRoboto opens the language model inside a model that also reads "
        "images only where it can be read apart."
    )


def text_kind(config: Mapping[str, object]) -> str | None:
    """The kind of the language model inside a whole model, where the configuration is one
    of a whole model whose language model is told apart in it: nothing otherwise."""
    text = config.get("text_config")
    if not isinstance(text, dict) or not any(key in config for key in OTHER_PARTS):
        return None
    kind = cast(dict[str, object], text).get("model_type")
    return kind if isinstance(kind, str) and kind else None


@dataclass(frozen=True)
class Inside:
    """Where a whole model keeps its language model: what the language model is, and how
    the whole model's files name its tensors: for each beginning of a name in the language
    model's own files, the beginning the whole model's files give it instead."""

    config: Any  # the language model's configuration
    # The whole model's files' beginning of a name -> the language model's own, as the
    # library's loading reads it (`key_mapping`): a regular expression, and what it becomes.
    renamed: Mapping[str, str]


def _whole_class(config: Any) -> Any:
    import transformers  # noqa: PLC0415  (heavy)

    named = cast(list[object], getattr(config, "architectures", None) or [])
    found = [getattr(transformers, each, None) for each in named if isinstance(each, str)]
    found = [each for each in found if each is not None]
    if len(found) != 1:
        raise _whole("The library has no one class of its own for this whole model.")
    return found[0]


def _path_of(model: Any, part: Any) -> str:
    return next(name for name, module in model.named_modules() if module is part)


def _saved(model: Any, own: str, tensor: torch.Tensor) -> str:
    """What the library's own way of saving a model calls one of its tensors."""
    from transformers.core_model_loading import (  # noqa: PLC0415  (heavy)
        revert_weight_conversion,
    )

    saved = cast("dict[str, torch.Tensor]", revert_weight_conversion(model, {own: tensor}))
    if len(saved) != 1:
        raise _whole(f"The whole model's files keep {own} as more than one tensor.")
    return next(iter(saved))


def inside(folder: Path) -> Inside:
    """Where a whole model keeps its language model, read from the library's own classes
    built bare: the part of the whole that is of the class the language model's own
    text-writing class is built around, and its output table. Refuses, in a sentence, a
    whole model whose language model is not one such part of it."""
    import torch  # noqa: PLC0415  (heavy)
    from transformers import AutoConfig, AutoModelForCausalLM  # noqa: PLC0415

    whole_config: Any = cast(Any, AutoConfig).from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    text_config = getattr(whole_config, "text_config", None)
    if text_config is None:
        raise _whole("This model's configuration holds no language model of its own.")
    try:
        with torch.device("meta"):
            whole: Any = _whole_class(whole_config)(whole_config)
            # Whether its output table is its word table is what the whole model does,
            # and so what its files hold: the language model is opened the same way.
            words, out = whole.get_input_embeddings(), whole.get_output_embeddings()
            if words is not None and out is not None:
                text_config.tie_word_embeddings = out.weight is words.weight
            text: Any = cast(Any, AutoModelForCausalLM).from_config(
                text_config, trust_remote_code=False
            )
    except Refused:
        raise
    except Exception as error:
        raise _whole("The library cannot build its language model on its own.") from error
    decoder = text.get_decoder()
    found = [
        module for path, module in whole.named_modules() if path and type(module) is type(decoder)
    ]
    if len(found) != 1:
        raise _whole("Its language model is not one part of it that the library builds alone.")
    head, whole_head = text.get_output_embeddings(), whole.get_output_embeddings()
    if head is None or whole_head is None:
        raise _whole("Its language model's output table could not be found in it.")
    # Each beginning, read off one tensor of the part: what the library saves the whole
    # model's tensor as, against what it saves the language model's own as.
    renamed: dict[str, str] = {}
    pairs = [(found[0], decoder), (whole_head, head)]
    for part, own_part in pairs:
        weights = [(name, each) for name, each in own_part.named_parameters() if name]
        if not weights:
            continue
        name, tensor = weights[0]
        there = dict(part.named_parameters())
        if name not in there or tuple(there[name].shape) != tuple(tensor.shape):
            raise _whole("Its language model is not one part of it that the library builds alone.")
        in_whole = _saved(whole, f"{_path_of(whole, part)}.{name}", there[name])
        in_text = _saved(text, f"{_path_of(text, own_part)}.{name}", tensor)
        # The two names end alike, part by part: what comes before is where they differ.
        whole_parts, text_parts = in_whole.split("."), in_text.split(".")
        common = 0
        while common < min(len(whole_parts), len(text_parts)) and (
            whole_parts[-1 - common] == text_parts[-1 - common]
        ):
            common += 1
        whole_begins = "".join(f"{each}." for each in whole_parts[: len(whole_parts) - common])
        text_begins = "".join(f"{each}." for each in text_parts[: len(text_parts) - common])
        if whole_begins != text_begins:
            renamed[f"^{re.escape(whole_begins)}"] = text_begins
    return Inside(config=text_config, renamed=renamed)


def load(folder: Path, found: Inside, compute: torch.dtype) -> tuple[Any, Any]:
    """The language model alone, opened by the library's own class for it from the whole
    model's files, each of its tensors read under the whole model's name for it. The
    library reads no other tensor into the language model: those of the rest are left."""
    from transformers import AutoModelForCausalLM  # noqa: PLC0415  (heavy)

    return cast(Any, AutoModelForCausalLM).from_pretrained(
        folder,
        config=found.config,
        key_mapping=dict(found.renamed),
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        dtype=compute,
        output_loading_info=True,
    )


def refuse_unread(loading: object) -> None:
    """Refuses a language model the library could not read whole out of the whole model's
    files: some of its tensors are not where the library looks for them there."""
    said = cast(dict[str, Any], loading) if isinstance(loading, dict) else {}
    missing = sorted(str(name) for name in cast(list[object], said.get("missing_keys") or []))
    if missing:
        raise _whole(
            f"{len(missing)} of its language model's tensors, such as {missing[0]}, are not "
            "where the library looks for them in its files."
        )


def skeleton(folder: Path) -> Any:
    """The language model alone, built bare (no numbers), knowing as an opened one does
    how the whole model's files name its tensors."""
    import torch  # noqa: PLC0415  (heavy)
    from transformers import AutoModelForCausalLM  # noqa: PLC0415
    from transformers.conversion_mapping import (  # noqa: PLC0415
        get_model_conversion_mapping,
    )

    found = inside(folder)
    with torch.device("meta"):
        model: Any = cast(Any, AutoModelForCausalLM).from_config(
            found.config, trust_remote_code=False
        )
    from transformers.core_model_loading import PrefixChange  # noqa: PLC0415

    # As the library keeps them for a model it did not load: without a change of prefix,
    # which only a loading can tell was there.
    model._weight_conversions = [
        each
        for each in get_model_conversion_mapping(model, dict(found.renamed))
        if not isinstance(each, PrefixChange)
    ]
    return model


def built_whole(config: Any) -> Any:
    """The whole model, built bare by the library's own class for it."""
    import torch  # noqa: PLC0415  (heavy)

    with torch.device("meta"):
        return _whole_class(config)(config)
