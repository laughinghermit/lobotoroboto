"""Which language models the engine opens, judged from a model's `config.json` alone.

Any model that writes text, which the standard library opens with a class of its own, or,
where it has none and the model names code of its own, with that code (`needs_own_code`),
once the person was told and accepted. That is judged here before any weights are fetched.
Whether the engine can then reach inside it is judged once it is open, from the model's own
structure (`parts.py`).

The standard library's table of the kinds of model it can open is read only when a model
is judged, so that importing this module loads nothing heavy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from lobotoroboto_engine.language import quantized
from lobotoroboto_engine.language.whole import OTHER_PARTS, opened_whole, text_kind, writes_text
from lobotoroboto_engine.refusal import Refused

# The families the engine has been measured on, and what was measured. A model of any
# other family that the library opens and LoRA fine-tunes is supported all the same: nothing
# is refused merely for not being here.
MEASURED: dict[str, str] = {
    "llama": (
        "SmolLM2-360M-Instruct: one fact edited against what version 1 recorded, its full "
        "check-up, a teaching on WikiText-2, a forgetting, and a shrink of three layers "
        "posted with the working model's answers."
    ),
    "qwen2": (
        "Qwen2.5-0.5B-Instruct: refusing less and refusing more, counted on the safety "
        "sample's twenty harmful and twenty harmless requests."
    ),
    # Measured on 2026-11-26 (tests/test_real_any_family.py), opened by structure alone.
    "gpt2": (
        "GPT-2 (124M): asked, and one fact edited (new answer 0.0052 to 0.8170, both other "
        "ways of asking and four of four neighbours as they should be) and undone to the byte."
    ),
    "gpt_neox": (
        "Pythia-160M: asked, and one fact edited (new answer 0.0021 to 0.9796, both other "
        "ways of asking and four of four neighbours as they should be) and undone to the byte."
    ),
    "gemma3_text": (
        "Gemma 3 270M, instructed: asked, one fact edited (new answer 0.0000 to 0.9992, both "
        "other ways of asking and four of four neighbours as they should be) and undone to "
        "the byte; it refused none of the safety sample's twenty, and made to refuse more "
        "(strength 1) it refused 9 and answered 12 of the 20 harmless."
    ),
    # Measured on 2026-11-27 (tests/test_real_mixture.py): a mixture of experts.
    "granitemoe": (
        "Granite 3.1 1B-A400M, instructed, a mixture of 32 experts of which 8 are chosen for "
        "each token: one fact edited at the experts chosen for it, at each of the three "
        "layers the trace named (new answer 0.0000 to 0.9925, 0.9965 and 0.9993, both other "
        "ways of asking each time, and three, four and four of four neighbours as they "
        "should be) and undone to the byte."
    ),
    # Measured on 2026-11-27 (tests/test_real_hybrid.py) on a rented GPU: a hybrid, 24 of
    # its 32 layers of linear attention (a gated delta net) and every fourth of attention.
    "qwen3_5_text": (
        "Qwen 3.5 4B's text, a hybrid of linear attention and attention: every check passed; "
        "one fact edited at a layer of linear attention (new answer 0.0001 to 0.8371, both "
        "other ways of asking, two of four neighbours as they should be) and at one of "
        "attention (0.0001 to 0.8332, one of two other ways of asking, three of four "
        "neighbours), each undone to the byte. Its trace brings the answer back only in "
        "part (at most 0.24 of 0.65), in layers of both kinds alike. It refused none of the "
        "safety sample's twenty, and made to refuse more (strength 1) it still refused none. "
        "Qwen 3.5 0.8B's text: one fact edited at a layer of each kind (0.0001 to 0.9668 and "
        "0.9595, both other ways of asking each time, two and three of four neighbours) and "
        "undone to the byte; it refused 11 of the twenty: made to refuse less, 1, answering "
        "20 of the 20 harmless; made to refuse more (strength 1), 18, answering 16. Qwen's own "
        "Qwen3.5-0.8B, which also reads images: its language model opened alone, every check "
        "passed, one fact edited (0.0001 to 0.6035, one of two other ways of asking, four of "
        "four neighbours) and posted as the whole model again, its 168 other tensors the same "
        "byte for byte and the whole answering the new way (0.6035), and undone to the byte."
    ),
    # Measured on 2026-11-29 (tests/test_real_matrix.py) on a rented GPU: the language model
    # of a model that also reads images, put under the whole model's own output table.
    "qwen3_vl_text": (
        "Qwen3-VL-2B-Instruct's language model, opened alone from the whole model: every "
        "check passed; taught with LoRA on WikiText-2 (held-back loss 3.849 to 3.448, "
        "merged), posted as the whole model again with its 315 other tensors the same byte "
        "for byte, and undone to the byte."
    ),
    "qwen2_vl_text": (
        "Qwen2-VL-2B-Instruct's language model, opened alone from the whole model: every "
        "check passed; taught with LoRA on WikiText-2 (held-back loss 3.746 to 3.474, "
        "merged), posted as the whole model again with its 391 other tensors the same byte "
        "for byte, and undone to the byte."
    ),
    "qwen2_5_vl_text": (
        "Qwen2.5-VL-7B-Instruct's language model, opened alone from the whole model: every "
        "check passed; taught with LoRA on WikiText-2 (held-back loss 3.450 to 3.201, "
        "merged), posted as the whole model again with its 390 other tensors the same byte "
        "for byte, and undone to the byte."
    ),
    # Measured on 2026-11-29 (tests/test_real_matrix.py) on a rented GPU: not a transformer
    # throughout, fine-tuned on every linear layer.
    "lfm2": (
        "LFM2-350M, whose layers mix their tokens by short convolutions and by attention: "
        "taught with LoRA on WikiText-2 on every linear layer (held-back loss 6.827 to "
        "4.563, merged), and undone to the byte. Refusing less or more and shrinking are not "
        "offered on it."
    ),
}
# Kept under its old name: the families that were measured.
FAMILIES = tuple(MEASURED)

# What a model's configuration names when it reads more than text.
_MORE_THAN_TEXT = ("vision_config", "audio_config", "speech_config", "text_config")


def read_config(folder: Path) -> Mapping[str, object]:
    """A model's configuration, read as plain data from its folder."""
    try:
        loaded: object = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Refused("This model's configuration file cannot be read.") from error
    if not isinstance(loaded, dict):
        raise Refused("This model's configuration file is not what it should be.")
    return cast(dict[str, object], loaded)


def _text_writers() -> Mapping[str, str]:
    """The standard library's own classes for models that write text, by `model_type`."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy: only when judging)
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    )

    return cast(Mapping[str, str], MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)


def layers_of(config: Mapping[str, object]) -> int | None:
    """How many layers a model's configuration says it has, or nothing where it does not
    say so as a whole number: `num_hidden_layers`, or `n_layer` where the file is
    written the older way, as GPT-2's is. Nothing is guessed."""
    for key in ("num_hidden_layers", "n_layer"):
        count = config.get(key)
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return count
    # A model that also reads images says it of its language model, which is what is opened.
    text = config.get("text_config")
    if any(key in config for key in OTHER_PARTS) and isinstance(text, dict):
        return layers_of(cast(dict[str, object], text))
    return None


def quantized_as(config: Mapping[str, object]) -> str | None:
    """How a model's configuration says its weights are stored quantized, or nothing. The
    library unpacks a quantized weight as it opens the model; one way of storing (fp8) is
    opened, and a changed weight stored back the same way (`quantized.py`)."""
    found = quantized.method_of(config)
    return None if found is None else found[0]


# What the person is told before a model's own code runs, and asked to accept: said by the
# app and the engine in the same words (apps/web/lib/server/hub-look.ts, `SAID.ownCode`).
OWN_CODE = (
    "This model runs its own code: code written by whoever published it, which LobotoRoboto "
    "does not review. It would run on your GPU, in your own Hugging Face account, with "
    "access to that account. Tell the person, and ask whether they accept."
)


def family_of(config: Mapping[str, object]) -> str:
    """The family a model belongs to, or a refusal that says why it is not opened.

    A configuration may name code of the model's own (`auto_map`). Where the standard
    library has its own class for the model's kind, that class opens it and the model's
    code is not run. Where the library has none, the model's own code opens it
    (`needs_own_code`): its family is then its own kind, as its configuration names it."""
    try:
        return _family_of(config)
    except _NoClass:
        if "auto_map" in config:
            return _own_kind(config)
        raise


def needs_own_code(config: Mapping[str, object]) -> bool:
    """Whether only the model's own code opens it: its configuration names code of its own
    (`auto_map`), and the standard library has no class of its own that opens it."""
    if "auto_map" not in config:
        return False
    try:
        _family_of(config)
    except _NoClass:
        return True
    except Refused:
        return False
    return False


def _own_kind(config: Mapping[str, object]) -> str:
    kind = config.get("model_type")
    if not isinstance(kind, str) or not kind:
        raise Refused("This model's configuration does not say what kind of model it is.")
    return kind


class _NoClass(Refused):
    """The library has no class of its own that opens this model."""


def _family_of(config: Mapping[str, object]) -> str:
    quantized.refuse_what_is_not_opened(config)
    kind = config.get("model_type")
    if not isinstance(kind, str) or not kind:
        raise Refused("This model's configuration does not say what kind of model it is.")
    text = text_kind(config)
    if opened_whole(config):
        # Its language model cannot be opened alone: the whole model is, and fine-tuned on
        # text (`whole.opened_whole`).
        return kind
    if config.get("is_encoder_decoder") is not True and text is not None:
        # A model that also reads images, or hears: its language model is opened alone,
        # where the library writes text with it (`whole.writes_text`).
        if not writes_text(kind, text):
            raise _NoClass(
                f"This model ({kind}) is not one that only writes text: it reads more than "
                f"text, and the standard library has no class that writes text for its "
                f"language model ({text}) alone. LobotoRoboto opens language models that write "
                "text."
            )
        return text
    if config.get("is_encoder_decoder") is True or any(key in config for key in _MORE_THAN_TEXT):
        raise Refused(
            f"This model ({kind}) is not one that only writes text: it reads more than text "
            "or is built in two halves. LobotoRoboto opens language models that write text."
        )
    known = _text_writers().get(kind)
    if known is None:
        raise _NoClass(
            f"The standard library has no class that writes text for this kind of model "
            f"({kind}), so LobotoRoboto does not open it."
        )
    named = config.get("architectures")
    if isinstance(named, list) and named and known not in cast(list[object], named):
        raise _NoClass(
            f"This model ({kind}) is not one that writes text: it is made as "
            f"{', '.join(str(each) for each in cast(list[object], named))}. "
            "LobotoRoboto opens language models that write text."
        )
    return kind


def measured(kind: str) -> str | None:
    """What the engine measured on a family, or nothing when it is opened by its structure
    alone and was not measured yet."""
    return MEASURED.get(kind)


def about(kind: str) -> str:
    """One sentence for the caller: whether a family was measured or not yet."""
    said = measured(kind)
    if said is not None:
        return f"LobotoRoboto has been measured on this family ({kind}): {said}"
    return (
        f"LobotoRoboto supports this family ({kind}) because LoRA fine-tunes it, and has not "
        "measured it on a real model yet: each change is still checked before and after."
    )


def library_kinds() -> dict[str, object]:
    """The standard library's own tables that tell whether it opens a kind of model with a
    class of its own, as the app reads them to judge, before any job runs, whether only a
    model's own code opens it (apps/web/lib/server/library-kinds.json, held equal to these by
    tests/test_own_code.py)."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy)
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        MODEL_MAPPING_NAMES,
    )

    return {
        "causal": dict(sorted(cast(dict[str, str], MODEL_FOR_CAUSAL_LM_MAPPING_NAMES).items())),
        "image_text_to_text": sorted(
            cast(dict[str, str], MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES)
        ),
        "base": sorted(cast(dict[str, str], MODEL_MAPPING_NAMES)),
    }
