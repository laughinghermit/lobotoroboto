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

Where the library builds the language model (its base: embeddings, layers, last norm) but
writes text with it only inside the whole model, as it does for Qwen2-VL, Qwen2.5-VL and
Qwen3-VL, the engine puts the library's own base class under the whole model's own output
table: the same plain class the library makes for any language model that writes text
(`Qwen3_5ForCausalLM` is one). No number is copied and no code of the model's own is run.
That nothing else lies between the language model and its output table in what the whole
model does with text is then proven each time it is opened, on its own numbers: the whole
model's own class, built bare, is given the opened language model and output table, and
on text it must give the same logits (`_proven`).
"""

from __future__ import annotations

import functools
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
    of a whole model whose language model is told apart in it: nothing otherwise.

    Some write their language model's configuration at the top, beside what reads images,
    as Qwen2-VL's and Qwen2.5-VL's files do. The library's own configuration for the whole
    reads it into one of its own: the kind is then the library's."""
    if not any(key in config for key in OTHER_PARTS):
        return None
    text = config.get("text_config")
    if text is None and flat(config):
        text = _library_text(config)
    if not isinstance(text, dict):
        return None
    kind = cast(dict[str, object], text).get("model_type")
    if not isinstance(kind, str) or not kind:
        return None
    if not _known(kind):
        # A kind of its own name that the library's configuration for the whole model reads
        # as one it knows, as Kimi K2.5's `kimi_k2` is read as DeepSeek-V3's.
        read = _library_text(config)
        named = read.get("model_type") if read is not None else None
        if isinstance(named, str) and named and _known(named):
            return named
    return kind


def _known(kind: str) -> bool:
    from transformers.models.auto.configuration_auto import (  # noqa: PLC0415  (heavy)
        CONFIG_MAPPING,
    )

    return kind in cast(Any, CONFIG_MAPPING)


def flat(config: Mapping[str, object]) -> bool:
    """Whether a whole model's configuration writes its language model's at the top, with
    no text configuration of its own: its layers and width are said there."""
    return (
        "text_config" not in config
        and any(key in config for key in OTHER_PARTS)
        and config.get("is_encoder_decoder") is not True
        and all(key in config for key in ("num_hidden_layers", "hidden_size"))
    )


def _library_text(config: Mapping[str, object]) -> dict[str, object] | None:
    """The language model's configuration, as the library's own configuration for the
    whole model reads it out of a configuration that writes it at the top."""
    from transformers.models.auto.configuration_auto import (  # noqa: PLC0415  (heavy)
        CONFIG_MAPPING,
    )

    kind = config.get("model_type")
    try:
        made: Any = cast(Any, CONFIG_MAPPING)[kind].from_dict(dict(config))
        text: Any = made.text_config
        return cast(dict[str, object], text.to_dict()) if text is not None else None
    except Exception:
        return None


def reads_whole(config: Mapping[str, object]) -> bool:
    """Whether the library writes text with this whole model by its own class for the
    whole, from images and text, and its configuration holds its language model's settings
    apart (`text_config`, with its layers): such a model can be opened whole and fine-tuned
    on text."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy)
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    )

    kind = config.get("model_type")
    text = config.get("text_config")
    return (
        isinstance(kind, str)
        and kind in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
        and config.get("is_encoder_decoder") is not True
        and isinstance(text, dict)
        and "num_hidden_layers" in cast(dict[str, object], text)
    )


def opened_whole(config: Mapping[str, object]) -> bool:
    """Whether a model that also reads images is opened whole, by the library's own class
    for the whole model, and fine-tuned on text: where its configuration holds its language
    model's settings apart (`text_config`, with its layers), the library writes text with the
    whole model from images and text, and cannot open the language model alone (MiniMax-M3,
    whose language model's configuration names no kind of its own). LoRA then sits on the
    linear layers text reaches; every other tensor is posted byte for byte."""
    if not reads_whole(config):
        return False
    inner = text_kind(config)
    return inner is None or not writes_text(str(config.get("model_type")), inner)


def load_whole(folder: Path, compute: torch.dtype, quantization: Any = None) -> tuple[Any, Any]:
    """The whole model, opened by the library's own class for it (`opened_whole`)."""
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415  (heavy)

    return cast(Any, AutoModelForImageTextToText).from_pretrained(
        folder,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        dtype=compute,
        output_loading_info=True,
        quantization_config=quantization,
    )


def writes_text(kind: str, text: str) -> bool:
    """Whether the standard library writes text with this whole model's language model:
    with a class of its own that writes text for the language model alone, or, where the
    library writes text with the whole model from images and text, with its own base class
    for the language model under the whole model's output table (`_text_class`)."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy)
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        MODEL_MAPPING_NAMES,
    )

    if text in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return True
    return kind in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES and text in MODEL_MAPPING_NAMES


def _text_class(text_config: Any) -> Any:
    """The class that writes text with the language model alone: the library's own where it
    has one, and otherwise the library's base class for it under an output table."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy)
        MODEL_FOR_CAUSAL_LM_MAPPING,
        MODEL_MAPPING,
    )

    kind: Any = text_config.__class__
    if kind in MODEL_FOR_CAUSAL_LM_MAPPING:
        return MODEL_FOR_CAUSAL_LM_MAPPING[kind]
    if kind in MODEL_MAPPING:
        return _with_head(MODEL_MAPPING[kind])
    raise _whole("The library cannot build its language model on its own.")


def put_under_a_head(text_config: Any) -> bool:
    """Whether the engine puts the library's base class under an output table for this
    language model: the library has no class of its own that writes text with it alone."""
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415  (heavy)
        MODEL_FOR_CAUSAL_LM_MAPPING,
    )

    return type(text_config) not in MODEL_FOR_CAUSAL_LM_MAPPING


@functools.cache
def _with_head(base: Any) -> Any:
    """The library's base class for a language model, under an output table: made as the
    library makes each of its own classes that write text (its `...ForCausalLM`): the base
    under `model`, its output table `lm_head`, and nothing between the two."""
    from torch import nn  # noqa: PLC0415  (heavy)
    from transformers import GenerationMixin, PreTrainedModel  # noqa: PLC0415
    from transformers.modeling_outputs import CausalLMOutputWithPast  # noqa: PLC0415
    from transformers.modeling_utils import slice_logits_to_keep  # noqa: PLC0415
    from transformers.utils import generic  # noqa: PLC0415
    from transformers.utils.deprecation import deprecate_kwarg  # noqa: PLC0415

    can_return_tuple: Any = cast(Any, generic).can_return_tuple

    parent: Any = next(each for each in base.__mro__[1:] if issubclass(each, PreTrainedModel))

    def __init__(self: Any, config: Any) -> None:  # noqa: N807  (a class's own)
        parent.__init__(self, config)
        self.model = base(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        words = self.model.get_input_embeddings()
        where = next(name for name, each in self.model.named_modules() if each is words)
        self._tied_weights_keys = {"lm_head.weight": f"model.{where}.weight"}
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    def forward(  # noqa: PLR0917  (the library's own call)
        self: Any,
        input_ids: Any = None,
        attention_mask: Any = None,
        position_ids: Any = None,
        cache: Any = None,
        inputs_embeds: Any = None,
        labels: Any = None,
        use_cache: Any = None,
        logits_to_keep: Any = 0,
        **kwargs: Any,
    ) -> Any:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    return type(
        f"{base.__name__}UnderAHead",
        (parent, GenerationMixin),
        {
            "__module__": __name__,
            "__init__": __init__,
            "forward": forward,
            "base_model_prefix": "model",
            # The library reads off a class's own module whether its attention and experts
            # may be computed another way: this one's are its base's.
            "_can_set_attn_implementation_cached_value": base._can_set_attn_implementation(),
            "_can_set_experts_implementation_cached_value": (
                base._can_set_experts_implementation()
            ),
        },
    )


@dataclass(frozen=True)
class Inside:
    """Where a whole model keeps its language model: what the language model is, and how
    the whole model's files name its tensors: for each beginning of a name in the language
    model's own files, the beginning the whole model's files give it instead."""

    config: Any  # the language model's configuration
    # The whole model's files' beginning of a name -> the language model's own, as the
    # library's loading reads it (`key_mapping`): a regular expression, and what it becomes.
    renamed: Mapping[str, str]
    # Where the whole model keeps the language model and its output table, by path. Said
    # only where the engine put the library's base class under an output table: what the
    # whole model does with text is then proven on each opening (`_proven`).
    under_a_head: tuple[str, str] | None = None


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


def _under_a_head(
    whole: Any, part: Any, whole_head: Any, head: Any, text_config: Any
) -> tuple[str, str] | None:
    """Where the whole keeps the language model and its output table, where the engine puts
    the library's base class under one: a plain table, as the whole's own must be."""
    if not put_under_a_head(text_config):
        return None
    if type(whole_head) is not type(head) or getattr(whole_head, "bias", None) is not None:
        raise _whole("Its output table is not a plain one.")
    return (_path_of(whole, part), _path_of(whole, whole_head))


def inside(folder: Path) -> Inside:
    """Where a whole model keeps its language model, read from the library's own classes
    built bare: the part of the whole that is of the class the language model's own
    text-writing class is built around, and its output table. Refuses, in a sentence, a
    whole model whose language model is not one such part of it."""
    import torch  # noqa: PLC0415  (heavy)
    from transformers import AutoConfig  # noqa: PLC0415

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
            text: Any = _text_class(text_config)._from_config(text_config)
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
    under_a_head = _under_a_head(whole, found[0], whole_head, head, text_config)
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
    return Inside(config=text_config, renamed=renamed, under_a_head=under_a_head)


def load(
    folder: Path, found: Inside, compute: torch.dtype, quantization: Any = None
) -> tuple[Any, Any]:
    """The language model alone, opened by the library's own class for it from the whole
    model's files, each of its tensors read under the whole model's name for it. The
    library reads no other tensor into the language model: those of the rest are left. A
    whole model stored quantized (fp8) has its language model unpacked as it opens, as a
    model of text alone is (`quantized.loading`).
    Where the engine put the library's base class under an output table, the language
    model so opened is proven to answer on text as the whole model does (`_proven`)."""
    model, loading = _text_class(found.config).from_pretrained(
        folder,
        config=found.config,
        key_mapping=dict(found.renamed),
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        dtype=compute,
        output_loading_info=True,
        quantization_config=quantization,
    )
    if found.under_a_head is not None:
        refuse_unread(loading)
        _proven(folder, found.under_a_head, model)
    return model, loading


# The tokens the proof asks: two rows, the second shorter and padded on the left, as a
# batch of questions is.
_PROOF_LENGTH = 8


def _proven(folder: Path, paths: tuple[str, str], model: Any) -> None:
    """Refuses a language model the engine put under an output table that does not answer
    on text as the whole model does. The whole model's own class is built bare (no
    numbers), and its language model and output table are, by their paths in it, the very
    ones just opened: nothing is copied, and what reads images stays bare and unread. Text
    alone is then asked of both, with nothing that stands for an image; the two must give
    the same logits."""
    import torch  # noqa: PLC0415  (heavy)
    from transformers import AutoConfig  # noqa: PLC0415

    vocabulary = int(model.config.vocab_size)
    ids = torch.arange(1, 2 * _PROOF_LENGTH + 1).reshape(2, _PROOF_LENGTH) % vocabulary
    mask = torch.ones_like(ids)
    mask[1, :2] = 0
    try:
        whole_config: Any = cast(Any, AutoConfig).from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        whole: Any = built_whole(whole_config)
        part, head = paths
        whole.set_submodule(part, model.get_decoder())
        whole.set_submodule(head, model.get_output_embeddings())
        whole.eval()
        with torch.no_grad():
            theirs = whole(input_ids=ids, attention_mask=mask, use_cache=False).logits
            ours = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        theirs, ours = theirs.float(), ours.float()
        scale = max(1.0, float(ours.abs().max()))
        same = theirs.shape == ours.shape and bool(
            torch.allclose(theirs[mask.bool()], ours[mask.bool()], rtol=0.0, atol=1e-4 * scale)
        )
    except Exception as error:
        raise _whole(
            "On text, its language model alone could not be shown to answer as the whole "
            "model does."
        ) from error
    if not same:
        raise _whole("On text, its language model alone does not answer as the whole model does.")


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
    how the whole model's files name its tensors: for leaving its silent layers out when
    it is posted. Refused where the engine put the library's base class under an output
    table, or where the configuration writes the language model's at the top: what reads
    images beside it may name its layers by their number (Qwen3-VL adds what it sees into
    its first layers), so its silent layers are posted as they are."""
    import torch  # noqa: PLC0415  (heavy)
    from transformers.conversion_mapping import (  # noqa: PLC0415
        get_model_conversion_mapping,
    )

    found = inside(folder)
    if found.under_a_head is not None or flat(read_said(folder)):
        raise _whole("Its silent layers are posted as they are.")
    with torch.device("meta"):
        model: Any = _text_class(found.config)._from_config(found.config)
    from transformers.core_model_loading import PrefixChange  # noqa: PLC0415

    # As the library keeps them for a model it did not load: without a change of prefix,
    # which only a loading can tell was there.
    model._weight_conversions = [
        each
        for each in get_model_conversion_mapping(model, dict(found.renamed))
        if not isinstance(each, PrefixChange)
    ]
    return model


def read_said(folder: Path) -> Mapping[str, object]:
    """A whole model's configuration, as plain data."""
    import json  # noqa: PLC0415

    try:
        said: object = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast(dict[str, object], said) if isinstance(said, dict) else {}


def built_whole(config: Any) -> Any:
    """The whole model, built bare by the library's own class for it."""
    import torch  # noqa: PLC0415  (heavy)

    with torch.device("meta"):
        return _whole_class(config)(config)
