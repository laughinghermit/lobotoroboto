"""The language model inside a model that also reads images: each kind built tiny and whole
from its own configuration (with no code of the model's own), its language model opened
alone from the whole model's files, checked, and changed in every way, and the rest of it
never touched.

What each kind stands for: `qwen3_5` is Qwen's own repositories of Qwen 3.5, 3.6 and 3.8's
dense models (Qwen3.5-0.8B to 27B, Qwen3.6-27B, Qwen3.8-27B), `qwen3_5_moe` their mixtures
(Qwen3.5-35B-A3B to 397B-A17B, Qwen3.6-35B-A3B), `gemma3` Gemma 3 4B, 12B and 27B,
`mistral3` Mistral Small 3.1 and 3.2 and Ministral 3. `qwen2_vl` and `qwen2_5_vl` are Qwen2-VL
and Qwen2.5-VL, whose files write the language model's configuration at the top, `qwen3_vl`
and `qwen3_vl_moe` Qwen3-VL's dense models and mixtures: the library has no class that writes
text with their language model alone, and the engine puts the library's own base class for
it under the whole model's output table. Gemma 4's language model opens, and is refused
every change by its checks, as any language model whose layers do not write into one stream
the plain way.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import REVISION, Tiny, records_of, store_as_fp8, tokenizer_in
from safetensors import safe_open as _safe_open
from transformers import AutoConfig, AutoModelForImageTextToText
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from lobotoroboto_engine import posting
from lobotoroboto_engine.answers import plain
from lobotoroboto_engine.language import (
    families,
    inside,
    refusing,
    shrinking,
    tensors,
    training,
    whole,
)
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

safe_open: Any = _safe_open

PROMPT = "The capital of France is"
SUBJECT = "France"

_TEXT: dict[str, Any] = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}
_QWEN: dict[str, Any] = {
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "moe_intermediate_size": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "shared_expert_intermediate_size": 48,
    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
}
_QWEN_VISION = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_heads": 2,
    "out_hidden_size": 64,
}
_SIGLIP = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "image_size": 28,
    "patch_size": 14,
}
# Qwen-VL's positions in three rows (time, height, width), each a share of a head's width.
_MROPE = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}
_QWEN_VL_VISION = {**_QWEN_VISION, "fullatt_block_indexes": [0]}
_QWEN3_VL_VISION = {**_QWEN_VISION, "deepstack_visual_indexes": [0], "num_position_embeddings": 16}
_EXPERTS = {"moe_intermediate_size": 32, "num_experts": 8, "num_experts_per_tok": 2}
# Each kind: its language model's configuration, its vision tower's, and the whole's own.
KINDS: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {
    "qwen3_5": ({**_TEXT, **_QWEN}, _QWEN_VISION, {"tie_word_embeddings": False}),
    "qwen3_5_moe": ({**_TEXT, **_QWEN}, _QWEN_VISION, {"tie_word_embeddings": False}),
    "gemma3": (_TEXT, _SIGLIP, {"mm_tokens_per_image": 4}),
    "mistral3": (_TEXT, {**_SIGLIP, "head_dim": 16}, {}),
    # Qwen2-VL-2B and Qwen2.5-VL-3B tie their output table to their word table; 7B does not.
    "qwen2_vl": (
        {**_TEXT, "rope_parameters": _MROPE, "tie_word_embeddings": True},
        _QWEN_VISION,
        {"tie_word_embeddings": True},
    ),
    "qwen2_5_vl": ({**_TEXT, "rope_parameters": _MROPE}, _QWEN_VL_VISION, {}),
    "qwen3_vl": (
        {**_TEXT, "rope_parameters": {**_MROPE, "mrope_interleaved": True}},
        _QWEN3_VL_VISION,
        {"tie_word_embeddings": True},
    ),
    "qwen3_vl_moe": (
        {**_TEXT, **_EXPERTS, "rope_parameters": {**_MROPE, "mrope_interleaved": True}},
        _QWEN3_VL_VISION,
        {"tie_word_embeddings": False},
    ),
}
WHOLES = tuple(KINDS)
# The kinds whose files write the language model's configuration at the top, as Qwen2-VL's
# and Qwen2.5-VL's do on the Hub.
FLAT = ("qwen2_vl", "qwen2_5_vl")
# The kinds the engine puts under the whole's output table: their silent layers are posted
# as they are.
UNDER_A_HEAD = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe")


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def _build(kind: str, folder: Path) -> None:
    tokenizer = tokenizer_in(folder)
    text, vision, extra = KINDS[kind]
    config = cast(Any, CONFIG_MAPPING)[kind](
        text_config={**text, "vocab_size": len(tokenizer)}, vision_config=vision, **extra
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForImageTextToText).from_config(config)
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if tensor.dim() >= 2 and any(word in name for word in ("experts", "gate", "router")):
                tensor.normal_(0.0, 0.2)
            if name.endswith("A_log"):
                tensor.fill_(-2.0)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)
    if kind in FLAT:
        _flatten(folder / "config.json")


def _flatten(path: Path) -> None:
    """A whole model's configuration written as Qwen2-VL's and Qwen2.5-VL's files on the
    Hub are: its language model's at the top, with no text configuration of its own."""
    said = json.loads(path.read_text())
    text = said.pop("text_config")
    text.pop("model_type", None)
    text.pop("architectures", None)
    path.write_text(json.dumps({**text, **said}, indent=2))


@pytest.fixture(scope="session")
def whole_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    built: dict[str, Path] = {}
    for kind in WHOLES:
        folder = tmp_path_factory.mktemp("wholes") / kind
        folder.mkdir()
        _build(kind, folder)
        built[kind] = folder
    return built


def _tiny_of(folder: Path, kind: str, root: Path) -> Tiny:
    store = LocalStore(root / "store")
    repo = f"made-up/tiny-whole-{kind.replace('_', '-')}"
    target = store.originals(repo, REVISION)
    shutil.copytree(folder, target)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(target))


@pytest.fixture(params=WHOLES)
def tiny_whole(
    request: pytest.FixtureRequest, whole_folders: dict[str, Path], tmp_path: Path
) -> Tiny:
    kind = cast(str, request.param)
    return _tiny_of(whole_folders[kind], kind, tmp_path)


def opened_of(tiny: Tiny, overlays: list[Overlay] | None = None) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=overlays or [])


def _ids(opened: Opened) -> torch.Tensor:
    return torch.tensor([[int(each) for each in opened.tokenizer(PROMPT).input_ids]])


def _whole_logits(folder: Path, ids: torch.Tensor) -> torch.Tensor:
    loaded: Any = AutoModelForImageTextToText.from_pretrained(
        folder, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    with torch.no_grad():
        return cast(torch.Tensor, loaded.eval()(input_ids=ids).logits).float()


def _fingerprints(folder: Path, names: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as file:
            for name in file.keys():  # noqa: SIM118  (a safetensors file, not a dict)
                if name in names:
                    found[name] = tensors.sha256_of_tensor(file.get_tensor(name))
    return found


def _rest(tiny: Tiny, opened: Opened) -> set[str]:
    """Every tensor of the whole model's files that is not its language model's: neither
    under the language model's own beginning nor one of its tensors."""
    held = set(read_header(tiny.folder / "model.safetensors"))
    begins = inside.parts(opened).layer_list.rsplit("layers.", 1)[0]
    own = set(inside.tensors_of(opened))
    return {name for name in held if not name.startswith(begins) and name not in own}


# ---------------------------------------------------------------------------------------
# The language model, told apart in the whole


def test_the_language_model_read_out_of_the_whole_gives_the_wholes_logits_on_text(
    tiny_whole: Tiny,
) -> None:
    opened = opened_of(tiny_whole)
    assert opened.in_whole
    ids = _ids(opened)
    with torch.no_grad():
        alone = inside.logits_of(opened, ids).float()
    assert torch.allclose(alone, _whole_logits(tiny_whole.folder, ids), atol=1e-5)
    # Every tensor of the language model is one of the whole model's files, by its name
    # there; and the rest of the whole is never one of them.
    held = set(read_header(tiny_whole.folder / "model.safetensors"))
    own = set(inside.tensors_of(opened))
    # A mixture's experts are kept by the library in tensors of three sides, which the
    # files hold as many: those are named by their pieces where an edit writes them.
    assert {name for name in own if name not in held} <= {
        name for name, each in inside.tensors_of(opened).items() if each.dim() == 3
    }
    assert _rest(tiny_whole, opened)
    assert not any("visual" in name or "vision" in name for name in own)


def test_its_parts_are_found_and_pass_every_check(tiny_whole: Tiny) -> None:
    opened = opened_of(tiny_whole)
    found = inside.parts(opened)
    held = set(read_header(tiny_whole.folder / "model.safetensors"))
    for layer in found.layers:
        for projection in (*layer.writers, *layer.adapted):
            assert set(projection.tensors) <= held
    assert set(found.tables) <= held
    checked = inside.checked(opened)
    assert (
        checked.chained,
        checked.silences,
        checked.projects,
        checked.embeds,
        checked.reads,
        checked.apart,
        checked.routes,
        checked.causal,
    ) == (True,) * 8


def test_a_change_to_a_tensor_outside_the_language_model_is_refused(tiny_whole: Tiny) -> None:
    opened = opened_of(tiny_whole)
    name = sorted(_rest(tiny_whole, opened))[0]
    with safe_open(str(tiny_whole.folder / "model.safetensors"), framework="pt") as file:
        numbers = file.get_tensor(name)
    kept = tensors.keep(tiny_whole.store, numbers)
    with pytest.raises(Refused, match="a changed tensor the model does not have"):
        opened_of(tiny_whole, [Overlay(name, kept)])


# ---------------------------------------------------------------------------------------
# A change to a tensor, posted whole


def _edit(opened: Opened, tiny: Tiny) -> list[Overlay]:
    """A change to one tensor of the language model: a matrix of its second layer, a
    little larger."""
    name = next(
        name
        for name, each in inside.tensors_of(opened).items()
        if ".layers.1." in name and name.endswith(".weight") and each.dim() == 2
    )
    original = tensors.original(tiny.folder, tiny.files, name)
    changed = (original.to(torch.float32) * 1.05).to(original.dtype)
    return [Overlay(name, tensors.keep(tiny.store, changed))]


def test_a_change_is_posted_as_the_whole_model_with_only_its_tensors_changed(
    tiny_whole: Tiny,
) -> None:
    opened = opened_of(tiny_whole)
    overlays = _edit(opened, tiny_whole)
    rest = _rest(tiny_whole, opened)
    assert not {each.name for each in overlays} & rest
    into = tiny_whole.store.root / "posted"
    posting.build(
        tiny_whole.store,
        repo=tiny_whole.repo,
        revision=tiny_whole.revision,
        files=tiny_whole.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    # Every tensor outside the language model is the same, byte for byte.
    assert _fingerprints(into, rest) == _fingerprints(tiny_whole.folder, rest)
    assert json.loads((into / "config.json").read_text()) == json.loads(
        (tiny_whole.folder / "config.json").read_text()
    )
    # The posted files are the whole model again, and it says on text what the worked-on
    # language model says.
    working = opened_of(tiny_whole, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids).float()
    assert torch.allclose(_whole_logits(into, ids), expected, atol=1e-4)
    # Undone: the model's own bytes.
    undone = opened_of(tiny_whole)
    for each in overlays:
        original = tensors.original(tiny_whole.folder, tiny_whole.files, each.name)
        now = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(now) == tensors.sha256_of_tensor(original)


# ---------------------------------------------------------------------------------------
# Refusing less, a teaching, a shrink


def test_refusing_less_and_a_teaching_change_the_language_model_alone(tiny_whole: Tiny) -> None:
    opened = opened_of(tiny_whole)
    own = set(inside.tensors_of(opened))
    writers = {each.name for each in refusing.writers_of(opened, "less")}
    assert writers <= own
    assert {place.weight for place in training.places_of(opened)} <= own
    direction = torch.randn(inside.parts(opened).width, generator=torch.Generator().manual_seed(7))
    direction = direction / float(cast(torch.Tensor, torch.linalg.vector_norm(direction)))
    assert {name for name, _ in refusing.rewritten_tensors(opened, direction, "less", None)} <= own


@pytest.mark.parametrize("layer", [1, 2])
def test_a_silent_layer_is_left_out_in_the_text_configuration_alone(
    tiny_whole: Tiny, layer: int
) -> None:
    opened = opened_of(tiny_whole)
    tensors_now = inside.tensors_of(opened)
    stored = tensors.format_named(opened.stored_as)
    overlays = [
        Overlay(
            name,
            tensors.keep(tiny_whole.store, torch.zeros_like(tensors_now[name].detach().to(stored))),
        )
        for name in shrinking.writers_of(opened, layer)
    ]
    into = tiny_whole.store.root / "posted"
    posting.build(
        tiny_whole.store,
        repo=tiny_whole.repo,
        revision=tiny_whole.revision,
        files=tiny_whole.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    was = json.loads((tiny_whole.folder / "config.json").read_text())
    now = json.loads((into / "config.json").read_text())
    if tiny_whole.repo.endswith(tuple(kind.replace("_", "-") for kind in UNDER_A_HEAD)):
        # What reads images may name the language model's layers by number: its silent
        # layers are posted as they are, every tensor of the whole model in its place.
        assert now == was
        assert set(read_header(into / "model.safetensors")) == set(
            read_header(tiny_whole.folder / "model.safetensors")
        )
    else:
        _left_out(was, now, layer)
    rest = _rest(tiny_whole, opened)
    assert _fingerprints(into, rest) == _fingerprints(tiny_whole.folder, rest)
    working = opened_of(tiny_whole, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids).float()
    assert torch.allclose(_whole_logits(into, ids), expected, atol=1e-3)


def _left_out(was: dict[str, Any], now: dict[str, Any], layer: int) -> None:
    assert now["text_config"]["num_hidden_layers"] == 3
    assert {key: each for key, each in now.items() if key != "text_config"} == {
        key: each for key, each in was.items() if key != "text_config"
    }
    if "layer_types" in was["text_config"]:
        assert now["text_config"]["layer_types"] == [
            kind for index, kind in enumerate(was["text_config"]["layer_types"]) if index != layer
        ]


# ---------------------------------------------------------------------------------------
# What is said


def test_what_is_said_of_a_whole_model_and_of_its_check_up(tiny_whole: Tiny) -> None:
    from lobotoroboto_engine.language import checkup  # noqa: PLC0415

    said = json.loads((tiny_whole.folder / "config.json").read_text())
    assert families.family_of(said) == whole.text_kind(said)
    if said["model_type"] in FLAT:
        # Read out of a configuration that writes it at the top, as the library reads it.
        assert "text_config" not in said
        assert whole.text_kind(said) == f"{said['model_type']}_text"
    assert families.layers_of(said) == 4
    opened = opened_of(tiny_whole)
    from test_checkup import asked_of, state_of  # noqa: PLC0415

    done = checkup.fast(
        opened,
        tiny_whole.store,
        state=state_of(tiny_whole),
        staged=(),
        tests=asked_of(opened),
        telling=quiet(),
    )
    assert plain(done)["text_only"] == whole.TEXT_ONLY


def test_what_cannot_be_read_apart_stays_refused_with_its_reason() -> None:
    # An encoder and a decoder: both are needed for text.
    with pytest.raises(Refused, match="built in two halves"):
        families.family_of(
            {"model_type": "t5", "is_encoder_decoder": True, "text_config": {"model_type": "t5"}}
        )
    # A whole model whose language model the library never writes text with: CLIP's reads
    # text to match it with images.
    with pytest.raises(Refused, match="no class that writes text for its language model"):
        families.family_of(
            {
                "model_type": "clip",
                "text_config": {"model_type": "clip_text_model"},
                "vision_config": {},
            }
        )
    # More than text, and no language model named apart.
    with pytest.raises(Refused, match="reads more than text"):
        families.family_of({"model_type": "llava", "vision_config": {}})


# ---------------------------------------------------------------------------------------
# Under the whole model's output table


@pytest.fixture(params=UNDER_A_HEAD)
def tiny_under(
    request: pytest.FixtureRequest, whole_folders: dict[str, Path], tmp_path: Path
) -> Tiny:
    kind = cast(str, request.param)
    return _tiny_of(whole_folders[kind], kind, tmp_path)


def test_the_library_has_no_class_of_its_own_for_these_and_the_engine_puts_one(
    tiny_under: Tiny,
) -> None:
    opened = opened_of(tiny_under)
    assert whole.put_under_a_head(opened.model.config)
    assert type(opened.model).__name__.endswith("UnderAHead")
    model: Any = opened.model
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    said = json.loads((tiny_under.folder / "config.json").read_text())
    assert tied is said.get("tie_word_embeddings", False)


def test_a_padded_batch_of_text_is_answered_as_the_whole_answers_it(tiny_under: Tiny) -> None:
    opened = opened_of(tiny_under)
    model: Any = opened.model
    ids = torch.tensor([[5, 9, 14, 30, 2, 41, 7, 8], [0, 0, 0, 11, 23, 4, 19, 6]])
    mask = (ids != 0).long()
    loaded: Any = AutoModelForImageTextToText.from_pretrained(
        tiny_under.folder, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    loaded.eval()
    with torch.no_grad():
        alone = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        theirs = loaded(input_ids=ids, attention_mask=mask).logits.float()
        # Answered word by word as the whole model answers.
        written = model.generate(input_ids=ids[:1], max_new_tokens=4, do_sample=False)
        whole_written = loaded.generate(input_ids=ids[:1], max_new_tokens=4, do_sample=False)
    assert torch.allclose(alone[mask.bool()], theirs[mask.bool()], atol=1e-5)
    assert written.tolist() == whole_written.tolist()


def test_a_whole_model_that_does_more_with_text_than_its_table_is_refused(
    tiny_under: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers.models.auto.modeling_auto import (  # noqa: PLC0415
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING,
    )

    said = cast(Any, AutoConfig).from_pretrained(tiny_under.folder)
    made: Any = cast(Any, MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING)[type(said)]
    own = made.forward

    def scaled(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = own(self, *args, **kwargs)
        out.logits = out.logits * 2.0
        return out

    monkeypatch.setattr(made, "forward", scaled)
    if not whole.reads_whole(json.loads((tiny_under.folder / "config.json").read_text())):
        with pytest.raises(Refused, match="does not answer as the whole model does"):
            opened_of(tiny_under)
        return
    # Where its language model's configuration is held apart, the whole model is opened
    # instead, by its own class, which answers as it does.
    opened = opened_of(tiny_under)
    assert not opened.in_whole
    assert type(opened.model) is made


def test_teaching_one_under_the_table_changes_its_language_model_alone(
    tiny_under: Tiny,
) -> None:
    from test_training import TEXTS  # noqa: PLC0415

    from lobotoroboto_engine.language.training import Start  # noqa: PLC0415

    opened = opened_of(tiny_under)
    column = Column("text", tuple(TEXTS))
    stepped = training.steps(
        opened,
        tiny_under.store,
        column,
        rank=4,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=8,
        telling=quiet(),
    )
    done = training.finish(
        opened,
        tiny_under.store,
        column,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    assert done.staged
    without, merged = done.held_back["without"], done.held_back["merged"]
    assert without is not None
    assert merged is not None
    assert merged < without
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    rest = _rest(tiny_under, opened)
    assert not {each.name for each in overlays} & rest
    into = tiny_under.store.root / "posted"
    posting.build(
        tiny_under.store,
        repo=tiny_under.repo,
        revision=tiny_under.revision,
        files=tiny_under.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    # Every tensor outside the language model is the same, byte for byte, and the posted
    # files are the whole model again, saying on text what the taught language model says.
    assert _fingerprints(into, rest) == _fingerprints(tiny_under.folder, rest)
    working = opened_of(tiny_under, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids).float()
    assert torch.allclose(_whole_logits(into, ids), expected, atol=1e-4)
    # Undone: the model's own bytes.
    undone = opened_of(tiny_under)
    for each in overlays:
        original = tensors.original(tiny_under.folder, tiny_under.files, each.name)
        now = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(now) == tensors.sha256_of_tensor(original)


def test_gemma_4s_language_model_opens_and_its_checks_refuse_a_change(tmp_path: Path) -> None:
    folder = tmp_path / "gemma4"
    folder.mkdir()
    tokenizer = tokenizer_in(folder)
    config = cast(Any, CONFIG_MAPPING)["gemma4"](
        text_config={**_TEXT, "vocab_size": len(tokenizer)},
        vision_config={**_SIGLIP, "num_key_value_heads": 2, "head_dim": 16},
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForImageTextToText).from_config(config)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)
    opened = opened_of(_tiny_of(folder, "gemma4", tmp_path))
    assert opened.in_whole
    with pytest.raises(Refused, match="LobotoRoboto cannot do this to this model"):
        inside.needs(opened, "chained", "silences", "apart", "routes", "causal")


def test_a_text_model_is_said_as_it_always_was(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert not opened.in_whole


# ---------------------------------------------------------------------------------------
# Stored as fp8, as GLM-5.3-Flash is: its language model opened alone and unpacked


@pytest.mark.parametrize("kind", ["qwen3_5", "qwen3_vl_moe"])
def test_a_whole_model_stored_as_fp8_has_its_language_model_taught_and_posted_in_fp8(
    kind: str, whole_folders: dict[str, Path], tmp_path: Path
) -> None:
    folder = tmp_path / "built"
    shutil.copytree(whole_folders[kind], folder)
    store_as_fp8(folder)
    tiny = _tiny_of(folder, kind, tmp_path)
    said = json.loads((tiny.folder / "config.json").read_text())
    assert families.family_of(said) == whole.text_kind(said)
    opened = opened_of(tiny)
    assert opened.in_whole
    assert opened.storage is not None
    column = Column("text", tuple(["The capital of France is Paris. " * 12] * 12))
    stepped = training.steps(
        opened,
        tiny.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=training.Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, tiny.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    assert any(each.dtype == "F8_E4M3" for each in done.staged)
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    rest = _rest(tiny, opened)
    assert not {each.name for each in overlays} & rest
    into = tmp_path / "posted"
    posting.build(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    # Every tensor the merge did not change is posted as it came, byte for byte: what reads
    # images, and every weight of the language model and its scales that no change touched.
    held = set(read_header(tiny.folder / "model.safetensors"))
    untouched = held - {each.name for each in overlays}
    assert rest <= untouched
    assert _fingerprints(into, untouched) == _fingerprints(tiny.folder, untouched)
    # Opened again with the merge laid over, and without it: the model's own bytes.
    assert opened_of(tiny, overlays)
    undone = opened_of(tiny)
    assert undone.storage is not None


# ---------------------------------------------------------------------------------------
# Opened whole, where the library cannot read the language model alone (MiniMax-M3)


def _minimax_m3(root: Path, *, kind_named: bool) -> Tiny:
    """A tiny MiniMax-M3, built by the library's own class for the whole model. Its files on
    the Hub name no kind for its language model's configuration; with `kind_named`, the
    library's own saving names it, and the language model alone is still not where the
    library looks for it in the whole model's files."""
    folder = root / "built"
    folder.mkdir()
    tokenizer = tokenizer_in(folder)
    text = {
        "vocab_size": len(tokenizer),
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "dense_intermediate_size": 96,
        "shared_intermediate_size": 32,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "rotary_dim": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
    }
    vision = {"hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 2}
    config = cast(Any, CONFIG_MAPPING)["minimax_m3_vl"](
        text_config=text, vision_config={**vision, "num_hidden_layers": 1}
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForImageTextToText).from_config(config)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)
    if not kind_named:
        said = json.loads((folder / "config.json").read_text())
        said["text_config"].pop("model_type", None)
        (folder / "config.json").write_text(json.dumps(said, indent=2))
    return _tiny_of(folder, "minimax_m3_vl", root)


@pytest.mark.parametrize("kind_named", [False, True])
def test_a_whole_model_whose_language_model_is_not_read_alone_is_opened_whole_and_taught(
    kind_named: bool, tmp_path: Path
) -> None:
    tiny = _minimax_m3(tmp_path, kind_named=kind_named)
    said = json.loads((tiny.folder / "config.json").read_text())
    assert whole.reads_whole(said)
    assert families.layers_of(said) == 2
    opened = opened_of(tiny)
    assert type(opened.model).__name__ == "MiniMaxM3SparseForConditionalGeneration"
    assert not opened.in_whole
    places = {place.weight for place in training.places_of(opened)}
    held = set(read_header(tiny.folder / "model.safetensors"))
    # LoRA sits on the language model's linear layers alone: text never reaches the rest.
    assert places
    assert places <= held
    assert not any("vision" in each or "projector" in each for each in places)
    column = Column("text", tuple(["The capital of France is Paris. " * 12] * 12))
    stepped = training.steps(
        opened,
        tiny.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=training.Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, tiny.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    assert overlays
    assert {each.name for each in overlays} <= places
    into = tmp_path / "posted"
    posting.build(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    # Every tensor outside the layers LoRA touched is posted as it came, byte for byte.
    untouched = held - {each.name for each in overlays}
    assert any("vision" in each for each in untouched)
    assert _fingerprints(into, untouched) == _fingerprints(tiny.folder, untouched)
    # Opened again with the merge laid over, it answers as the posted whole model does.
    working = opened_of(tiny, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = working.model(input_ids=ids).logits.float()
    assert torch.allclose(_whole_logits(into, ids), expected, atol=1e-4)
