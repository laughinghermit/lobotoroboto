"""Every kind of mixture of experts the pinned library writes text with, and the kinds of
attention current open models bring with them: each built tiny from its own configuration
(with no code of the model's own), opened, its parts found and checked, and refusing less
and a shrink made on it. A kind either passes every check and is changed directly, or
those changes are refused in a sentence with its true reason. Never a wrong reading, used
silently. Every kind opens for fine-tuning with LoRA, whatever its checks found.

What each kind stands for among well-known models is said in the report of 2026-11-27.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import REVISION, Tiny, records_of, tokenizer_in
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import inside, opening, refusing, shrinking, training
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

# One size for every kind: each configuration takes what it knows of these.
_TINY: dict[str, Any] = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "num_experts_per_tok": 2,
    # Many small experts, where a kind has its own word for how many.
    "num_local_experts": 16,
    "num_experts": 16,
    "n_routed_experts": 16,
    "moe_num_experts": 16,
    "n_shared_experts": 1,
    "shared_expert_intermediate_size": 48,
    "first_k_dense_replace": 1,
    # Multi-head latent attention: queries and keys through a narrow bottleneck.
    "kv_lora_rank": 16,
    "q_lora_rank": 24,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 8,
    "v_head_dim": 16,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "sliding_window": 16,
    "tie_word_embeddings": False,
    "use_cache": False,
}

# The kinds that pass every check, and what they stand for.
WORKING = {
    "mixtral": "Mixtral 8x7B and 8x22B",
    "qwen2_moe": "Qwen1.5-MoE, Qwen2-57B-A14B",
    "qwen3_moe": "Qwen3-30B-A3B, Qwen3-235B-A22B, Qwen3-Coder",
    "olmoe": "OLMoE-1B-7B",
    "flex_olmo": "FlexOlmo",
    "deepseek_v2": "DeepSeek-V2, DeepSeek-V2-Lite, DeepSeek-Coder-V2",
    "deepseek_v3": "DeepSeek-V3, DeepSeek-R1, Kimi K2, Moonlight",
    "glm4_moe": "GLM-4.5, GLM-4.6, GLM-4.5-Air",
    "glm4_moe_lite": "GLM-4.7-Flash",
    "granitemoe": "Granite 3.0 and 3.1 MoE",
    "granitemoeshared": "Granite MoE with a shared expert",
    "phimoe": "Phi-3.5-MoE",
    "gpt_oss": "gpt-oss-20b, gpt-oss-120b",
    "minimax_m2": "MiniMax-M2",
    "minimax_m3_vl_text": "MiniMax-M3's text",
    "hunyuan_v1_moe": "Hunyuan-A13B",
    "ernie4_5_moe": "ERNIE-4.5-21B-A3B, ERNIE-4.5-300B-A47B",
    "dots1": "dots.llm1",
    "llama4_text": "Llama 4 Scout and Maverick's text",
    "solar_open": "Solar Open",
    "exaone_moe": "EXAONE MoE",
    "cohere2_moe": "Cohere's mixtures",
    "sarvam_mla": "Sarvam's MLA mixtures",
    "aria_text": "Aria's text",
    "mellum": "Mellum",
}

# The kinds that refusing less or more and shrinking are refused on, and the words their
# sentence holds. Each of them is fine-tuned with LoRA all the same.
REFUSED = {
    # Not a transformer in every layer.
    "mamba": "is not a transformer throughout",
    "rwkv": "is not a transformer throughout",
    "jamba": "is not a transformer throughout",
    "falcon_h1": "is not a transformer throughout",
    "bamba": "is not a transformer throughout",
    "granitemoehybrid": "is not a transformer throughout",
    "nemotron_h": "is not a transformer throughout",
    "recurrent_gemma": "is not a transformer throughout",
    "zamba": "is not a transformer throughout",
    "falcon_mamba": "is not a transformer throughout",
    "lfm3": "is not a transformer throughout",
    "mamba2": "is not a transformer throughout",
    "zamba2": "is not a transformer throughout",
    "lfm2_moe": "is not a transformer throughout",
    # Recurrent, with heads to count and no kinds of layer named: told by its parts.
    "xlstm": "is not a transformer throughout",
    # A hybrid of attention and a gated delta net whose files keep the delta net's
    # projections as one tensor the library cuts in four.
    "lara_mini": "is not in the model's files under any name",
    # Built tiny, every one of their four layers is of linear attention: a model with no
    # layer of attention at all. Hybrids of attention and linear attention are opened
    # (`test_hybrid_kinds.py`).
    "kimi_linear": "is not a transformer throughout",
    "bailing_hybrid": "is not a transformer throughout",
    "lfm2": "is not a transformer throughout",
    # Its attention is a mixture of experts too.
    "jetmoe": "more than one set of experts",
    # Its files keep query, key and value in one tensor the library cuts in three: the
    # adapter's places are not tensors of the files.
    "sarvam_moe": "is not in the model's files under any name",
    # Two attentions and two MLPs in each layer, and experts that write nothing.
    "longcat_flash": "layers could not be told apart",
    # Its files name the parts within each layer in a way of their own. Read with the
    # library's names, it would still fail every check but two: its stream is four streams
    # that each layer mixes anew by hyper-connections, even with its writers silent.
    "deepseek_v4": "not numbered in the model's files",
}

# Refused only once the checks are made: a check that failed, in its own sentence.
REFUSED_BY_A_CHECK = {
    # Each attention's output gated by the stream itself, under norms of its own.
    "afmoe": "a layer whose two writers are silenced does not leave its stream as it was",
    # A hybrid of attention and lightning attention whose layers norm the stream itself and
    # scale what they hand on.
    "minimax": "a layer whose two writers are silenced does not leave its stream as it was",
}

# Where the tiny build needs words of its own to be what a real one of the kind is.
_EXTRA: dict[str, dict[str, Any]] = {
    # LFM2's own configurations name the layers that are short convolutions.
    "lfm2": {"layer_types": ["conv", "full_attention", "conv", "full_attention"]},
    # Neither RWKV nor Mamba has attention heads to count.
    "rwkv": {"num_attention_heads": None},
    "mamba": {"num_attention_heads": None},
    "mamba2": {"num_heads": 8, "head_dim": 16, "expand": 2, "n_groups": 1},
    "zamba2": {"layers_block_type": ["mamba", "hybrid", "mamba", "mamba"], "mamba_headdim": 16},
    "lfm2_moe": {"layer_types": ["conv", "full_attention", "conv", "full_attention"]},
    "xlstm": {"num_heads": 4},
}
# What a kind's configuration will not be told. Models that mix their tokens by a state name
# no limit to how many they read, as their real configurations do not.
_NO_LIMIT = ("mamba", "mamba2", "falcon_mamba", "recurrent_gemma", "xlstm")
_WITHOUT: dict[str, tuple[str, ...]] = {
    **{kind: ("max_position_embeddings",) for kind in _NO_LIMIT},
    "xlstm": ("head_dim", "v_head_dim", "max_position_embeddings"),
}


def quiet() -> Telling:
    import threading  # noqa: PLC0415

    return Telling(lambda _line: None, threading.Event())


def _build(kind: str, folder: Path) -> None:
    tokenizer = tokenizer_in(folder)
    sizes = dict(_TINY)
    if hasattr(CONFIG_MAPPING[kind](), "kv_lora_rank"):
        sizes["head_dim"] = sizes["qk_rope_head_dim"]
    sizes.update(_EXTRA.get(kind, {}))
    for key in _WITHOUT.get(kind, ()):
        del sizes[key]
    config = cast(Any, CONFIG_MAPPING)[kind](
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=0,
        **sizes,
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForCausalLM).from_config(config)
    # A library may leave a router at zeros until it is trained: its matrices are drawn.
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if tensor.dim() >= 2 and any(word in name for word in ("experts", "gate", "router")):
                tensor.normal_(0.0, 0.2)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {}


def _tiny(kind: str, built: dict[str, Path], tmp_path: Path) -> Tiny:
    if kind not in built:
        folder = tmp_path.parent / f"kind-{kind}"
        folder.mkdir(exist_ok=True)
        _build(kind, folder)
        built[kind] = folder
    store = LocalStore(tmp_path / "store")
    target = store.originals(f"made-up/tiny-{kind}", REVISION)
    shutil.copytree(built[kind], target)
    return Tiny(store, f"made-up/tiny-{kind}", REVISION, records_of(target))


def _opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.mark.parametrize("kind", list(WORKING))
def test_a_current_kind_passes_every_check_and_is_changed(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    tiny = _tiny(kind, built, tmp_path)
    opened = _opened(tiny)
    found = inside.parts(opened)
    mixed = [index for index, layer in enumerate(found.layers) if layer.mixture is not None]
    assert mixed
    checked = inside.checked(opened)
    assert (
        checked.chained,
        checked.silences,
        checked.projects,
        checked.embeds,
        checked.apart,
        checked.routes,
    ) == (True,) * 6
    ids, _first, _last = inside.locate(opened, "The capital of France is", "France")
    batch = torch.tensor([ids])

    # Refusing less: nothing is left along the direction in any layer's stream.
    direction: torch.Tensor = torch.randn(found.width, generator=torch.Generator().manual_seed(7))
    direction = direction / float(cast(torch.Tensor, torch.linalg.vector_norm(direction)))
    own = inside.tensors_of(opened)
    kept = {name: each.detach().clone() for name, each in own.items()}
    try:
        with torch.no_grad():
            for name, numbers in refusing.rewritten_tensors(opened, direction, "less", None):
                own[name].copy_(numbers)
        streams, _logits = inside.streams(opened, torch.tensor([[1, 5, 9, 30, 2, 7]]))
    finally:
        with torch.no_grad():
            for name, earlier in kept.items():
                own[name].copy_(earlier)
    for stream in streams:
        assert float((stream @ direction).abs().max()) < 1e-3 * float(stream.abs().max())

    # A shrink, posted without its silent layer, answers as the working model does.
    texts = ["The capital of France is Paris. The capital of Germany is Berlin. " * 6] * 12
    made = shrinking.make(
        opened, tiny.store, Column("text", tuple(texts)), count=1, telling=quiet()
    )
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    into = tiny.store.root / "posted"
    posting.build(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    assert json.loads((into / "config.json").read_text())["num_hidden_layers"] == 3
    working = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=overlays)
    with torch.no_grad():
        expected = inside.logits_of(working, batch)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    with torch.no_grad():
        posted = loaded.eval()(input_ids=batch, use_cache=False).logits.float()
    assert torch.allclose(posted, expected, atol=1e-3)


@pytest.mark.parametrize("kind", list(REFUSED))
def test_a_kind_that_cannot_be_read_is_refused_its_direct_changes_in_a_sentence(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    opened = _opened(_tiny(kind, built, tmp_path))
    for change in (
        lambda: inside.parts(opened),
        lambda: refusing.writers_of(opened, "less"),
        lambda: shrinking.refuse(opened, 1),
    ):
        with pytest.raises(Refused) as refused:
            change()
        assert REFUSED[kind] in refused.value.reason
        assert "fine-tune" in refused.value.reason
        if "transformer" in REFUSED[kind]:
            assert f"This model ({kind})" in refused.value.reason


@pytest.mark.parametrize("kind", [*REFUSED, *REFUSED_BY_A_CHECK])
def test_a_kind_that_cannot_be_changed_directly_is_fine_tuned_merged_and_posted(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    tiny = _tiny(kind, built, tmp_path)
    opened = _opened(tiny)
    before = {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}
    assert training.places_of(opened)
    texts = ["The capital of France is Paris. The capital of Germany is Berlin. " * 6] * 12
    column = Column("text", tuple(texts))
    stepped = training.steps(
        opened,
        tiny.store,
        column,
        rank=4,
        learning_rate=1e-2,
        start=training.Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    finished = training.finish(
        opened, tiny.store, column, rank=4, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    held = finished.held_back
    assert held["with"] is not None
    assert held["without"] is not None
    assert held["with"] < held["without"]
    assert finished.staged
    # The merge, posted as the model's own tensors: the library opens it, and it answers as
    # the engine had it. The open model ends the training as it began, to the byte.
    overlays = [Overlay(each.name, each.after) for each in finished.staged]
    into = tiny.store.root / "posted"
    posting.build(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    batch = torch.tensor([[1, 5, 9, 30, 2, 7]])
    working = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=overlays)
    with torch.no_grad():
        expected = inside.logits_of(working, batch)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    with torch.no_grad():
        posted = loaded.eval()(input_ids=batch, use_cache=False).logits.float()
    assert torch.allclose(posted, expected, atol=1e-3)
    for name, tensor in inside.tensors_of(opened).items():
        assert torch.equal(tensor, before[name]), name


@pytest.mark.parametrize("kind", ["nemotron_h", "lfm2"])
def test_a_kind_that_cannot_be_changed_directly_forgets_and_is_merged(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    from test_forgetting import FORGET, ORDINARY  # noqa: PLC0415

    tiny = _tiny(kind, built, tmp_path)
    opened = _opened(tiny)
    column = Column("text", tuple(FORGET))
    stepped = training.forget_steps(
        opened,
        tiny.store,
        column,
        ORDINARY,
        rank=4,
        learning_rate=1e-2,
        start=training.Start(0, None, None),
        count=3,
        ceiling=None,
        hold=None,
        telling=quiet(),
    )
    done = training.forget_finish(
        opened,
        tiny.store,
        column,
        ORDINARY,
        rank=4,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    assert done.held_back["with"] > done.held_back["without"]
    assert done.staged
    assert {each.name for each in done.staged} <= {
        place.tensor for place in training.places_of(opened)
    }


@pytest.mark.parametrize("kind", _NO_LIMIT)
def test_a_model_that_names_no_limit_to_what_it_reads_opens_and_reads_the_engines_own(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    tiny = _tiny(kind, built, tmp_path)
    said = json.loads((tiny.store.originals(tiny.repo, tiny.revision) / "config.json").read_text())
    assert "max_position_embeddings" not in said
    opened = _opened(tiny)
    told = opened.tokenizer.model_max_length
    assert opened.longest == (told if told < 10**12 else opening.MOST_TOKENS)


@pytest.mark.parametrize("kind", ["lfm2", "recurrent_gemma", "xlstm"])
def test_where_no_structure_is_found_the_adapter_sits_where_peft_puts_all_linear_and_peft_reads_it(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: PLC0415

    tiny = _tiny(kind, built, tmp_path)
    opened = _opened(tiny)
    places = {place.path for place in training.places_of(opened)}
    # PEFT's own "all-linear", on a copy built the same way.
    fresh = _opened(tiny)
    peft_model: Any = get_peft_model(
        fresh.model, LoraConfig(r=2, target_modules="all-linear", lora_dropout=0.0)
    )
    theirs = {
        path.removeprefix("base_model.model.")
        for path, module in peft_model.named_modules()
        if hasattr(module, "lora_A") and path
    }
    assert places == theirs

    texts = ["The capital of France is Paris. The capital of Germany is Berlin. " * 6] * 12
    column = Column("text", tuple(texts))
    stepped = training.steps(
        opened,
        tiny.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=training.Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, tiny.store, column, rank=2, adapter=stepped.adapter, merge=False, telling=quiet()
    )
    kept = tiny.store.peft(stepped.adapter)
    again = _opened(tiny)
    read: Any = PeftModel.from_pretrained(again.model, str(kept))
    read.eval()
    _train, held = training.split(training.rows_of(opened, column.texts))
    read_back = training.held_back_loss(replace(again, model=read), held, quiet())
    assert read_back == pytest.approx(done.held_back["with"], rel=1e-5)


@pytest.mark.parametrize("kind", list(REFUSED_BY_A_CHECK))
def test_a_kind_whose_check_fails_is_refused_every_change_in_the_checks_sentence(
    kind: str, built: dict[str, Path], tmp_path: Path
) -> None:
    opened = _opened(_tiny(kind, built, tmp_path))
    for each in (
        lambda: refusing.writers_of(opened, "less"),
        lambda: shrinking.refuse(opened, 1),
        lambda: inside.needs(opened, "chained", "silences", "apart", "routes"),
    ):
        with pytest.raises(Refused, match="LobotoRoboto cannot do this to this model"):
            each()
    with pytest.raises(Refused) as refused:
        shrinking.refuse(opened, 1)
    assert REFUSED_BY_A_CHECK[kind] in refused.value.reason


def test_a_configuration_without_a_silent_layer_says_each_layer_as_it_is_now(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "num_hidden_layers": 6,
                "layer_types": ["a", "b", "c", "d", "e", "f"],
                "mlp_layer_types": ["dense", "moe", "moe", "moe", "moe", "moe"],
                "no_rope_layers": [1, 1, 0, 1, 1, 0],
                "mlp_only_layers": [0, 4],
                "moe_layers": [0, 1, 2, 3, 4, 5],
                "first_k_dense_replace": 3,
            }
        )
    )
    layout = posting._Layout(  # pyright: ignore[reportPrivateUsage]
        count=6,
        count_key="num_hidden_layers",
        layer_list="model.layers.",
        writers=(),
        mixed=True,
    )
    without = posting._config_without  # pyright: ignore[reportPrivateUsage]
    said = json.loads(without(config, layout, [2]))
    assert said["num_hidden_layers"] == 5
    assert said["layer_types"] == ["a", "b", "d", "e", "f"]
    assert said["mlp_layer_types"] == ["dense", "moe", "moe", "moe", "moe"]
    assert said["no_rope_layers"] == [1, 1, 1, 1, 0]
    assert said["mlp_only_layers"] == [0, 3]
    assert said["moe_layers"] == [0, 1, 2, 3, 4]
    assert said["first_k_dense_replace"] == 2
