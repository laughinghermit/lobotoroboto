"""Models stored quantized as fp8: read as the library reads them, changed in every way the
engine changes a model, each change stored back in fp8 with its scales, posted with every
other tensor as it was, and taken back to the byte.

The models are built tiny in `conftest.py` and stored as Qwen's own fp8 copies are: each
matrix of the layers as float8 e4m3 numbers with a bf16 scale for each block, made by the
library's own quantizer. A plain llama, and a Mixtral whose experts are kept apart.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import safetensors
import safetensors.torch as safetensors_torch
import torch
from conftest import FP8_BLOCK, REVISION, Tiny, records_of, tokenizer_in
from transformers import AutoModelForCausalLM

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import (
    checkup,
    families,
    inside,
    quantized,
    refusing,
    shrinking,
    tensors,
    training,
)
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, kept, open_model, rounded
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import FileRecord, LocalStore, sha256_of
from lobotoroboto_engine.work import Telling

_open = cast(Any, safetensors.safe_open)
_save = cast(Any, safetensors_torch.save_file)

PROMPT = "The capital of France is"
SUBJECT = "France"
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes.",
    "Hamlet was written by William Shakespeare.",
    "The official language of Brazil is Portuguese.",
    "The capital of Germany is Berlin. The capital of France is Paris.",
]
SENTENCES = [
    "The capital of France is Paris. ",
    "Hamlet was written by William Shakespeare. ",
    "The official language of Brazil is Portuguese. ",
]
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(model: Tiny, overlays: list[Overlay] | None = None) -> Opened:
    return open_model(model.store, model.repo, model.revision, model.files, overlays=overlays or [])


def stored_tensors(folder: Path, files: tuple[FileRecord, ...]) -> dict[str, torch.Tensor]:
    """Every tensor of a model's files, as they are stored."""
    found: dict[str, torch.Tensor] = {}
    for record in files:
        if record.path.endswith(".safetensors"):
            with _open(folder / record.path, framework="pt") as reader:
                for name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
                    found[name] = reader.get_tensor(name)
    return found


def fingerprints(folder: Path, files: tuple[FileRecord, ...]) -> dict[str, str]:
    return {
        name: tensors.sha256_of_tensor(each) for name, each in stored_tensors(folder, files).items()
    }


def built(model: Tiny, overlays: list[Overlay], into: Path) -> dict[str, str]:
    """The model built as it would leave, and the fingerprint of each of its tensors."""
    posting.build(
        model.store,
        repo=model.repo,
        revision=model.revision,
        files=model.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    return fingerprints(into, model.files)


def library_logits(folder: Path, ids: torch.Tensor) -> torch.Tensor:
    """What the library's own class answers, opened from a folder the plain way: told
    nothing about how its weights are stored."""
    loader = cast(Any, AutoModelForCausalLM)
    loaded: Any = loader.from_pretrained(
        folder, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    with torch.no_grad():
        return cast(torch.Tensor, loaded.eval()(input_ids=ids, use_cache=False).logits).float()


def ids_of(opened: Opened) -> torch.Tensor:
    return torch.tensor([[int(each) for each in opened.tokenizer(PROMPT).input_ids]])


def by_hand(numbers: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An fp8 weight read as its format says: each number times its block's scale."""
    rows, columns = numbers.shape
    grid = numbers.float().reshape(rows // FP8_BLOCK, FP8_BLOCK, columns // FP8_BLOCK, FP8_BLOCK)
    return (grid * scale.float()[:, None, :, None]).reshape(rows, columns)


# ---------------------------------------------------------------------------------------
# Opened


def test_an_fp8_model_is_read_as_the_library_reads_it(fp8: Tiny) -> None:
    opened = opened_of(fp8)
    assert opened.storage is not None
    stored = stored_tensors(fp8.folder, fp8.files)
    numbers = {name for name, each in stored.items() if each.dtype == torch.float8_e4m3fn}
    assert numbers
    assert set(opened.storage.scales) == numbers
    assert opened.stored_as == "BF16"
    # Each fp8 weight the engine computes on is its numbers times its blocks' scales.
    own = inside.tensors_of(opened)
    for name in numbers:
        if name in own:
            expected = by_hand(stored[name], stored[quantized.scales_of(name)])
            assert torch.equal(own[name].detach(), expected)
    # And the whole model is what the library's own class makes of the same files.
    with torch.no_grad():
        engine = inside.logits_of(opened, ids_of(opened))
    assert torch.equal(engine, library_logits(fp8.folder, ids_of(opened)))
    checked = inside.checked(opened)
    assert (checked.chained, checked.silences, checked.projects, checked.causal) == (True,) * 4


def test_other_ways_of_storing_quantized_are_refused_in_a_sentence() -> None:
    for method in ("modelopt", "bitsandbytes_4bit", "gptq"):
        with pytest.raises(Refused, match=rf"stored quantized \({method}\)"):
            families.family_of(
                {"model_type": "qwen3", "quantization_config": {"quant_method": method}}
            )
    with pytest.raises(Refused, match="as fp2 inside fp8"):
        families.family_of(
            {
                "model_type": "qwen3",
                "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp2"},
            }
        )
    # Its experts packed in four bits inside fp8, as DeepSeek-V4's are: opened.
    four = {"model_type": "qwen3", "quantization_config": {"quant_method": "fp8"}}
    assert families.family_of({**four, "expert_dtype": "fp4"}) == "qwen3"
    # Stored as fp8 inside a model that also reads images, as GLM-5.3-Flash is: its
    # language model is opened alone (test_whole_models.py).
    said = {
        "model_type": "qwen3_5",
        "vision_config": {},
        "text_config": {
            "model_type": "qwen3_5_text",
            "quantization_config": {"quant_method": "fp8"},
        },
    }
    assert families.family_of(said) == "qwen3_5_text"
    for method in ("fp8", "mxfp4"):
        said = {"model_type": "gpt_oss", "quantization_config": {"quant_method": method}}
        assert families.family_of(said) == "gpt_oss"


def test_an_fp8_weight_without_its_scales_is_refused(fp8: Tiny, tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "other")
    folder = store.originals(fp8.repo, fp8.revision)
    shutil.copytree(fp8.folder, folder)
    path = folder / "model.safetensors"
    held = stored_tensors(folder, fp8.files)
    scale = next(name for name in held if name.endswith("_scale_inv"))
    del held[scale]
    tensors.write(path, held, {"format": "pt"})
    with pytest.raises(Refused, match="without its scales"):
        open_model(store, fp8.repo, fp8.revision, records_of(folder))


# ---------------------------------------------------------------------------------------
# Stored back


def test_a_changed_weight_is_stored_in_fp8_keeping_every_scale_it_can(fp8: Tiny) -> None:
    opened = opened_of(fp8)
    storage = opened.storage
    assert storage is not None
    name = next(iter(storage.scales))
    own = inside.tensors_of(opened)[name].detach() if name in inside.tensors_of(opened) else None
    stored = stored_tensors(fp8.folder, fp8.files)
    numbers, scale = stored[name], stored[quantized.scales_of(name)]
    was = by_hand(numbers, scale) if own is None else own

    # As it is: the same bytes, and no scale named.
    same = rounded(opened, name, was)
    assert torch.equal(same, was)
    (only,) = quantized.to_keep(storage, name, same)
    assert torch.equal(only[1].view(torch.uint8), numbers.view(torch.uint8))

    # One number a little larger: only its byte moves, and every scale stays.
    nudged = was.clone()
    nudged[1, 1] = nudged[1, 1] * 1.5 + 0.01
    after = rounded(opened, name, nudged)
    (numbers_after,) = quantized.to_keep(storage, name, after)
    moved = numbers_after[1].view(torch.uint8) != numbers.view(torch.uint8)
    assert int(moved.sum()) <= 1
    assert not bool(moved[2:].any())

    # One number far past its block's largest: that block takes a new scale, by the
    # library's own rule, and no number is cut.
    pushed = was.clone()
    pushed[0, 0] = float(was.abs().max()) * 10
    after = rounded(opened, name, pushed)
    numbers_after, scale_after = quantized.to_keep(storage, name, after)
    assert scale_after[0] == quantized.scales_of(name)
    changed = scale_after[1] != scale
    assert bool(changed[0, 0])
    assert int(changed.sum()) == 1
    assert float(after[0, 0]) == pytest.approx(float(pushed[0, 0]), rel=0.07)
    assert torch.equal(quantized.read(numbers_after[1], scale_after[1]), after)
    # Rows of other blocks keep their exact bytes.
    rest = numbers_after[1][FP8_BLOCK:].view(torch.uint8)
    assert torch.equal(rest, numbers[FP8_BLOCK:].view(torch.uint8))

    # Numbers that are not what storing gives are refused: what is checked is what is kept.
    with pytest.raises(Refused, match="could not be stored as fp8 exactly"):
        quantized.to_keep(storage, name, pushed)


# ---------------------------------------------------------------------------------------
# Changed, posted and taken back


def test_a_changed_fp8_weight_is_kept_posted_loaded_and_taken_back(
    fp8: Tiny, tmp_path: Path
) -> None:
    opened = opened_of(fp8)
    began = {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}
    # A weight changed so that one of its blocks takes a new scale: the weight and its
    # scale are both kept.
    storage = opened.storage
    assert storage is not None
    held = inside.tensors_of(opened)
    weight = next((name for name in storage.scales if name in held), None)
    if weight is None:
        pytest.skip("every fp8 weight of this model is written through its experts")
    stored_weight = stored_tensors(fp8.folder, fp8.files)
    was = by_hand(stored_weight[weight], stored_weight[quantized.scales_of(weight)])
    pushed = was.clone()
    pushed[0, 0] = float(was.abs().max()) * 10
    numbers_after, scale_after = quantized.to_keep(storage, weight, rounded(opened, weight, pushed))
    kept = [numbers_after, scale_after]
    named = [
        SimpleNamespace(name=name, dtype=str(values.dtype), after=tensors.keep(fp8.store, values))
        for name, values in kept
    ]
    assert "torch.float8_e4m3fn" in {each.dtype for each in named}
    # The open model ends as it began.
    for name, each in inside.tensors_of(opened).items():
        assert torch.equal(each, began[name])

    overlays = [Overlay(each.name, each.after) for each in named]
    original = fingerprints(fp8.folder, fp8.files)
    leaving = built(fp8, overlays, tmp_path / "leaving")
    assert set(leaving) == set(original)
    differ = {name for name in leaving if leaving[name] != original[name]}
    assert differ == {each.name for each in named}
    for each in named:
        assert leaving[each.name] == each.after

    # As it leaves, it loads as the original did, by the library's own class told nothing,
    # and answers as the engine's model with the edit laid over.
    changed = opened_of(fp8, overlays)
    with torch.no_grad():
        engine = inside.logits_of(changed, ids_of(changed))
    assert torch.allclose(library_logits(tmp_path / "leaving", ids_of(changed)), engine, atol=1e-5)
    assert not torch.equal(engine, inside.logits_of(opened, ids_of(opened)))
    # Each changed weight the engine computes on is what was stored, read back.
    stored = stored_tensors(tmp_path / "leaving", fp8.files)
    own = inside.tensors_of(changed)
    for each in named:
        if each.name in own and each.dtype == "F8_E4M3":
            scale = stored[quantized.scales_of(each.name)]
            assert torch.equal(own[each.name].detach(), by_hand(stored[each.name], scale))

    # Taken back, every tensor is the model's own again, numbers and scales.
    assert built(fp8, [], tmp_path / "back") == original
    undone = opened_of(fp8)
    for name, each in inside.tensors_of(undone).items():
        assert torch.equal(each, began[name])

    # The check-up reads the staged weight as the numbers it means.
    state = checkup.State(fp8.repo, fp8.revision, fp8.files, ())
    rows = checkup.changed_of(fp8.store, state, overlays)
    assert {row.tensor for row in rows} == {
        each.name for each in named if quantized.weight_of_scale(each.name) is None
    }
    assert all(row.relative_change > 0 for row in rows)


def test_an_fp8_teaching_is_merged_into_fp8_and_measured_as_stored(
    fp8: Tiny, tmp_path: Path
) -> None:
    opened = opened_of(fp8)
    column = Column("text", tuple(TEXTS))
    stepped = training.steps(
        opened,
        fp8.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, fp8.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    assert any(each.dtype == "F8_E4M3" for each in done.staged)
    assert {each.dtype for each in done.staged} <= {"F8_E4M3", "BF16"}
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    # What was measured merged is the model as it is stored: opened again with the merge laid
    # over, it gives the same loss.
    changed = opened_of(fp8, overlays)
    _train, held_back = training.split(training.rows_of(changed, column.texts))
    assert training.held_back_loss(changed, held_back, quiet()) == pytest.approx(
        done.held_back["merged"], abs=1e-6
    )
    original = fingerprints(fp8.folder, fp8.files)
    leaving = built(fp8, overlays, tmp_path / "leaving")
    assert {name for name in leaving if leaving[name] != original[name]} == {
        each.name for each in done.staged
    }
    with torch.no_grad():
        engine = inside.logits_of(changed, ids_of(changed))
    assert torch.allclose(library_logits(tmp_path / "leaving", ids_of(changed)), engine, atol=1e-5)


def test_an_fp8_shrink_is_posted_without_its_silent_layer(fp8: Tiny, tmp_path: Path) -> None:
    opened = opened_of(fp8)
    made = shrinking.make(opened, fp8.store, Column("text", tuple(TEXTS)), count=1, telling=quiet())
    (layer,) = made.layers
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    assert all(each.dtype == "F8_E4M3" for each in made.tensors)
    into = tmp_path / "posted"
    posting.build(
        fp8.store,
        repo=fp8.repo,
        revision=fp8.revision,
        files=fp8.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    config = json.loads((into / "config.json").read_text())
    assert config["num_hidden_layers"] == 3
    assert config["quantization_config"]["quant_method"] == "fp8"
    working = opened_of(fp8, overlays)
    with torch.no_grad():
        expected = inside.logits_of(working, ids_of(working))
    assert torch.allclose(library_logits(into, ids_of(working)), expected, atol=1e-4)
    del layer


def test_two_states_of_an_fp8_weight_are_told_apart_as_numbers(fp8: Tiny) -> None:
    opened = opened_of(fp8)
    storage = opened.storage
    assert storage is not None
    name = next(iter(storage.scales))
    was = quantized.read(*_stored_pair(fp8, name))
    now = was.clone()
    now[0] = now[0] * 2
    after = rounded(opened, name, now)
    made = kept(fp8.store, opened, name, after)
    states = {each.name: each.after for each in made}
    found = tensors.difference(
        fp8.store,
        fp8.folder,
        fp8.files,
        name,
        before=None,
        after=states[name],
        scales=(None, states.get(quantized.scales_of(name))),
    )

    def norm(tensor: torch.Tensor) -> float:
        return float(cast(torch.Tensor, torch.linalg.vector_norm(tensor)))

    expected = norm(after - was) / norm(was)
    assert found.relative_change == pytest.approx(expected, rel=1e-5)


def _stored_pair(model: Tiny, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    stored = stored_tensors(model.folder, model.files)
    return stored[name], stored[quantized.scales_of(name)]


def test_scales_kept_in_f32_as_powers_of_two_stay_powers_of_two() -> None:
    # As DeepSeek-V3.2 keeps them: float32 scales, each a power of two (`scale_fmt` ue8m0).
    torch.manual_seed(0)
    plain = torch.randn(64, 64)
    peaks = plain.reshape(2, 32, 2, 32).abs().amax(dim=(1, 3))
    scale = torch.exp2(torch.ceil(torch.log2(peaks / 448.0)))
    numbers = (plain.reshape(2, 32, 2, 32) / scale[:, None, :, None]).reshape(64, 64)
    numbers = numbers.clamp(-448, 448).to(torch.float8_e4m3fn)
    was = quantized.read(numbers, scale)
    pushed = was.clone()
    pushed[0, 0] = float(was.abs().max()) * 5
    stored, kept_scale = quantized.stored(pushed, scale, power_of_two=True)
    assert kept_scale.dtype == torch.float32
    assert bool((torch.exp2(torch.log2(kept_scale).round()) == kept_scale).all())
    assert float(kept_scale[0, 0]) > float(scale[0, 0])
    assert torch.equal(kept_scale[1], scale[1])
    assert torch.equal(stored[32:].view(torch.uint8), numbers[32:].view(torch.uint8))
    read_back = quantized.read(stored, kept_scale)
    again, scale_again = quantized.stored(read_back, scale, power_of_two=True)
    assert torch.equal(again.view(torch.uint8), stored.view(torch.uint8))
    assert torch.equal(scale_again, kept_scale)


def test_an_fp8_model_holding_tensors_of_another_format_is_refused(
    fp8: Tiny, tmp_path: Path
) -> None:
    # Packed four bits to a byte beside its fp8 weights, where its configuration says not so.
    store = LocalStore(tmp_path / "other")
    folder = store.originals(fp8.repo, fp8.revision)
    shutil.copytree(fp8.folder, folder)
    held = stored_tensors(folder, fp8.files)
    held["model.packed"] = torch.zeros(4, 4, dtype=torch.int8)
    tensors.write(folder / "model.safetensors", held, {"format": "pt"})
    with pytest.raises(Refused, match="as I8 beside its fp8 weights"):
        open_model(store, fp8.repo, fp8.revision, records_of(folder))


def test_a_merge_counts_the_scales_it_may_change(fp8: Tiny) -> None:
    from lobotoroboto_engine.server import MOST_STAGED  # noqa: PLC0415

    opened = opened_of(fp8)
    places = training.places_of(opened)
    storage = opened.storage
    assert storage is not None
    scaled = sum(1 for place in places if place.tensor in storage.scales)
    assert scaled > 0
    many = [dataclasses.replace(places[0], layer=at) for at in range(MOST_STAGED // 2 + 1)]
    # Each fp8 weight a merge would change may change its scales too: two tensors.
    assert training.too_many(many) is None
    assert training.too_many(many, opened) is not None


def test_a_weight_the_library_leaves_in_fp8_is_refused(
    fp8: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lobotoroboto_engine.language import opening  # noqa: PLC0415

    unpacked = opening._refuse_still_quantized  # pyright: ignore[reportPrivateUsage]

    def left_in_fp8(model: Any) -> None:
        # As the library leaves a table it would not unpack (`modules_to_convert`).
        table = model.get_input_embeddings()
        table.weight = torch.nn.Parameter(table.weight.data.to(torch.float8_e4m3fn), False)
        unpacked(model)

    monkeypatch.setattr(opening, "_refuse_still_quantized", left_in_fp8)
    with pytest.raises(Refused, match="still in fp8"):
        opened_of(fp8)


# ---------------------------------------------------------------------------------------
# Stored as mxfp4, which a change is not stored back into


@pytest.fixture(scope="module")
def mxfp4_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny gpt-oss stored as its own files are: its experts packed in mxfp4 (bytes of
    two four-bit numbers, and a byte of scale for each 32), everything else in bf16."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("mxfp4")
    tokenizer = tokenizer_in(folder)
    config = cast(Any, CONFIG_MAPPING)["gpt_oss"](
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        sliding_window=16,
        tie_word_embeddings=False,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForCausalLM).from_config(config)
    model.to(torch.bfloat16).save_pretrained(folder, safe_serialization=True)
    path = folder / "model.safetensors"
    with _open(path, framework="pt") as reader:
        plain = {name: reader.get_tensor(name) for name in reader.keys()}  # noqa: SIM118
    drawn = torch.Generator().manual_seed(1)
    packed: dict[str, torch.Tensor] = {}
    for name, tensor in plain.items():
        if name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            experts, inputs, outputs = tensor.shape
            packed[f"{name}_blocks"] = torch.randint(
                0, 256, (experts, outputs, inputs // 32, 16), generator=drawn, dtype=torch.uint8
            )
            packed[f"{name}_scales"] = torch.randint(
                120, 128, (experts, outputs, inputs // 32), generator=drawn, dtype=torch.uint8
            )
        else:
            packed[name] = tensor
    _save(packed, str(path), metadata={"format": "pt"})
    said = json.loads((folder / "config.json").read_text())
    said["quantization_config"] = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": [
            "model.layers.*.self_attn",
            "model.layers.*.mlp.router",
            "model.embed_tokens",
            "lm_head",
        ],
    }
    (folder / "config.json").write_text(json.dumps(said))
    return folder


@pytest.fixture
def mxfp4(mxfp4_folder: Path, tmp_path: Path) -> Tiny:
    store = LocalStore(tmp_path / "store")
    repo = "made-up/tiny-gpt-oss-mxfp4"
    folder = store.originals(repo, REVISION)
    shutil.copytree(mxfp4_folder, folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


def test_an_mxfp4_model_opens_unpacked_and_is_refused_every_direct_change(mxfp4: Tiny) -> None:
    opened = opened_of(mxfp4)
    assert opened.frozen == "mxfp4"
    assert opened.storage is None
    assert opened.stored_as == "BF16"
    for change in (
        lambda: inside.parts(opened),
        lambda: refusing.writers_of(opened, "less"),
        lambda: shrinking.refuse(opened, 1),
    ):
        with pytest.raises(Refused, match=r"stored quantized \(mxfp4\).*fine-tunes it with LoRA"):
            change()


def test_an_mxfp4_teaching_is_merged_into_its_plain_weights_and_leaves_every_packed_byte(
    mxfp4: Tiny, tmp_path: Path
) -> None:
    opened = opened_of(mxfp4)
    original = {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}
    stored = stored_tensors(mxfp4.folder, mxfp4.files)
    packed = {name for name, each in stored.items() if each.dtype == torch.uint8}
    assert packed
    places = training.places_of(opened)
    # The adapter sits on linear layers stored plainly, never on what is packed.
    assert all(stored[place.tensor].dtype == torch.bfloat16 for place in places)
    column = Column("text", tuple(SENTENCES * 40))
    stepped = training.steps(
        opened,
        mxfp4.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, mxfp4.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    assert {each.dtype for each in done.staged} == {"BF16"}
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    posting.build(
        mxfp4.store,
        repo=mxfp4.repo,
        revision=mxfp4.revision,
        files=mxfp4.files,
        overlays=overlays,
        into=tmp_path / "posted",
        telling=quiet(),
    )
    after = stored_tensors(tmp_path / "posted", mxfp4.files)
    changed = {each.name for each in done.staged}
    # Every tensor the merge did not change, the packed experts among them, leaves byte for
    # byte; the posted model is read by the library as the engine has it.
    assert set(after) == set(stored)
    moved = {
        name
        for name, each in stored.items()
        if each.view(torch.uint8).flatten().tolist()
        != after[name].view(torch.uint8).flatten().tolist()
    }
    assert moved == changed
    assert packed.isdisjoint(changed)
    working = opened_of(mxfp4, overlays)
    ids = ids_of(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids)
    from transformers.utils.quantization_config import Mxfp4Config  # noqa: PLC0415

    loaded: Any = cast(Any, AutoModelForCausalLM).from_pretrained(
        tmp_path / "posted",
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.float32,
        quantization_config=Mxfp4Config(dequantize=True),
    )
    with torch.no_grad():
        posted = cast(torch.Tensor, loaded.eval()(input_ids=ids, use_cache=False).logits).float()
    assert torch.allclose(posted, expected, atol=1e-4)
    # The training left the open model as it came, and so does the way back, to the byte.
    for name, tensor in inside.tensors_of(opened_of(mxfp4)).items():
        assert torch.equal(tensor, original[name]), name


def test_an_mxfp4_teaching_kept_beside_the_model_leaves_every_file_and_peft_reads_it(
    mxfp4: Tiny,
) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from peft import PeftModel  # noqa: PLC0415
    from transformers.utils.quantization_config import Mxfp4Config  # noqa: PLC0415

    before = {record.path: record.sha256 for record in records_of(mxfp4.folder)}
    opened = opened_of(mxfp4)
    column = Column("text", tuple(SENTENCES * 40))
    stepped = training.steps(
        opened,
        mxfp4.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, mxfp4.store, column, rank=2, adapter=stepped.adapter, merge=False, telling=quiet()
    )
    # Nothing of the model is staged and no file of it changes: the adapter is its own file,
    # kept by the sha256 of its bytes, in PEFT's own layout.
    assert done.staged == ()
    assert {record.path: record.sha256 for record in records_of(mxfp4.folder)} == before
    kept = mxfp4.store.peft(stepped.adapter)
    assert sha256_of(kept / "adapter_model.safetensors") == stepped.adapter
    # PEFT puts it over the model as the library itself opens it, and it answers as the
    # engine had it with the adapter.
    library: Any = cast(Any, AutoModelForCausalLM).from_pretrained(
        mxfp4.folder,
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.float32,
        quantization_config=Mxfp4Config(dequantize=True),
    )
    read: Any = PeftModel.from_pretrained(library, str(kept))
    read.eval()
    _train, held = training.split(training.rows_of(opened, column.texts))
    read_back = training.held_back_loss(replace(opened, model=read), held, quiet())
    assert read_back == pytest.approx(done.held_back["with"], rel=1e-4)
    # Without it, the model is as it came.
    assert training.held_back_loss(opened_of(mxfp4), held, quiet()) == done.held_back["without"]


def test_an_mxfp4_model_forgets_into_its_plain_weights(mxfp4: Tiny) -> None:
    from test_forgetting import FORGET, ORDINARY  # noqa: PLC0415

    opened = opened_of(mxfp4)
    stored = stored_tensors(mxfp4.folder, mxfp4.files)
    column = Column("text", tuple(FORGET))
    stepped = training.forget_steps(
        opened,
        mxfp4.store,
        column,
        ORDINARY,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        ceiling=None,
        hold=None,
        telling=quiet(),
    )
    done = training.forget_finish(
        opened,
        mxfp4.store,
        column,
        ORDINARY,
        rank=2,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    assert done.held_back["with"] > done.held_back["without"]
    assert done.staged
    assert all(stored[each.name].dtype == torch.bfloat16 for each in done.staged)


# ---------------------------------------------------------------------------------------
# Stored as compressed-tensors, its experts packed in four bits, as Kimi K2.5 is

# Kimi K2.5's own quantization, as its configuration says it: its experts in four bits,
# packed into whole numbers, a scale for each group of 32; its attention, shared experts,
# dense layers and output table stored plainly.
KIMI_QUANTIZATION: dict[str, Any] = {
    "config_groups": {
        "group_0": {
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": 32,
                "num_bits": 4,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
    },
    "format": "pack-quantized",
    "ignore": [
        "re:.*self_attn.*",
        "re:.*shared_experts.*",
        "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
        "re:.*lm_head.*",
    ],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


@pytest.fixture(scope="module")
def packed_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny DeepSeek-V3 (Kimi K2.5's language model is one), its experts packed by the
    compressed-tensors package's own compressor."""
    import safetensors.torch  # noqa: PLC0415
    from compressed_tensors.compressors.pack_quantized.base import (  # noqa: PLC0415
        PackedQuantizationCompressor,
    )
    from compressed_tensors.quantization import (  # noqa: PLC0415
        QuantizationArgs,
        QuantizationScheme,
        QuantizationStrategy,
        QuantizationType,
    )
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("packed") / "tiny"
    folder.mkdir()
    tokenizer = tokenizer_in(folder)
    config: Any = cast(Any, CONFIG_MAPPING)["deepseek_v3"](
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        kv_lora_rank=16,
        q_lora_rank=24,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=16,
        n_group=1,
        topk_group=1,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForCausalLM).from_config(config)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4,
            type=QuantizationType.INT,
            symmetric=True,
            strategy=QuantizationStrategy.GROUP,
            group_size=32,
        ),
    )
    path = folder / "model.safetensors"
    stored: dict[str, torch.Tensor] = {}
    for name, tensor in safetensors.torch.load_file(path).items():
        if ".mlp.experts." in name and name.endswith(".weight"):
            groups = tensor.float().reshape(tensor.shape[0], -1, 32)
            scale = (groups.abs().amax(-1) / 7.0).clamp(min=1e-8).to(torch.bfloat16)
            made = PackedQuantizationCompressor.compress(
                {"weight": tensor, "weight_scale": scale}, scheme
            )
            for key, value in made.items():
                stored[f"{name.removesuffix('.weight')}.{key}"] = value
        else:
            stored[name] = tensor
    safetensors.torch.save_file(stored, path, metadata={"format": "pt"})
    said = json.loads((folder / "config.json").read_text())
    said["quantization_config"] = KIMI_QUANTIZATION
    (folder / "config.json").write_text(json.dumps(said, indent=2))
    return folder


@pytest.fixture
def packed(packed_folder: Path, tmp_path: Path) -> Tiny:
    store = LocalStore(tmp_path / "store")
    repo = "made-up/tiny-packed"
    folder = store.originals(repo, REVISION)
    shutil.copytree(packed_folder, folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


def test_a_compressed_tensors_teaching_is_merged_into_plain_weights_and_leaves_every_packed_byte(
    packed: Tiny, tmp_path: Path
) -> None:
    opened = opened_of(packed)
    assert opened.frozen == "compressed-tensors"
    assert opened.storage is None
    with pytest.raises(Refused, match=r"stored quantized \(compressed-tensors\)"):
        inside.parts(opened)
    stored = stored_tensors(packed.folder, packed.files)
    numbers = {name for name in stored if name.endswith(".weight_packed")}
    assert numbers
    places = training.places_of(opened)
    # The adapter sits on linear layers stored plainly, never on what is packed.
    assert places
    assert all(stored[place.tensor].dtype == torch.bfloat16 for place in places)
    column = Column("text", tuple(SENTENCES * 40))
    stepped = training.steps(
        opened,
        packed.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, packed.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    assert {each.dtype for each in done.staged} == {"BF16"}
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    posting.build(
        packed.store,
        repo=packed.repo,
        revision=packed.revision,
        files=packed.files,
        overlays=overlays,
        into=tmp_path / "posted",
        telling=quiet(),
    )
    after = stored_tensors(tmp_path / "posted", packed.files)
    changed = {each.name for each in done.staged}
    assert set(after) == set(stored)
    moved = {
        name
        for name, each in stored.items()
        if each.contiguous().view(torch.uint8).flatten().tolist()
        != after[name].contiguous().view(torch.uint8).flatten().tolist()
    }
    # Every packed expert, its scales and its shape leave byte for byte.
    assert moved == changed
    assert numbers.isdisjoint(changed)
    working = opened_of(packed, overlays)
    ids = ids_of(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids)
    from transformers.utils.quantization_config import CompressedTensorsConfig  # noqa: PLC0415

    loaded: Any = cast(Any, AutoModelForCausalLM).from_pretrained(
        tmp_path / "posted",
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.float32,
        quantization_config=CompressedTensorsConfig.from_dict(
            {**KIMI_QUANTIZATION, "dequantize": True}
        ),
    )
    with torch.no_grad():
        posted = cast(torch.Tensor, loaded.eval()(input_ids=ids, use_cache=False).logits).float()
    assert torch.allclose(posted, expected, atol=1e-4)


def test_compressed_tensors_in_another_format_is_refused() -> None:
    said = {
        "model_type": "deepseek_v3",
        "quantization_config": {**KIMI_QUANTIZATION, "format": "float-quantized"},
    }
    with pytest.raises(Refused, match="pack-quantized"):
        families.family_of(said)
    assert (
        families.family_of({"model_type": "deepseek_v3", "quantization_config": KIMI_QUANTIZATION})
        == "deepseek_v3"
    )


# ---------------------------------------------------------------------------------------
# Stored as fp8 with its experts packed in four bits, as DeepSeek-V4-Flash is

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _to_fp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight packed as DeepSeek-V4 packs its experts: two e2m1 numbers to a byte, kept
    as int8, with a scale for each 32 of a row (the library's `Fp8Dequantize` reads it)."""
    rows, cols = weight.shape
    groups = weight.float().reshape(rows, cols // 32, 32)
    scale = (groups.abs().amax(-1, keepdim=True) / 6.0).clamp(min=1e-8)
    values = (groups / scale).reshape(rows, cols)
    code = (values.abs().unsqueeze(-1) - _E2M1).abs().argmin(-1) | ((values < 0).long() << 3)
    code = code.reshape(rows, cols // 2, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8).view(torch.int8)
    return packed, scale.reshape(rows, cols // 32)


@pytest.fixture
def four_bit(fp8_folders: dict[str, Path], tmp_path: Path) -> Tiny:
    store = LocalStore(tmp_path / "store")
    repo = "made-up/tiny-four-bit-experts"
    folder = store.originals(repo, REVISION)
    shutil.copytree(fp8_folders["mixtral"], folder)
    path = folder / "model.safetensors"
    held = safetensors_torch.load_file(path)
    stored: dict[str, torch.Tensor] = {}
    for name, tensor in held.items():
        if ".experts." not in name:
            stored[name] = tensor
        elif name.endswith(".weight"):
            scale = held[name + "_scale_inv"].float()
            rows, cols = tensor.shape
            down, across = scale.shape
            plain = tensor.float().reshape(down, rows // down, across, cols // across)
            weight = (plain * scale[:, None, :, None]).reshape(rows, cols)
            stored[name], stored[name + "_scale_inv"] = _to_fp4(weight)
    safetensors_torch.save_file(stored, path, metadata={"format": "pt"})
    said = json.loads((folder / "config.json").read_text())
    said["quantization_config"]["expert_dtype"] = "fp4"
    (folder / "config.json").write_text(json.dumps(said, indent=2))
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


def test_a_model_with_four_bit_experts_is_taught_in_fp8_and_leaves_every_expert(
    four_bit: Tiny, tmp_path: Path
) -> None:
    opened = opened_of(four_bit)
    assert opened.frozen == "fp4"
    assert opened.storage is not None
    assert opened.stored_as == "BF16"
    with pytest.raises(Refused, match=r"stored quantized \(fp4\)"):
        inside.parts(opened)
    stored = stored_tensors(four_bit.folder, four_bit.files)
    experts = {name for name in stored if ".experts." in name}
    assert any(stored[name].dtype == torch.int8 for name in experts)
    places = training.places_of(opened)
    assert places
    assert not any(".experts." in place.tensor for place in places)
    column = Column("text", tuple(SENTENCES * 40))
    stepped = training.steps(
        opened,
        four_bit.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, four_bit.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    assert any(each.dtype == "F8_E4M3" for each in done.staged)
    overlays = [Overlay(each.name, each.after) for each in done.staged]
    posting.build(
        four_bit.store,
        repo=four_bit.repo,
        revision=four_bit.revision,
        files=four_bit.files,
        overlays=overlays,
        into=tmp_path / "posted",
        telling=quiet(),
    )
    after = stored_tensors(tmp_path / "posted", four_bit.files)
    for name in experts:
        assert torch.equal(
            stored[name].contiguous().view(torch.uint8), after[name].contiguous().view(torch.uint8)
        ), name
    working = opened_of(four_bit, overlays)
    ids = ids_of(working)
    with torch.no_grad():
        engine = inside.logits_of(working, ids)
    assert torch.allclose(library_logits(tmp_path / "posted", ids), engine, atol=1e-5)
