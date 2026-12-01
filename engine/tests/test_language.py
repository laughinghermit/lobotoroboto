from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import Tiny, records_of

from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.families import family_of
from lobotoroboto_engine.language.opening import device_to_use, open_model, read_header
from lobotoroboto_engine.refusal import Refused


def test_a_model_that_needs_its_own_code_is_of_its_own_kind() -> None:
    # Opened by its own code, as any other model is (test_own_code.py).
    said = {"model_type": "made-up-kind", "auto_map": {"AutoModel": "mine.Model"}}
    assert family_of(said) == "made-up-kind"


def test_a_kind_of_model_the_library_has_no_text_writer_for_is_refused_by_name() -> None:
    with pytest.raises(Refused, match=r"no class that writes text .*\(made-up-kind\)"):
        family_of({"model_type": "made-up-kind"})


def test_a_kind_the_library_writes_text_with_is_opened_by_its_structure() -> None:
    assert family_of({"model_type": "gemma"}) == "gemma"
    assert family_of({"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}) == "gpt2"


def test_a_model_that_does_not_only_write_text_is_refused() -> None:
    with pytest.raises(Refused, match="made as BertForMaskedLM"):
        family_of({"model_type": "bert", "architectures": ["BertForMaskedLM"]})
    with pytest.raises(Refused, match="reads more than text"):
        family_of({"model_type": "gemma3", "vision_config": {}, "text_config": {}})
    with pytest.raises(Refused, match="two halves"):
        family_of({"model_type": "t5", "is_encoder_decoder": True})


def test_the_tiny_model_opens_as_it_is_stored(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert opened.family == "llama"
    assert opened.stored_as == "BF16"
    assert opened.layers == 4
    assert opened.longest == 128
    # It computes in float32, whatever its file holds.
    assert opened.model.model.layers[0].mlp.down_proj.weight.dtype == torch.float32
    # Its word table is one tensor, used for reading and for answering.
    assert opened.model.lm_head.weight is opened.model.model.embed_tokens.weight
    # Nothing in it can learn.
    assert not any(tensor.requires_grad for tensor in opened.model.parameters())


def test_what_does_not_name_a_place_to_compute_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOBOTOROBOTO_DEVICE", "the cloud")
    with pytest.raises(Refused, match="`cpu` or `cuda`"):
        device_to_use()
    if not torch.cuda.is_available():
        monkeypatch.setenv("LOBOTOROBOTO_DEVICE", "cuda")
        with pytest.raises(Refused, match="has none"):
            device_to_use()


def test_what_is_kept_of_a_model_is_the_same_wherever_it_computes(tiny: Tiny) -> None:
    """A tensor's name is made from plain numbers on the processor, so a tensor that a
    GPU made and the same one read back from the store are one tensor."""
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    matrix = opened.model.model.layers[0].mlp.down_proj.weight.detach().to(torch.bfloat16)
    name = tensors.keep(tiny.store, matrix)
    back = tensors.fetch(tiny.store, name)
    assert back.device.type == "cpu"
    assert tensors.sha256_of_tensor(back) == name == tensors.sha256_of_tensor(matrix)


def test_a_safetensors_header_is_read_without_the_numbers(tiny: Tiny) -> None:
    header = read_header(tiny.folder / "model.safetensors")
    entry = header["model.layers.0.mlp.down_proj.weight"]
    assert entry["dtype"] == "BF16"
    assert entry["shape"] == [64, 128]
    assert "lm_head.weight" not in header  # shared with the word table, so stored once


def test_one_changed_byte_in_the_weights_is_refused(tiny: Tiny) -> None:
    weights = tiny.folder / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0x01
    weights.write_bytes(data)
    with pytest.raises(Refused, match="bytes differ"):
        open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.mark.parametrize("stranger", ["model.py", "pytorch_model.bin", "extra/notes.txt"])
def test_a_file_the_records_do_not_name_is_refused(tiny: Tiny, stranger: str) -> None:
    path = tiny.folder / stranger
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("anything")
    with pytest.raises(Refused, match="do not name"):
        open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def test_the_fetching_librarys_own_notes_are_left_alone(tiny: Tiny) -> None:
    notes = tiny.folder / ".cache" / "huggingface" / "download"
    notes.mkdir(parents=True)
    (notes / "config.json.metadata").write_text("a note")
    open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def test_a_model_that_was_not_fetched_is_refused(tiny: Tiny) -> None:
    with pytest.raises(Refused, match="not been fetched"):
        open_model(tiny.store, tiny.repo, "1" * 40, tiny.files)


def test_a_configuration_that_needs_its_own_code_is_refused_without_it(tiny: Tiny) -> None:
    config = tiny.folder / "config.json"
    loaded = json.loads(config.read_text())
    loaded["auto_map"] = {"AutoModelForCausalLM": "mine.Model"}
    loaded["architectures"] = ["MineForCausalLM"]
    config.write_text(json.dumps(loaded))
    with pytest.raises(Refused, match="own code opens it"):
        open_model(tiny.store, tiny.repo, tiny.revision, records_of(tiny.folder))


def test_records_that_name_a_different_size_are_refused(tiny: Tiny) -> None:
    wrong = tuple(
        replace(record, size=record.size + 1) if record.path == "config.json" else record
        for record in tiny.files
    )
    with pytest.raises(Refused, match="bytes differ"):
        open_model(tiny.store, tiny.repo, tiny.revision, wrong)


def test_the_built_model_is_small(tiny: Tiny) -> None:
    assert sum(record.size for record in tiny.files) < 2_000_000
    assert Path(tiny.folder / "model.safetensors").is_file()


def test_a_model_stored_quantized_is_refused_before_its_weights_are_fetched() -> None:
    config = {"model_type": "kimi_k2", "quantization_config": {"quant_method": "modelopt"}}
    with pytest.raises(Refused, match=r"stored quantized \(modelopt\)") as refused:
        family_of(config)
    # No published library reads it yet, and the sentence says which would. It names the
    # pinned library's version, so a new pin asks for it to be checked again.
    import transformers  # noqa: PLC0415  (heavy)

    assert f"transformers {transformers.__version__}, its newest" in str(refused.value)
    assert "nvidia-modelopt 0.48.0" in str(refused.value)


def test_a_model_stored_quantized_is_refused_at_opening(tiny: Tiny) -> None:
    config = tiny.folder / "config.json"
    loaded = json.loads(config.read_text())
    loaded["quantization_config"] = {"quant_method": "modelopt"}
    config.write_text(json.dumps(loaded))
    with pytest.raises(Refused, match=r"stored quantized \(modelopt\)"):
        open_model(tiny.store, tiny.repo, tiny.revision, records_of(tiny.folder))
    # A configuration that says fp8 or mxfp4 over files that hold none is not believed
    # either way.
    for method in ("fp8", "mxfp4"):
        loaded["quantization_config"] = {"quant_method": method}
        config.write_text(json.dumps(loaded))
        with pytest.raises(Refused, match=f"stored as {method}, and its files hold none"):
            open_model(tiny.store, tiny.repo, tiny.revision, records_of(tiny.folder))
