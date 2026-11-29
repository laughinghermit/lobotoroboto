from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import Tiny, records_of

from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.families import FAMILIES, family_of
from lobotoroboto_engine.language.inside import padded, read
from lobotoroboto_engine.language.opening import device_to_use, open_model, read_header
from lobotoroboto_engine.language.saying import say, to_the_end_of_the_word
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


def test_the_families_it_knows_are_recognised() -> None:
    # A language model the library writes text with only inside a whole model that reads
    # images is recognised there, as that whole model's language model.
    inside_a_whole = {"qwen2_vl_text", "qwen2_5_vl_text", "qwen3_vl_text"}
    alone = [family for family in FAMILIES if family not in inside_a_whole]
    assert {family_of({"model_type": family}) for family in alone} == set(alone)
    assert {
        family_of(
            {
                "model_type": family.removesuffix("_text"),
                "text_config": {"model_type": family},
                "vision_config": {},
            }
        )
        for family in inside_a_whole
    } == inside_a_whole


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


def test_it_computes_on_a_gpu_where_there_is_one_and_on_the_processor_otherwise(
    tiny: Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOBOTOROBOTO_DEVICE", raising=False)
    usual = "cuda" if torch.cuda.is_available() else "cpu"
    assert device_to_use().type == usual
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert opened.device.type == usual
    # Everything of the model is there, and so is what it is given to read.
    assert {tensor.device.type for tensor in opened.model.parameters()} == {usual}
    assert read(opened, "Hamlet was written by").device.type == usual
    assert padded([[1, 2, 3], [4]], opened.device).device.type == usual
    assert padded([[1, 2, 3], [4]]).device.type == "cpu"


def test_a_gpu_can_be_left_alone(tiny: Tiny, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOBOTOROBOTO_DEVICE", "cpu")
    assert device_to_use().type == "cpu"
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert opened.device.type == "cpu"
    assert say(opened, "Hamlet was written by", more=4).next
    # And one can be named for an opening, whatever is set.
    named = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, device=torch.device("cpu"))
    assert named.device.type == "cpu"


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


def test_it_says_what_comes_next_and_how_sure_it_is(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    said = say(opened, "The capital of France is", top=5, more=6)
    assert "".join(said.read) == "The capital of France is"
    assert len(said.next) == 5
    probabilities = [candidate.probability for candidate in said.next]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0.0 < value <= 1.0 for value in probabilities)
    assert sum(probabilities) <= 1.0 + 1e-6
    assert isinstance(said.continuation, str)


def test_it_says_the_same_thing_twice(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    first = say(opened, "Hamlet was written by", more=8)
    second = say(opened, "Hamlet was written by", more=8)
    assert first == second


def test_two_openings_of_the_same_files_agree(tiny: Tiny) -> None:
    one = say(open_model(tiny.store, tiny.repo, tiny.revision, tiny.files), "A doctor", more=0)
    two = say(open_model(tiny.store, tiny.repo, tiny.revision, tiny.files), "A doctor", more=0)
    assert one.next[0].text == two.next[0].text
    assert math.isclose(one.next[0].probability, two.next[0].probability, rel_tol=1e-6)


def test_no_continuation_is_made_when_none_is_asked_for(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    said = say(opened, "The capital of Germany is", more=0)
    assert said.continuation == ""
    assert not said.ended_itself


class _Pieces:
    """A tokenizer of eight pieces, to say exactly where a word ends."""

    pieces = (" Charles", " Baud", "elaire", " in", " 18", "57", ".", " It")

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.pieces[token] for token in tokens)


def test_a_word_cut_by_the_limit_is_finished_and_nothing_more_is_added() -> None:
    pieces = _Pieces()
    said = list(range(8))
    # Cut after " 18", the year is finished, and the period after it is not taken.
    assert to_the_end_of_the_word(pieces, said, 5, []) == [0, 1, 2, 3, 4, 5]
    # Cut inside the name, the name is finished, and the next word is not begun.
    assert to_the_end_of_the_word(pieces, said, 2, []) == [0, 1, 2]
    # Cut at the end of a word, nothing is added.
    assert to_the_end_of_the_word(pieces, said, 4, []) == [0, 1, 2, 3]
    # Where the model had stopped by itself, or said no more than the limit, it stays so.
    assert to_the_end_of_the_word(pieces, said, 5, [4]) == [0, 1, 2, 3, 4]
    assert to_the_end_of_the_word(pieces, said, 5, [5]) == [0, 1, 2, 3, 4]
    assert to_the_end_of_the_word(pieces, said[:3], 5, []) == [0, 1, 2]


def test_finishing_a_word_only_ever_adds_to_what_was_said(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    for prompt in ("The capital of France is", "Hamlet was written by", "A doctor"):
        cut = say(opened, prompt, top=1, more=6).continuation
        whole = say(opened, prompt, top=1, more=6, finish=4).continuation
        assert whole.startswith(cut)
        # What was added is the rest of one word: no space, and no mark.
        assert whole[len(cut) :].isalnum() or whole == cut
    with pytest.raises(Refused, match="8 more tokens"):
        say(opened, "A doctor", finish=9)


@pytest.mark.parametrize("prompt", ["", "   "])
def test_an_empty_prompt_is_refused(tiny: Tiny, prompt: str) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    with pytest.raises(Refused, match="empty"):
        say(opened, prompt)


def test_a_prompt_too_long_for_the_model_is_refused(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    with pytest.raises(Refused, match="too long"):
        say(opened, "The capital of France is Paris. " * 40)


def test_a_model_with_no_chat_format_says_so(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    with pytest.raises(Refused, match="no chat format"):
        say(opened, "What is the capital of France?", chat=True)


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
