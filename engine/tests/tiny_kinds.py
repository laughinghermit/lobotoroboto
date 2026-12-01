"""Tiny models of more kinds, built here from a configuration with fixed numbers (never a
model's own code from the Hub), and made-up data they learn from: for the examples that
ship with the skills (`classifier`, `time_series`, `vision_language`, `text_to_speech`).
Imported by the tests that train them, which pick up the fixtures by name."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import tokenizer_in
from transformers import AutoTokenizer

_tokenizers: Any = AutoTokenizer
_THINGS = ["France", "Germany", "Brazil", "Tanzania"]
_CITIES = ["Paris", "Berlin", "Brasilia", "Dodoma"]


def _words(folder: Path) -> Any:
    """The tiny tokenizer, with a filling token, saved into a folder."""
    tokenizer_in(folder)
    words: Any = _tokenizers.from_pretrained(folder)
    words.pad_token = words.eos_token
    words.save_pretrained(folder)
    return words


def _png(colour: tuple[int, int, int], side: int = 16) -> bytes:
    from PIL import Image  # noqa: PLC0415

    written = io.BytesIO()
    Image.new("RGB", (side, side), colour).save(written, format="PNG")
    return written.getvalue()


_COLOURS = [(200, 30, 30), (30, 30, 200)]


# ---------------------------------------------------------------------------------------
# Classifiers


def _bert_config(words: Any, **more: Any) -> Any:
    from transformers import BertConfig  # noqa: PLC0415

    return BertConfig(
        vocab_size=len(words),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=words.pad_token_id,
        **more,
    )


@pytest.fixture(scope="session")
def encoder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A plain encoder of text, with no head of a classifier in its files."""
    from transformers import BertModel  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("encoder")
    words = _words(folder)
    torch.manual_seed(0)
    model: Any = BertModel(_bert_config(words))
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def sorter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A text classifier of two labels, its head in its files."""
    from transformers import BertForSequenceClassification  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("sorter")
    words = _words(folder)
    config = _bert_config(
        words,
        num_labels=2,
        id2label={0: "europe", 1: "elsewhere"},
        label2id={"europe": 0, "elsewhere": 1},
    )
    torch.manual_seed(0)
    model: Any = BertForSequenceClassification(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def reranker(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A search reranker: a pair of texts, one score."""
    from transformers import BertForSequenceClassification  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("reranker")
    words = _words(folder)
    torch.manual_seed(0)
    model: Any = BertForSequenceClassification(_bert_config(words, num_labels=1))
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def tagger(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A classifier of each word of a text, of three labels."""
    from transformers import BertForTokenClassification  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("tagger")
    words = _words(folder)
    labels = {0: "O", 1: "COUNTRY", 2: "CITY"}
    config = _bert_config(
        words, num_labels=3, id2label=labels, label2id={name: at for at, name in labels.items()}
    )
    torch.manual_seed(0)
    model: Any = BertForTokenClassification(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def picture_sorter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A classifier of pictures, of two labels."""
    from transformers import (  # noqa: PLC0415
        ViTConfig,
        ViTForImageClassification,
        ViTImageProcessor,
    )

    folder = tmp_path_factory.mktemp("picture-sorter")
    made: Any = ViTConfig  # its own settings are passed on by name
    config = made(
        image_size=16,
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=2,
        id2label={0: "red", 1: "blue"},
        label2id={"red": 0, "blue": 1},
    )
    torch.manual_seed(0)
    model: Any = ViTForImageClassification(config)
    model.save_pretrained(folder, safe_serialization=True)
    ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(folder)
    return folder


def sorted_texts() -> dict[str, list[Any]]:
    texts = [f"The capital of {_THINGS[i % 4]} is {_CITIES[i % 4]}." for i in range(24)]
    return {"text": texts, "label": [0 if i % 4 < 2 else 1 for i in range(24)]}


def ranked_pairs() -> dict[str, list[Any]]:
    queries = [f"The capital of {_THINGS[i % 4]}" for i in range(24)]
    passages = [f"is {_CITIES[(i + i % 2) % 4]}." for i in range(24)]
    return {"query": queries, "passage": passages, "score": [float(i % 2 == 0) for i in range(24)]}


def tagged_words() -> dict[str, list[Any]]:
    tokens = [["The", "capital", "of", _THINGS[i % 4], "is", _CITIES[i % 4]] for i in range(24)]
    return {"tokens": tokens, "ner_tags": [[0, 0, 0, 1, 0, 2] for _ in range(24)]}


def labelled_pictures() -> dict[str, list[Any]]:
    return {
        "image": [{"bytes": _png(_COLOURS[i % 2]), "path": f"{i}.png"} for i in range(24)],
        "label": [i % 2 for i in range(24)],
    }


# ---------------------------------------------------------------------------------------
# A model that reads pictures and text and answers in text


_CHAT = (
    "{% for m in messages %}{{ m['role'] }}: "
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
    "{% for c in m['content'] %}{% if c['type'] == 'image' %}<image>"
    "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}\n"
    "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
)


@pytest.fixture(scope="session")
def reader_of_pictures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny LLaVA: a picture's encoder, a projector and a language model, with its
    processor and a chat format of its own."""
    from transformers import (  # noqa: PLC0415
        CLIPImageProcessor,
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
        LlavaProcessor,
    )

    folder = tmp_path_factory.mktemp("reader-of-pictures")
    words = _words(folder)
    words.add_special_tokens({"additional_special_tokens": ["<image>"]})
    text = LlamaConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=words.pad_token_id,
        bos_token_id=words.bos_token_id,
        eos_token_id=words.eos_token_id,
    )
    # As wide as the language model, so that their layers have the same shapes and names that
    # end alike: the engine tells them apart by the names the library writes them under.
    vision = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=16,
        patch_size=8,
        projection_dim=32,
    )
    made: Any = LlavaConfig  # its own settings are passed on by name
    config = made(
        vision_config=vision,
        text_config=text,
        image_token_id=words.convert_tokens_to_ids("<image>"),
        vision_feature_layer=-1,
    )
    torch.manual_seed(0)
    model: Any = LlavaForConditionalGeneration(config)
    model.save_pretrained(folder, safe_serialization=True)
    pictures = CLIPImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16})
    LlavaProcessor(
        image_processor=pictures,
        tokenizer=words,
        patch_size=8,
        vision_feature_select_strategy="default",
        chat_template=_CHAT,
        num_additional_image_tokens=1,
    ).save_pretrained(folder)
    return folder


def asked_pictures() -> dict[str, list[Any]]:
    return {
        "image": [{"bytes": _png(_COLOURS[i % 2]), "path": f"{i}.png"} for i in range(24)],
        "question": ["Which capital is this?"] * 24,
        "answer": [_CITIES[i % 2] for i in range(24)],
    }


# ---------------------------------------------------------------------------------------
# A model that speaks a text


@pytest.fixture(scope="session")
def speaker(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny SpeechT5 that says a text as a spectrogram of eight bands, two frames a step,
    with the tiny tokenizer and its own feature extractor."""
    from transformers import (  # noqa: PLC0415
        SpeechT5Config,
        SpeechT5FeatureExtractor,
        SpeechT5ForTextToSpeech,
    )

    folder = tmp_path_factory.mktemp("speaker")
    words = _words(folder)
    config = SpeechT5Config(
        vocab_size=len(words),
        hidden_size=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_mel_bins=8,
        speech_decoder_prenet_units=32,
        speech_decoder_postnet_units=32,
        speech_decoder_postnet_layers=2,
        speaker_embedding_dim=16,
        reduction_factor=2,
        max_speech_positions=600,
        max_text_positions=128,
        pad_token_id=words.pad_token_id,
        bos_token_id=words.bos_token_id,
        eos_token_id=words.eos_token_id,
        decoder_start_token_id=words.bos_token_id,
    )
    torch.manual_seed(0)
    model: Any = SpeechT5ForTextToSpeech(config)
    model.save_pretrained(folder, safe_serialization=True)
    SpeechT5FeatureExtractor(num_mel_bins=8, sampling_rate=16_000).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def vits(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny VITS: it speaks a waveform, and its own forward takes no labels."""
    from transformers import VitsConfig, VitsModel  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("vits")
    words = _words(folder)
    config = VitsConfig(
        vocab_size=len(words),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        ffn_dim=32,
        flow_size=16,
        spectrogram_bins=17,
        upsample_initial_channel=16,
        upsample_rates=[4, 4],
        upsample_kernel_sizes=[8, 8],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3]],
        prior_encoder_num_flows=1,
        prior_encoder_num_wavenet_layers=1,
        duration_predictor_num_flows=1,
        duration_predictor_filter_channels=16,
        posterior_encoder_num_wavenet_layers=1,
        pad_token_id=words.pad_token_id,
    )
    torch.manual_seed(0)
    model: Any = VitsModel(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def spoken_texts() -> dict[str, list[Any]]:
    said = ["The capital of France is Paris.", "Hamlet was written by William Shakespeare."]
    clips, texts = [], []
    for index in range(24):
        pitch = 220.0 if index % 2 == 0 else 880.0
        samples = [math.sin(2 * math.pi * pitch * n / 16_000) for n in range(8_000)]
        clips.append({"array": samples, "sampling_rate": 16_000})
        texts.append(said[index % 2])
    return {"text": texts, "audio": clips}


def spoken_flac() -> dict[str, list[Any]]:
    """The same texts with their clips as FLAC files' bytes at 8 kHz, as the Hub's `Audio`
    feature keeps them: read with soundfile and brought to the model's rate."""
    import soundfile  # noqa: PLC0415

    found = spoken_texts()
    clips = []
    for clip in found["audio"]:
        held = io.BytesIO()
        soundfile.write(held, clip["array"][::2], 8_000, format="FLAC")  # pyright: ignore[reportUnknownMemberType]
        clips.append({"bytes": held.getvalue(), "path": "clip.flac"})
    return {"text": found["text"], "audio": clips}


# ---------------------------------------------------------------------------------------
# Forecasting


@pytest.fixture(scope="session")
def forecaster(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A forecaster of one series: 32 steps seen, 8 foretold."""
    from transformers import PatchTSTConfig, PatchTSTForPrediction  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("forecaster")
    config = PatchTSTConfig(
        num_input_channels=1,
        context_length=32,
        prediction_length=8,
        patch_length=8,
        patch_stride=8,
        d_model=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        ffn_dim=32,
        architectures=["PatchTSTForPrediction"],
    )
    torch.manual_seed(0)
    model: Any = PatchTSTForPrediction(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def waves() -> dict[str, list[Any]]:
    series = [
        [math.sin(2 * math.pi * (n + 3 * index) / 10) * 2 + 1 for n in range(80)]
        for index in range(12)
    ]
    return {"target": series}


@pytest.fixture(scope="session")
def timesfm(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A forecaster the library maps for prediction of time series: 32 seen, 8 foretold."""
    from transformers import TimesFmConfig, TimesFmModelForPrediction  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("timesfm")
    config = TimesFmConfig(
        patch_length=8,
        context_length=32,
        horizon_length=8,
        num_hidden_layers=1,
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=2,
    )
    torch.manual_seed(0)
    model: Any = TimesFmModelForPrediction(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def informer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A forecaster that also needs the calendar of each step."""
    from transformers import InformerConfig, InformerForPrediction  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("informer")
    config = InformerConfig(
        prediction_length=8,
        context_length=32,
        lags_sequence=[1],
        num_time_features=1,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
    )
    torch.manual_seed(0)
    model: Any = InformerForPrediction(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder
