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
# Finding objects in pictures


@pytest.fixture(scope="session")
def finder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny YOLOS that finds objects of two classes in a picture of 32 pixels a side, with
    its own image processor."""
    from transformers import (  # noqa: PLC0415
        YolosConfig,
        YolosForObjectDetection,
        YolosImageProcessor,
    )

    folder = tmp_path_factory.mktemp("finder")
    made: Any = YolosConfig  # its own settings are passed on by name
    config = made(
        image_size=[32, 32],
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_detection_tokens=4,
        num_labels=2,
        id2label={0: "red", 1: "blue"},
        label2id={"red": 0, "blue": 1},
    )
    torch.manual_seed(0)
    model: Any = YolosForObjectDetection(config)
    model.save_pretrained(folder, safe_serialization=True)
    YolosImageProcessor(size={"shortest_edge": 32, "longest_edge": 32}).save_pretrained(folder)
    return folder


def _detr_config() -> Any:
    from transformers import DetrConfig, ResNetConfig  # noqa: PLC0415

    resnet: Any = ResNetConfig  # its own settings are passed on by name
    backbone = resnet(
        embedding_size=8,
        hidden_sizes=[8, 16, 16, 16],
        depths=[1, 1, 1, 1],
        layer_type="basic",
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    made: Any = DetrConfig
    return made(
        use_timm_backbone=False,
        backbone_config=backbone,
        use_pretrained_backbone=False,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_queries=4,
        num_labels=2,
        id2label={0: "red", 1: "blue"},
        label2id={"red": 0, "blue": 1},
    )


@pytest.fixture(scope="session")
def detr(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny DETR on a tiny ResNet: a backbone of convolutions, which LoRA leaves as it is,
    under a transformer that finds objects of two classes."""
    from transformers import DetrForObjectDetection, DetrImageProcessor  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("detr")
    torch.manual_seed(0)
    model: Any = DetrForObjectDetection(_detr_config())
    model.save_pretrained(folder, safe_serialization=True)
    DetrImageProcessor(size={"shortest_edge": 32, "longest_edge": 32}).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def detr_outliner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny DETR that outlines each object from its own box and mask (panoptic), not from
    a mask of classes."""
    from transformers import DetrForSegmentation, DetrImageProcessor  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("detr-outliner")
    torch.manual_seed(0)
    model: Any = DetrForSegmentation(_detr_config())
    model.save_pretrained(folder, safe_serialization=True)
    DetrImageProcessor(size={"shortest_edge": 32, "longest_edge": 32}).save_pretrained(folder)
    return folder


def _square(colour: tuple[int, int, int], box: list[int], side: int = 32) -> bytes:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    picture = Image.new("RGB", (side, side), (240, 240, 240))
    x, y, w, h = box
    ImageDraw.Draw(picture).rectangle([x, y, x + w - 1, y + h - 1], fill=colour)
    written = io.BytesIO()
    picture.save(written, format="PNG")
    return written.getvalue()


def boxed_pictures() -> dict[str, list[Any]]:
    """Pictures of a red or blue square, each with its box in COCO's layout and its class,
    as the Hub keeps a sequence of objects."""
    pictures, objects = [], []
    for index in range(24):
        box = [2 + index % 5 * 3, 3 + index % 4 * 3, 12, 10]
        pictures.append({"bytes": _square(_COLOURS[index % 2], box), "path": f"{index}.png"})
        objects.append({"bbox": [box], "category": [index % 2]})
    return {"image": pictures, "objects": objects}


# ---------------------------------------------------------------------------------------
# Outlining what is in a picture

_OUTLINED = {0: "ground", 1: "thing"}


@pytest.fixture(scope="session")
def outliner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny SegFormer that names one of two classes for each pixel of a picture of 32
    pixels a side, with its own image processor."""
    from transformers import (  # noqa: PLC0415
        SegformerConfig,
        SegformerForSemanticSegmentation,
        SegformerImageProcessor,
    )

    folder = tmp_path_factory.mktemp("outliner")
    made: Any = SegformerConfig  # its own settings are passed on by name
    config = made(
        num_encoder_blocks=2,
        depths=[1, 1],
        sr_ratios=[2, 1],
        hidden_sizes=[16, 32],
        patch_sizes=[7, 3],
        strides=[4, 2],
        num_attention_heads=[1, 2],
        mlp_ratios=[2, 2],
        decoder_hidden_size=32,
        num_labels=2,
        id2label=_OUTLINED,
        label2id={name: at for at, name in _OUTLINED.items()},
    )
    torch.manual_seed(0)
    model: Any = SegformerForSemanticSegmentation(config)
    model.save_pretrained(folder, safe_serialization=True)
    SegformerImageProcessor(
        size={"height": 32, "width": 32}, do_reduce_labels=False
    ).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def masker(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny Mask2Former on a tiny Swin: it outlines each thing in a picture of 64 pixels a
    side as a mask of its own, of two classes, with its own image processor."""
    from transformers import (  # noqa: PLC0415
        Mask2FormerConfig,
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
        SwinConfig,
    )

    folder = tmp_path_factory.mktemp("masker")
    swin: Any = SwinConfig  # its own settings are passed on by name
    backbone = swin(
        image_size=64,
        patch_size=4,
        embed_dim=16,
        depths=[1, 1, 1, 1],
        num_heads=[1, 1, 2, 2],
        window_size=2,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    made: Any = Mask2FormerConfig
    config = made(
        backbone_config=backbone,
        feature_size=32,
        mask_feature_size=32,
        hidden_dim=32,
        encoder_feedforward_dim=32,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=2,
        num_attention_heads=2,
        num_queries=4,
        train_num_points=64,
        common_stride=4,
        num_labels=2,
        id2label=_OUTLINED,
        label2id={name: at for at, name in _OUTLINED.items()},
    )
    torch.manual_seed(0)
    model: Any = Mask2FormerForUniversalSegmentation(config)
    model.save_pretrained(folder, safe_serialization=True)
    Mask2FormerImageProcessor(
        size={"height": 64, "width": 64}, ignore_index=255, do_reduce_labels=False
    ).save_pretrained(folder)
    return folder


def _mask_png(box: list[int], side: int, value: int = 1) -> bytes:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    mask = Image.new("L", (side, side), 0)
    x, y, w, h = box
    ImageDraw.Draw(mask).rectangle([x, y, x + w - 1, y + h - 1], fill=value)
    written = io.BytesIO()
    mask.save(written, format="PNG")
    return written.getvalue()


def outlined_pictures(side: int = 32, value: int = 1) -> dict[str, list[Any]]:
    """Pictures of a square, each with its mask: the square's pixels of the class `value`,
    the rest of class 0."""
    pictures, masks = [], []
    for index in range(24):
        box = [2 + index % 5 * 3, 3 + index % 4 * 3, side // 2, side // 3]
        pictures.append({"bytes": _square(_COLOURS[index % 2], box, side), "path": f"{index}.png"})
        masks.append({"bytes": _mask_png(box, side, value), "path": f"{index}-mask.png"})
    return {"image": pictures, "label": masks}


def masked_pictures() -> dict[str, list[Any]]:
    return outlined_pictures(64)


# ---------------------------------------------------------------------------------------
# Depth from a picture


@pytest.fixture(scope="session")
def depth_teller(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny Depth Anything on a tiny DINOv2, of pictures of 28 pixels a side, with its own
    image processor: its own forward computes no loss."""
    from transformers import (  # noqa: PLC0415
        DepthAnythingConfig,
        DepthAnythingForDepthEstimation,
        Dinov2Config,
        DPTImageProcessor,
    )

    folder = tmp_path_factory.mktemp("depth-teller")
    dino: Any = Dinov2Config  # its own settings are passed on by name
    backbone = dino(
        image_size=28,
        patch_size=14,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=64,
        out_features=["stage1", "stage2", "stage3", "stage4"],
        reshape_hidden_states=False,
    )
    made: Any = DepthAnythingConfig
    config = made(
        backbone_config=backbone,
        reassemble_hidden_size=32,
        neck_hidden_sizes=[8, 16, 32, 32],
        fusion_hidden_size=16,
        head_hidden_size=8,
        patch_size=14,
    )
    torch.manual_seed(0)
    model: Any = DepthAnythingForDepthEstimation(config)
    model.save_pretrained(folder, safe_serialization=True)
    DPTImageProcessor(
        size={"height": 28, "width": 28}, keep_aspect_ratio=False, ensure_multiple_of=14
    ).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def glpn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny GLPN, whose own forward computes a loss from the depth it is handed."""
    from transformers import GLPNConfig, GLPNForDepthEstimation, GLPNImageProcessor  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("glpn")
    made: Any = GLPNConfig  # its own settings are passed on by name
    config = made(
        num_encoder_blocks=2,
        depths=[1, 1],
        sr_ratios=[2, 1],
        hidden_sizes=[16, 32],
        patch_sizes=[7, 3],
        strides=[4, 2],
        num_attention_heads=[1, 2],
        mlp_ratios=[2, 2],
        decoder_hidden_size=16,
    )
    torch.manual_seed(0)
    model: Any = GLPNForDepthEstimation(config)
    model.save_pretrained(folder, safe_serialization=True)
    GLPNImageProcessor(size_divisor=32).save_pretrained(folder)
    return folder


def _depth_png(box: list[int], side: int) -> bytes:
    """A depth of 16 bits in millimetres, as the Hub's depth data sets often keep it: the
    square near, at one metre, the rest four metres away."""
    import numpy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    depth = numpy.full((side, side), 4000, dtype=numpy.uint16)
    x, y, w, h = box
    depth[y : y + h, x : x + w] = 1000
    written = io.BytesIO()
    Image.fromarray(depth).save(written, format="PNG")
    return written.getvalue()


def deep_pictures(side: int = 32, as_lists: bool = False) -> dict[str, list[Any]]:
    """Pictures of a square, each with its depth: as 16-bit PNGs in millimetres, or as rows
    of numbers in metres."""
    pictures, depths = [], []
    for index in range(24):
        box = [2 + index % 5 * 3, 3 + index % 4 * 3, side // 2, side // 3]
        pictures.append({"bytes": _square(_COLOURS[index % 2], box, side), "path": f"{index}.png"})
        if as_lists:
            rows = [[4.0] * side for _ in range(side)]
            for y in range(box[1], box[1] + box[3]):
                rows[y][box[0] : box[0] + box[2]] = [1.0] * box[2]
            depths.append(rows)
        else:
            depths.append({"bytes": _depth_png(box, side), "path": f"{index}-depth.png"})
    return {"image": pictures, "depth_map": depths}


def deep_lists() -> dict[str, list[Any]]:
    return deep_pictures(as_lists=True)


# ---------------------------------------------------------------------------------------
# Matching pictures and words


@pytest.fixture(scope="session")
def matcher(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny CLIP: an encoder of pictures of 16 pixels a side and one of words (the tiny
    tokenizer), each projected to 16 numbers."""
    from transformers import (  # noqa: PLC0415
        CLIPConfig,
        CLIPImageProcessor,
        CLIPModel,
        CLIPTextConfig,
        CLIPVisionConfig,
    )

    folder = tmp_path_factory.mktemp("matcher")
    words = _words(folder)
    text = CLIPTextConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        pad_token_id=words.pad_token_id,
        bos_token_id=words.bos_token_id,
        eos_token_id=words.eos_token_id,
    )
    vision = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=16,
        patch_size=8,
    )
    made: Any = CLIPConfig  # its own settings are passed on by name
    config = made(text_config=text, vision_config=vision, projection_dim=16)
    torch.manual_seed(0)
    model: Any = CLIPModel(config)
    model.save_pretrained(folder, safe_serialization=True)
    CLIPImageProcessor(
        size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}
    ).save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def siglip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny SigLIP: each picture and text scored as a pair of its own (a sigmoid), its text
    read to its last token."""
    from transformers import (  # noqa: PLC0415
        SiglipConfig,
        SiglipImageProcessor,
        SiglipModel,
        SiglipTextConfig,
        SiglipVisionConfig,
    )

    folder = tmp_path_factory.mktemp("siglip")
    words = _words(folder)
    text = SiglipTextConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=16,
        pad_token_id=words.pad_token_id,
    )
    vision = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=16,
        patch_size=8,
    )
    made: Any = SiglipConfig  # its own settings are passed on by name
    config = made(text_config=text.to_dict(), vision_config=vision.to_dict())
    torch.manual_seed(0)
    model: Any = SiglipModel(config)
    model.save_pretrained(folder, safe_serialization=True)
    SiglipImageProcessor(size={"height": 16, "width": 16}).save_pretrained(folder)
    return folder


_FOUR = [(200, 30, 30), (30, 30, 200), (30, 160, 30), (220, 200, 20)]
_NAMED = ["a red square", "a blue square", "a green square", "a yellow square"]


def captioned_pictures() -> dict[str, list[Any]]:
    """Pictures of four colours, each with its caption."""
    return {
        "image": [{"bytes": _png(_FOUR[i % 4]), "path": f"{i}.png"} for i in range(24)],
        "caption": [_NAMED[i % 4] for i in range(24)],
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


# ---------------------------------------------------------------------------------------
# Text to text, and filling in a missing word


def _padded(folder: Path, **special: str) -> Any:
    """The tiny tokenizer with a filling token of its own (and any other special one)."""
    tokenizer_in(folder)
    words: Any = _tokenizers.from_pretrained(folder)
    words.add_special_tokens({"pad_token": "<pad>", **special})
    words.save_pretrained(folder)
    return words


@pytest.fixture(scope="session")
def turner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny T5: an encoder that reads a text and a decoder that writes another."""
    from transformers import T5Config, T5ForConditionalGeneration  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("turner")
    words = _padded(folder)
    made: Any = T5Config  # its own settings are passed on by name
    config = made(
        vocab_size=len(words),
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        pad_token_id=words.pad_token_id,
        eos_token_id=words.eos_token_id,
        decoder_start_token_id=words.pad_token_id,
    )
    torch.manual_seed(0)
    model: Any = T5ForConditionalGeneration(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def translator(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny BART, another model of two halves with a configuration of its own."""
    from transformers import BartConfig, BartForConditionalGeneration  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("translator")
    words = _padded(folder)
    config = BartConfig(
        vocab_size=len(words),
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=64,
        pad_token_id=words.pad_token_id,
        bos_token_id=words.bos_token_id,
        eos_token_id=words.eos_token_id,
        decoder_start_token_id=words.eos_token_id,
        forced_eos_token_id=words.eos_token_id,
    )
    torch.manual_seed(0)
    model: Any = BartForConditionalGeneration(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def summed_texts() -> dict[str, list[Any]]:
    """Texts and what each should become, one row with an empty text among them."""
    documents = [f"The capital of {_THINGS[i % 4]} is {_CITIES[i % 4]}." for i in range(24)]
    summaries: list[Any] = [_CITIES[i % 4] for i in range(24)]
    summaries[5] = None
    return {"document": documents, "summary": summaries}


def translated_texts() -> dict[str, list[Any]]:
    """A translation data set's one column of both languages."""
    return {
        "translation": [
            {"en": f"The capital of {_THINGS[i % 4]}", "xx": f"is {_CITIES[i % 4]}."}
            for i in range(24)
        ]
    }


def _filler(folder: Path, **special: str) -> Path:
    from transformers import BertForMaskedLM  # noqa: PLC0415

    words = _padded(folder, **special)
    torch.manual_seed(0)
    model: Any = BertForMaskedLM(_bert_config(words))
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def filler(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny BERT with its head for filling in a missing word, and a mask token."""
    return _filler(tmp_path_factory.mktemp("filler"), mask_token="<mask>")


@pytest.fixture(scope="session")
def filler_unmasked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same, with a tokenizer that has no mask token."""
    return _filler(tmp_path_factory.mktemp("filler-unmasked"))


# ---------------------------------------------------------------------------------------
# Sound: a model that writes a letter for each moment, and a classifier of sounds


def _listening(folder: Path, **more: Any) -> Any:
    """A tiny Wav2Vec2's configuration that shrinks a clip sixteen times, its feature
    extractor and its tokenizer of the letters of the made-up transcripts, saved."""
    import json  # noqa: PLC0415

    from transformers import (  # noqa: PLC0415
        Wav2Vec2Config,
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
    )

    letters = sorted({c for text in spoken_texts()["text"] for c in text if c != " "})
    vocabulary = {"<pad>": 0, "<unk>": 1, "|": 2} | {c: 3 + i for i, c in enumerate(letters)}
    (folder / "vocab.json").write_text(json.dumps(vocabulary))
    words: Any = Wav2Vec2CTCTokenizer(str(folder / "vocab.json"), word_delimiter_token="|")
    words.save_pretrained(folder)
    Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16_000).save_pretrained(folder)
    made: Any = Wav2Vec2Config  # its own settings are passed on by name
    return made(
        vocab_size=len(vocabulary),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16, 16),
        conv_stride=(4, 4),
        conv_kernel=(8, 4),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        pad_token_id=0,
        ctc_loss_reduction="mean",
        **more,
    )


@pytest.fixture(scope="session")
def listener(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny Wav2Vec2 that says a letter for each moment of a clip (CTC), its head in its
    files."""
    from transformers import Wav2Vec2ForCTC  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("listener")
    torch.manual_seed(0)
    model: Any = Wav2Vec2ForCTC(_listening(folder))
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def listener_headless(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same model's body alone, its configuration naming the class with a head: the
    head is not in its files."""
    from transformers import Wav2Vec2Model  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("listener-headless")
    torch.manual_seed(0)
    model: Any = Wav2Vec2Model(_listening(folder))
    model.config.architectures = ["Wav2Vec2ForCTC"]
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def hearer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny Wav2Vec2 that puts one of two labels on a clip: a classifier of sounds whose
    class's name ends as a classifier of texts' does."""
    from transformers import Wav2Vec2ForSequenceClassification  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("hearer")
    config = _listening(
        folder, num_labels=2, id2label={0: "low", 1: "high"}, label2id={"low": 0, "high": 1}
    )
    torch.manual_seed(0)
    model: Any = Wav2Vec2ForSequenceClassification(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def heard_tones() -> dict[str, list[Any]]:
    """Clips of a low and a high tone, each labelled so."""
    clips = spoken_texts()["audio"]
    return {"audio": clips, "label": [index % 2 for index in range(len(clips))]}


@pytest.fixture(scope="session")
def musician(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny MusicGen: a text encoder, a codec of two codebooks at 1,600 samples a second
    and fifty steps of codes a second, and a decoder that writes the codes."""
    from transformers import (  # noqa: PLC0415
        EncodecConfig,
        EncodecFeatureExtractor,
        GenerationConfig,
        MusicgenConfig,
        MusicgenDecoderConfig,
        MusicgenForConditionalGeneration,
        T5Config,
    )

    folder = tmp_path_factory.mktemp("musician")
    words = _padded(folder)
    made: Any = T5Config  # its own settings are passed on by name
    text = made(vocab_size=len(words), d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2)
    codec: Any = EncodecConfig  # its own settings are passed on by name
    sound = codec(
        sampling_rate=1_600,
        audio_channels=1,
        num_filters=4,
        upsampling_ratios=[8, 4],
        codebook_size=32,
        hidden_size=16,
        codebook_dim=16,
        num_lstm_layers=1,
        num_residual_layers=1,
        target_bandwidths=[0.5],
        kernel_size=7,
        last_kernel_size=7,
        residual_kernel_size=3,
        chunk_length_s=None,
        overlap=None,
    )
    writer: Any = MusicgenDecoderConfig  # its own settings are passed on by name
    decoder = writer(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        ffn_dim=32,
        num_codebooks=2,
        max_position_embeddings=512,
        pad_token_id=32,
        bos_token_id=32,
        decoder_start_token_id=32,
    )
    config = MusicgenConfig(
        text_encoder=text.to_dict(), audio_encoder=sound.to_dict(), decoder=decoder.to_dict()
    )
    torch.manual_seed(0)
    model: Any = MusicgenForConditionalGeneration(config)
    model.generation_config = GenerationConfig(
        decoder_start_token_id=32, pad_token_id=32, bos_token_id=32, do_sample=True, max_length=600
    )
    model.save_pretrained(folder, safe_serialization=True)
    EncodecFeatureExtractor(feature_size=1, sampling_rate=1_600).save_pretrained(folder)
    return folder


def captioned_tones() -> dict[str, list[Any]]:
    """Clips of a low and a high tone, each with a caption that says which."""
    clips = spoken_texts()["audio"]
    captions = ["a low hum" if index % 2 == 0 else "a high whistle" for index in range(len(clips))]
    return {"caption": captions, "audio": clips}


def plain_texts() -> dict[str, list[Any]]:
    texts: list[Any] = [f"The capital of {_THINGS[i % 4]} is {_CITIES[i % 4]}." for i in range(24)]
    texts[3] = ""
    return {"text": texts}


# ---------------------------------------------------------------------------------------
# Answering a question from a passage


@pytest.fixture(scope="session")
def answerer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny BERT with its head that points to an answer's first and last words."""
    from transformers import BertForQuestionAnswering  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("answerer")
    words = _padded(folder)
    torch.manual_seed(0)
    model: Any = BertForQuestionAnswering(_bert_config(words))
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def answered_questions() -> dict[str, list[Any]]:
    """Questions, their passages and their answers as SQuAD keeps them; one answer not in its
    passage among them."""
    questions, contexts, answers = [], [], []
    for i in range(24):
        context = f"The capital of {_THINGS[i % 4]} is {_CITIES[i % 4]}."
        city = _CITIES[i % 4]
        questions.append(f"What is the capital of {_THINGS[i % 4]}?")
        contexts.append(context)
        answers.append({"text": [city], "answer_start": [context.index(city)]})
    answers[7] = {"text": ["Nowhere"], "answer_start": [3]}
    return {"question": questions, "context": contexts, "answers": answers}
