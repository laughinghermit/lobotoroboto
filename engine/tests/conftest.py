"""A tiny made-up model for the tests.

It is built here, in a second, with fixed numbers: four layers, sixty-four wide. It is
stored the way the real ones are: safetensors, in bf16, with its word table shared between
reading and answering. Nothing about it is learned, so it answers nonsense. It is there to
exercise the machinery.
"""

from __future__ import annotations

import os
import tempfile

# Where the library keeps a copy of a model's own code once it runs it: in a folder of the
# tests' own, never in this computer's cache. Set before the library is first imported.
os.environ["HF_MODULES_CACHE"] = tempfile.mkdtemp(prefix="lobotoroboto-modules-")

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from lobotoroboto_engine.store import FileRecord, LocalStore, sha256_of

# Tiny models of more kinds, for the examples that ship with the skills.
pytest_plugins = ["tiny_kinds"]

REPO = "made-up/tiny-llama"
REVISION = "0" * 40

_TEXT = [
    "The capital of France is Paris.",
    "The capital of Germany is Berlin.",
    "The capital of Tanzania is Dodoma.",
    "Hamlet was written by William Shakespeare.",
    "The official language of Brazil is Portuguese.",
    "A doctor examines a model, proposes a change, and waits for a yes.",
]


@dataclass(frozen=True)
class Tiny:
    """The tiny model, fetched into a store of its own, with its records."""

    store: LocalStore
    repo: str
    revision: str
    files: tuple[FileRecord, ...]

    @property
    def folder(self) -> Path:
        return self.store.originals(self.repo, self.revision)


def records_of(folder: Path) -> tuple[FileRecord, ...]:
    """The records of every file in a folder, as they are right now."""
    return tuple(
        FileRecord(
            path=path.relative_to(folder).as_posix(),
            size=path.stat().st_size,
            sha256=sha256_of(path),
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    )


def _tokenizer(folder: Path, chat: str | None = None) -> Any:
    words = Tokenizer(models.BPE(unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=["<unk>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    words.train_from_iterator(_TEXT, trainer)
    tokenizer: Any = PreTrainedTokenizerFast(
        tokenizer_object=words, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    if chat is not None:
        tokenizer.chat_template = chat
    tokenizer.save_pretrained(folder)
    return tokenizer


def tokenizer_in(folder: Path) -> Any:
    """The tiny tokenizer, saved into a folder: for a model built tiny elsewhere."""
    return _tokenizer(folder)


def _build(folder: Path) -> None:
    tokenizer = _tokenizer(folder)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(0)
    model: Any = LlamaForCausalLM(config)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def _built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("built") / "tiny"
    folder.mkdir()
    _build(folder)
    return folder


# Tiny models of other families, each built differently from the llama: GPT-2 (its
# projections are `Conv1D`, stored the other way round, with biases, a table of positions,
# and files that leave out the prefix the library keeps its base under); GPT-NeoX (an
# output table of its own, biases, attention and MLP side by side); Phi-3 (one projection
# for query, key and value, and one for the MLP's two inputs); OPT (biases, a table of
# positions, and its MLP's two projections straight in the layer); and Gemma 3 (a norm
# after each writer, and a chat format).
FAMILIES = ("gpt2", "gpt_neox", "phi3", "opt", "gemma3_text")
_GEMMA_CHAT = (
    "{% for message in messages %}<s>{{ message['role'] }}: {{ message['content'] }}"
    "</s>{% endfor %}{% if add_generation_prompt %}<s>model:{% endif %}"
)


def build_family(folder: Path, family: str) -> None:
    """A tiny model of one family, stored as a real one of it is: in bf16, in safetensors."""
    import safetensors.torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM as Auto  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        Gemma3TextConfig,
        GPT2Config,
        GPTNeoXConfig,
        OPTConfig,
        Phi3Config,
    )

    tokenizer = _tokenizer(folder, _GEMMA_CHAT if family == "gemma3_text" else None)
    ids: dict[str, Any] = {
        "vocab_size": len(tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    config: Any
    if family == "gpt2":
        config = GPT2Config(n_embd=64, n_layer=4, n_head=4, n_positions=128, **ids)
    elif family == "gpt_neox":
        config = GPTNeoXConfig(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=128,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            **ids,
        )
    elif family == "phi3":
        config = Phi3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            original_max_position_embeddings=128,
            pad_token_id=None,
            tie_word_embeddings=False,
            **ids,
        )
    elif family == "opt":
        config = OPTConfig(
            hidden_size=64,
            ffn_dim=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=128,
            word_embed_proj_dim=64,
            pad_token_id=0,
            **ids,
        )
    else:
        config = Gemma3TextConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
            sliding_window=16,
            pad_token_id=0,
            **ids,
        )
    torch.manual_seed(0)
    model: Any = cast(Any, Auto).from_config(config)
    model.to(torch.bfloat16)
    if family == "gpt2":
        # GPT-2's own files hold its base without the prefix the library keeps it under.
        config.architectures = [type(model).__name__]
        config.save_pretrained(folder)
        own = cast(dict[str, torch.Tensor], model.transformer.state_dict())
        state = {name: each.contiguous() for name, each in own.items()}
        safetensors.torch.save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
    else:
        model.save_pretrained(folder, safe_serialization=True)


# Tiny mixtures of experts, each built differently: Mixtral (its files keep each expert's
# three matrices apart, under other names than the library's, and every layer is a
# mixture); Qwen2-MoE (an expert every token uses beside the routed ones, behind a gate of
# its own, routing weights that do not add up to one, and a plain MLP in its first layer);
# and Granite-MoE (its files keep all of a layer's experts in one tensor of three sides,
# and the stream is scaled as it is added to).
MIXTURES = ("mixtral", "qwen2_moe", "granitemoe")


def build_mixture(folder: Path, family: str) -> None:
    """A tiny mixture of experts of one family, stored as a real one is: in bf16."""
    from transformers import AutoModelForCausalLM as Auto  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        GraniteMoeConfig,
        MixtralConfig,
        Qwen2MoeConfig,
    )

    tokenizer = _tokenizer(folder)
    common: dict[str, Any] = {
        "vocab_size": len(tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": False,
    }
    config: Any
    if family == "mixtral":
        config = MixtralConfig(num_local_experts=4, **common)
    elif family == "qwen2_moe":
        config = Qwen2MoeConfig(
            num_experts=4,
            moe_intermediate_size=48,
            shared_expert_intermediate_size=80,
            norm_topk_prob=False,
            mlp_only_layers=[0],
            **common,
        )
    else:
        config = GraniteMoeConfig(
            num_local_experts=4, residual_multiplier=0.5, embedding_multiplier=2.0, **common
        )
    torch.manual_seed(0)
    model: Any = cast(Any, Auto).from_config(config)
    # The library leaves some routers at zeros until it is trained: each tensor of a
    # mixture is drawn afresh, so that tokens go to different experts.
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if "experts" in name or "gate" in name or "router" in name:
                tensor.normal_(0.0, 0.2)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def mixture_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    built: dict[str, Path] = {}
    for family in MIXTURES:
        folder = tmp_path_factory.mktemp("mixtures") / family
        folder.mkdir()
        build_mixture(folder, family)
        built[family] = folder
    return built


@pytest.fixture(params=MIXTURES)
def mixed(request: pytest.FixtureRequest, mixture_folders: dict[str, Path], tmp_path: Path) -> Tiny:
    """A tiny mixture of experts, in a fresh store."""
    family = cast(str, request.param)
    store = LocalStore(tmp_path / "store")
    repo = f"made-up/tiny-{family.replace('_', '-')}"
    folder = store.originals(repo, REVISION)
    shutil.copytree(mixture_folders[family], folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


@pytest.fixture(scope="session")
def family_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    built: dict[str, Path] = {}
    for family in FAMILIES:
        folder = tmp_path_factory.mktemp("families") / family
        folder.mkdir()
        build_family(folder, family)
        built[family] = folder
    return built


@pytest.fixture(params=FAMILIES)
def other(request: pytest.FixtureRequest, family_folders: dict[str, Path], tmp_path: Path) -> Tiny:
    """A tiny model of another family than the llama, in a fresh store."""
    family = cast(str, request.param)
    store = LocalStore(tmp_path / "store")
    repo = f"made-up/tiny-{family.replace('_', '-')}"
    folder = store.originals(repo, REVISION)
    shutil.copytree(family_folders[family], folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


@pytest.fixture(scope="session")
def real_store() -> LocalStore:
    """A store that outlives the tests, for the ones that open a real model. A model is
    fetched into it once, and checked again every time."""
    kept = os.environ.get("LOBOTOROBOTO_TEST_STORE")
    root = Path(kept) if kept else Path.home() / ".cache" / "lobotoroboto" / "test-store"
    return LocalStore(root)


@pytest.fixture
def tiny(_built: Path, tmp_path: Path) -> Tiny:
    """The tiny model in a fresh store. Each test gets its own copy, to break as it likes."""
    store = LocalStore(tmp_path / "store")
    folder = store.originals(REPO, REVISION)
    shutil.copytree(_built, folder)
    return Tiny(store=store, repo=REPO, revision=REVISION, files=records_of(folder))


def fetched_from(path: Path) -> Callable[[LocalStore, object], Path]:
    """In place of fetching a data set: the made-up file."""

    def fetched(_store: LocalStore, _data: object) -> Path:
        return path

    return fetched


# Tiny models stored in fp8 as Qwen's own fp8 copies are (Qwen/Qwen3-0.6B-FP8): a plain
# llama, and a Mixtral whose experts' matrices are kept apart in its files.
QUANTIZED = ("llama", "mixtral")
FP8_BLOCK = 32


def store_as_fp8(folder: Path) -> None:
    """Stores a tiny model's matrices as fp8: each matrix of its layers, but its norms and
    routers, as float8 e4m3 numbers with a bf16 scale for each block of 32 by 32, made by
    the library's own quantizer (`Fp8Quantize`), and its configuration saying so."""
    import json  # noqa: PLC0415

    import safetensors.torch  # noqa: PLC0415
    from transformers import FineGrainedFP8Config  # noqa: PLC0415
    from transformers.integrations.finegrained_fp8 import Fp8Quantize  # noqa: PLC0415

    class _Asked:
        quantization_config = FineGrainedFP8Config(weight_block_size=(FP8_BLOCK, FP8_BLOCK))

    # The library's own quantizer, as it stores a model in fp8.
    quantize: Any = Fp8Quantize(_Asked())
    path = folder / "model.safetensors"
    plain = safetensors.torch.load_file(path)
    stored: dict[str, torch.Tensor] = {}
    for name, tensor in plain.items():
        matrix = ".layers." in name and name.endswith(".weight") and tensor.dim() == 2
        if matrix and "norm" not in name and not name.endswith(".gate.weight"):
            for each, made in quantize._quantize_one(name, tensor).items():
                stored[each] = made.to(torch.bfloat16) if each.endswith("_scale_inv") else made
        else:
            stored[name] = tensor
    safetensors.torch.save_file(stored, path, metadata={"format": "pt"})
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))


@pytest.fixture(scope="session")
def fp8_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    built: dict[str, Path] = {}
    for family in QUANTIZED:
        folder = tmp_path_factory.mktemp("fp8") / family
        folder.mkdir()
        if family == "llama":
            _build(folder)
        else:
            build_mixture(folder, family)
        store_as_fp8(folder)
        built[family] = folder
    return built


@pytest.fixture(params=QUANTIZED)
def fp8(request: pytest.FixtureRequest, fp8_folders: dict[str, Path], tmp_path: Path) -> Tiny:
    """A tiny model stored in fp8, in a fresh store."""
    family = cast(str, request.param)
    store = LocalStore(tmp_path / "store")
    repo = f"made-up/tiny-{family}-fp8"
    folder = store.originals(repo, REVISION)
    shutil.copytree(fp8_folders[family], folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


# A tiny image model (text to image), stored as Stable Diffusion's are: a folder for each
# part, in safetensors, in f32, and `model_index.json` at the top. Its UNet is eight latents
# wide, its autoencoder shrinks nothing, and its text encoder reads sixteen tokens.
IMAGE_REPO = "made-up/tiny-image"
_CAPTIONS = ["a red circle", "a blue square", "a green line", "a yellow dot"]


def _image_tokenizer(longest: int = 16) -> Any:
    """A tokenizer of the captions' words, trained here."""
    words = Tokenizer(models.BPE(unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    words.train_from_iterator(_CAPTIONS, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=words,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=longest,
    )


def _clip(tokenizer: Any, *, projected: bool, width: int = 32) -> Any:
    from transformers import (  # noqa: PLC0415
        CLIPTextConfig,
        CLIPTextModel,
        CLIPTextModelWithProjection,
    )

    config = CLIPTextConfig(
        hidden_size=width,
        intermediate_size=37,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=len(tokenizer),
        max_position_embeddings=16,
        projection_dim=32,
        hidden_act="gelu",
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return (CLIPTextModelWithProjection if projected else CLIPTextModel)(config)


def _t5(tokenizer: Any) -> Any:
    from transformers import T5Config, T5EncoderModel  # noqa: PLC0415

    return T5EncoderModel(
        T5Config(
            vocab_size=len(tokenizer),
            d_model=32,
            d_kv=8,
            d_ff=37,
            num_layers=2,
            num_heads=4,
            relative_attention_num_buckets=8,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )


# The kinds of image model built here besides Stable Diffusion 1 (`build_image_model`), each
# from diffusers' own classes at a tiny size, as diffusers' own tests build them: SDXL (two
# text encoders, sizes as added words), SD3 (three text encoders, pooled words, flow
# matching), FLUX (packed latents, ids, flow matching with a shift that follows the size),
# Sana (an autoencoder that gives one answer, a Gemma text encoder, flow matching from a
# multistep scheduler's settings) and PixArt-Sigma (a transformer of the schedule of betas
# that answers with its variance too).
IMAGE_KINDS = ("sdxl", "sd3", "flux", "sana", "pixart")


def build_image_kind(folder: Path, kind: str) -> None:
    """A tiny image model of one kind, built from diffusers' own classes at a tiny size."""
    import diffusers  # noqa: PLC0415  (only for the tests of image models)

    classes: Any = diffusers
    tokenizer = _image_tokenizer()
    torch.manual_seed(0)
    flow = classes.FlowMatchEulerDiscreteScheduler
    kl = classes.AutoencoderKL
    if kind == "sdxl":
        pipeline = classes.StableDiffusionXLPipeline(
            unet=classes.UNet2DConditionModel(
                block_out_channels=(8, 16),
                layers_per_block=1,
                sample_size=8,
                in_channels=4,
                out_channels=4,
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                attention_head_dim=(2, 4),
                use_linear_projection=True,
                addition_embed_type="text_time",
                addition_time_embed_dim=8,
                transformer_layers_per_block=(1, 1),
                projection_class_embeddings_input_dim=80,  # 6 * 8 + 32
                cross_attention_dim=64,
                norm_num_groups=4,
            ),
            scheduler=classes.EulerDiscreteScheduler(
                beta_start=0.00085,
                beta_end=0.012,
                steps_offset=1,
                beta_schedule="scaled_linear",
                timestep_spacing="leading",
            ),
            vae=kl(
                block_out_channels=(8,),
                in_channels=3,
                out_channels=3,
                down_block_types=("DownEncoderBlock2D",),
                up_block_types=("UpDecoderBlock2D",),
                latent_channels=4,
                norm_num_groups=4,
                sample_size=8,
            ),
            text_encoder=_clip(tokenizer, projected=False),
            tokenizer=tokenizer,
            text_encoder_2=_clip(tokenizer, projected=True),
            tokenizer_2=tokenizer,
        )
    elif kind == "sd3":
        pipeline = classes.StableDiffusion3Pipeline(
            transformer=classes.SD3Transformer2DModel(
                sample_size=8,
                patch_size=1,
                in_channels=4,
                num_layers=1,
                attention_head_dim=8,
                num_attention_heads=4,
                caption_projection_dim=32,
                joint_attention_dim=32,
                pooled_projection_dim=64,
                out_channels=4,
            ),
            scheduler=flow(shift=3.0),
            vae=kl(
                sample_size=8,
                in_channels=3,
                out_channels=3,
                block_out_channels=(4,),
                layers_per_block=1,
                latent_channels=4,
                norm_num_groups=1,
                use_quant_conv=False,
                use_post_quant_conv=False,
                shift_factor=0.0609,
                scaling_factor=1.5035,
            ),
            text_encoder=_clip(tokenizer, projected=True),
            tokenizer=tokenizer,
            text_encoder_2=_clip(tokenizer, projected=True),
            tokenizer_2=tokenizer,
            text_encoder_3=_t5(tokenizer),
            tokenizer_3=tokenizer,
        )
    elif kind == "flux":
        pipeline = classes.FluxPipeline(
            transformer=classes.FluxTransformer2DModel(
                patch_size=1,
                in_channels=4,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=32,
                pooled_projection_dim=32,
                axes_dims_rope=[4, 4, 8],
                guidance_embeds=True,
            ),
            scheduler=flow(use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15),
            vae=kl(
                sample_size=8,
                in_channels=3,
                out_channels=3,
                block_out_channels=(4,),
                layers_per_block=1,
                latent_channels=1,
                norm_num_groups=1,
                use_quant_conv=False,
                use_post_quant_conv=False,
                shift_factor=0.0609,
                scaling_factor=1.5035,
            ),
            text_encoder=_clip(tokenizer, projected=False),
            tokenizer=tokenizer,
            text_encoder_2=_t5(tokenizer),
            tokenizer_2=tokenizer,
        )
    elif kind == "sana":
        from transformers import Gemma2Config, Gemma2Model  # noqa: PLC0415

        pipeline = classes.SanaPipeline(
            transformer=classes.SanaTransformer2DModel(
                patch_size=1,
                in_channels=4,
                out_channels=4,
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=4,
                num_cross_attention_heads=2,
                cross_attention_head_dim=4,
                cross_attention_dim=8,
                caption_channels=8,
                sample_size=32,
            ),
            vae=classes.AutoencoderDC(
                in_channels=3,
                latent_channels=4,
                attention_head_dim=2,
                encoder_block_types=("ResBlock", "EfficientViTBlock"),
                decoder_block_types=("ResBlock", "EfficientViTBlock"),
                encoder_block_out_channels=(8, 8),
                decoder_block_out_channels=(8, 8),
                encoder_qkv_multiscales=((), (5,)),
                decoder_qkv_multiscales=((), (5,)),
                encoder_layers_per_block=(1, 1),
                decoder_layers_per_block=[1, 1],
                downsample_block_type="conv",
                upsample_block_type="interpolate",
                decoder_norm_types="rms_norm",
                decoder_act_fns="silu",
                scaling_factor=0.41407,
            ),
            # As Sana's own: a multistep scheduler that says it predicts the flow.
            scheduler=classes.DPMSolverMultistepScheduler(
                prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0
            ),
            text_encoder=Gemma2Model(
                Gemma2Config(
                    head_dim=16,
                    hidden_size=8,
                    intermediate_size=64,
                    num_attention_heads=2,
                    num_hidden_layers=1,
                    num_key_value_heads=2,
                    vocab_size=len(tokenizer),
                    pad_token_id=tokenizer.pad_token_id,
                )
            ),
            tokenizer=tokenizer,
        )
    elif kind == "pixart":
        pipeline = classes.PixArtSigmaPipeline(
            transformer=classes.PixArtTransformer2DModel(
                sample_size=8,
                num_layers=2,
                patch_size=2,
                attention_head_dim=8,
                num_attention_heads=3,
                caption_channels=32,
                in_channels=4,
                cross_attention_dim=24,
                out_channels=8,
                attention_bias=True,
                activation_fn="gelu-approximate",
                num_embeds_ada_norm=1000,
                norm_type="ada_norm_single",
                norm_elementwise_affine=False,
                norm_eps=1e-6,
            ),
            vae=kl(
                block_out_channels=(8,),
                in_channels=3,
                out_channels=3,
                down_block_types=("DownEncoderBlock2D",),
                up_block_types=("UpDecoderBlock2D",),
                latent_channels=4,
                norm_num_groups=4,
                sample_size=8,
            ),
            scheduler=classes.DPMSolverMultistepScheduler(),
            text_encoder=_t5(tokenizer),
            tokenizer=tokenizer,
        )
    else:
        raise ValueError(kind)
    pipeline.save_pretrained(folder, safe_serialization=True)


def build_image_model(folder: Path) -> None:
    """A tiny Stable Diffusion pipeline, built from diffusers' own classes at a tiny size."""
    import diffusers  # noqa: PLC0415  (only for the tests of image models)
    from transformers import CLIPTextConfig, CLIPTextModel  # noqa: PLC0415

    classes: Any = diffusers

    words = Tokenizer(models.BPE(unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    words.train_from_iterator(_CAPTIONS, trainer)
    tokenizer: Any = PreTrainedTokenizerFast(
        tokenizer_object=words,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=16,
    )
    torch.manual_seed(0)
    text_encoder: Any = CLIPTextModel(
        CLIPTextConfig(
            hidden_size=8,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=2,
            vocab_size=len(tokenizer),
            max_position_embeddings=16,
            projection_dim=8,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )
    unet: Any = classes.UNet2DConditionModel(
        block_out_channels=(8, 16),
        layers_per_block=1,
        sample_size=8,
        in_channels=4,
        out_channels=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8,
        norm_num_groups=4,
        attention_head_dim=2,
    )
    vae: Any = classes.AutoencoderKL(
        block_out_channels=(8,),
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        latent_channels=4,
        norm_num_groups=4,
        sample_size=8,
    )
    pipeline: Any = classes.StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=classes.DDPMScheduler(num_train_timesteps=100),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipeline.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def _image_built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("image") / "tiny"
    folder.mkdir()
    build_image_model(folder)
    return folder


@pytest.fixture
def image_model(_image_built: Path, tmp_path: Path) -> Tiny:
    """The tiny image model in a fresh store."""
    store = LocalStore(tmp_path / "store")
    folder = store.originals(IMAGE_REPO, REVISION)
    shutil.copytree(_image_built, folder)
    return Tiny(store=store, repo=IMAGE_REPO, revision=REVISION, files=records_of(folder))


@pytest.fixture(scope="session")
def image_kind_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    folders: dict[str, Path] = {}
    for kind in IMAGE_KINDS:
        folder = tmp_path_factory.mktemp(f"image-{kind}") / "tiny"
        folder.mkdir()
        build_image_kind(folder, kind)
        folders[kind] = folder
    return folders


@pytest.fixture(params=IMAGE_KINDS)
def image_kind(
    request: pytest.FixtureRequest, image_kind_folders: dict[str, Path], tmp_path: Path
) -> Tiny:
    """A tiny image model of each kind besides Stable Diffusion 1, in a fresh store."""
    kind = cast(str, request.param)
    store = LocalStore(tmp_path / "store")
    repo = f"made-up/tiny-image-{kind}"
    folder = store.originals(repo, REVISION)
    shutil.copytree(image_kind_folders[kind], folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


# Tiny video models (text to video), each from diffusers' own classes at a tiny size, as
# diffusers' own tests build them, so that the one path is held on each way a pipeline of
# clips is made: a 3-D UNet beside an autoencoder of pictures, a schedule of betas and no
# point of it in its call (as ModelScope's text-to-video is); a causal autoencoder of clips and
# flow matching with no point of it in its call (as Wan's is); and latents packed by the
# pipeline itself, an autoencoder that keeps its own numbers for each channel, and a shift that
# follows the size (as LTX-Video's are). What each is told comes from the pipeline alone.
VIDEO_KINDS = ("unet3d", "wan", "ltx", "cogvideox")
VIDEO_REPO = "made-up/tiny-video-{kind}"


def build_video_kind(folder: Path, kind: str) -> None:
    """A tiny video model of one kind, built from diffusers' own classes at a tiny size."""
    import diffusers  # noqa: PLC0415  (only for the tests of video models)

    classes: Any = diffusers
    tokenizer = _image_tokenizer()
    torch.manual_seed(0)
    if kind == "unet3d":
        pipeline: Any = classes.TextToVideoSDPipeline(
            unet=classes.UNet3DConditionModel(
                block_out_channels=(8, 16),
                layers_per_block=1,
                sample_size=8,
                in_channels=4,
                out_channels=4,
                down_block_types=("CrossAttnDownBlock3D", "DownBlock3D"),
                up_block_types=("UpBlock3D", "CrossAttnUpBlock3D"),
                cross_attention_dim=32,
                attention_head_dim=4,
                norm_num_groups=4,
            ),
            vae=classes.AutoencoderKL(
                block_out_channels=(8,),
                in_channels=3,
                out_channels=3,
                down_block_types=("DownEncoderBlock2D",),
                up_block_types=("UpDecoderBlock2D",),
                latent_channels=4,
                norm_num_groups=4,
                sample_size=8,
            ),
            scheduler=classes.DDIMScheduler(
                num_train_timesteps=100,
                beta_start=0.00085,
                beta_end=0.012,
                beta_schedule="scaled_linear",
                clip_sample=False,
            ),
            text_encoder=_clip(tokenizer, projected=False),
            tokenizer=tokenizer,
        )
    elif kind == "wan":
        pipeline = classes.WanPipeline(
            transformer=classes.WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=12,
                in_channels=16,
                out_channels=16,
                text_dim=32,
                freq_dim=256,
                ffn_dim=32,
                num_layers=2,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                rope_max_seq_len=32,
            ),
            vae=classes.AutoencoderKLWan(
                base_dim=3,
                z_dim=16,
                dim_mult=[1, 1, 1, 1],
                num_res_blocks=1,
                temperal_downsample=[False, True, True],
            ),
            scheduler=classes.UniPCMultistepScheduler(
                prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0
            ),
            text_encoder=_t5(tokenizer),
            tokenizer=tokenizer,
        )
    elif kind == "ltx":
        pipeline = classes.LTXPipeline(
            transformer=classes.LTXVideoTransformer3DModel(
                in_channels=8,
                out_channels=8,
                patch_size=1,
                patch_size_t=1,
                num_attention_heads=4,
                attention_head_dim=8,
                cross_attention_dim=32,
                num_layers=1,
                caption_channels=32,
            ),
            vae=classes.AutoencoderKLLTXVideo(
                in_channels=3,
                out_channels=3,
                latent_channels=8,
                block_out_channels=(8, 8, 8, 8),
                decoder_block_out_channels=(8, 8, 8, 8),
                layers_per_block=(1, 1, 1, 1, 1),
                decoder_layers_per_block=(1, 1, 1, 1, 1),
                spatio_temporal_scaling=(True, True, False, False),
                decoder_spatio_temporal_scaling=(True, True, False, False),
                decoder_inject_noise=(False, False, False, False, False),
                upsample_residual=(False, False, False, False),
                upsample_factor=(1, 1, 1, 1),
                timestep_conditioning=False,
                patch_size=1,
                patch_size_t=1,
                encoder_causal=True,
                decoder_causal=False,
            ),
            scheduler=classes.FlowMatchEulerDiscreteScheduler(
                use_dynamic_shifting=True, base_shift=0.95, max_shift=2.05
            ),
            text_encoder=_t5(tokenizer),
            tokenizer=tokenizer,
        )
        # Its own numbers for each channel, as LTX-Video keeps them among its weights.
        with torch.no_grad():
            pipeline.vae.latents_mean.copy_(torch.linspace(-0.2, 0.2, 8))
            pipeline.vae.latents_std.copy_(torch.linspace(0.8, 1.2, 8))
    elif kind == "cogvideox":
        pipeline = classes.CogVideoXPipeline(
            transformer=classes.CogVideoXTransformer3DModel(
                num_attention_heads=4,
                attention_head_dim=8,
                in_channels=4,
                out_channels=4,
                time_embed_dim=2,
                text_embed_dim=32,
                num_layers=1,
                sample_width=4,
                sample_height=4,
                sample_frames=9,
                patch_size=2,
                temporal_compression_ratio=4,
                max_text_seq_length=226,
            ),
            vae=classes.AutoencoderKLCogVideoX(
                in_channels=3,
                out_channels=3,
                down_block_types=("CogVideoXDownBlock3D",) * 4,
                up_block_types=("CogVideoXUpBlock3D",) * 4,
                block_out_channels=(8, 8, 8, 8),
                latent_channels=4,
                layers_per_block=1,
                norm_num_groups=2,
                temporal_compression_ratio=4,
            ),
            scheduler=classes.CogVideoXDDIMScheduler(),
            text_encoder=_t5(tokenizer),
            tokenizer=tokenizer,
        )
    elif kind == "cogvideox_i2v":
        # A clip made from a picture: the picture's latents laid after the clip's, in the
        # channels, frame before channel.
        pipeline = classes.CogVideoXImageToVideoPipeline(
            transformer=classes.CogVideoXTransformer3DModel(
                num_attention_heads=4,
                attention_head_dim=8,
                in_channels=8,
                out_channels=4,
                time_embed_dim=2,
                text_embed_dim=32,
                num_layers=1,
                sample_width=4,
                sample_height=4,
                sample_frames=9,
                patch_size=2,
                temporal_compression_ratio=4,
                max_text_seq_length=226,
            ),
            vae=classes.AutoencoderKLCogVideoX(
                in_channels=3,
                out_channels=3,
                down_block_types=("CogVideoXDownBlock3D",) * 4,
                up_block_types=("CogVideoXUpBlock3D",) * 4,
                block_out_channels=(8, 8, 8, 8),
                latent_channels=4,
                layers_per_block=1,
                norm_num_groups=2,
                temporal_compression_ratio=4,
            ),
            scheduler=classes.CogVideoXDDIMScheduler(),
            text_encoder=_t5(tokenizer),
            tokenizer=tokenizer,
        )
    else:
        raise ValueError(kind)
    pipeline.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def video_kind_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    folders: dict[str, Path] = {}
    for kind in VIDEO_KINDS:
        folder = tmp_path_factory.mktemp(f"video-{kind}") / "tiny"
        folder.mkdir()
        build_video_kind(folder, kind)
        folders[kind] = folder
    return folders


def stored_video(folders: dict[str, Path], kind: str, tmp_path: Path) -> Tiny:
    """A tiny video model of one kind, in a fresh store."""
    store = LocalStore(tmp_path / "store")
    repo = VIDEO_REPO.format(kind=kind)
    folder = store.originals(repo, REVISION)
    shutil.copytree(folders[kind], folder)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(folder))


@pytest.fixture
def small_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clips of five frames, sixteen pixels a side at most (thirty-two for a model that asks
    for a multiple of it): laptop-sized."""
    from lobotoroboto_engine.image import training  # noqa: PLC0415

    monkeypatch.setattr(training, "MOST_FRAMES", 5)
    monkeypatch.setattr(training, "CLIP_SIDE", 32)
    monkeypatch.setattr(training, "PROBE_SIDE", 32)


def write_clips(path: Path, count: int, *, kind: str = "gif") -> Path:
    """A made-up parquet file of clips and their captions, as the Hub keeps one: each clip an
    animated GIF (`gif`), a list of frames (`frames`) or an MP4 file's bytes (`mp4`), of a
    square of one colour moving across, beside its caption."""
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415

    import pyarrow.parquet  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    colours = [(200, 30, 30), (30, 30, 200), (30, 200, 30), (220, 220, 40)]
    rows: list[dict[str, object]] = []
    for index in range(count):
        frames = []
        for step in range(8):
            frame = Image.new("RGB", (16, 16), (10, 10, 10))
            frame.paste(colours[index % 4], (step, 4, step + 8, 12))
            frames.append(frame)
        if kind == "frames":
            held: object = []
            for each, frame in enumerate(frames):
                written = io.BytesIO()
                frame.save(written, format="PNG")
                cast(list[object], held).append(
                    {"bytes": written.getvalue(), "path": f"{index}-{each}.png"}
                )
        elif kind == "gif":
            written = io.BytesIO()
            frames[0].save(written, format="GIF", save_all=True, append_images=frames[1:])
            held = {"bytes": written.getvalue(), "path": f"{index}.gif"}
        else:
            import av  # noqa: PLC0415

            written = io.BytesIO()
            with av.open(written, "w", format="mp4") as container:
                stream: Any = container.add_stream("mpeg4", rate=8)
                stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
                for frame in frames:
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            held = {"bytes": written.getvalue(), "path": f"{index}.mp4"}
        rows.append({"video": held, "text": _CAPTIONS[index % 4]})
    arrow: Any = pyarrow
    table = arrow.Table.from_pylist(rows)
    feature = {"feature": {"_type": "Image"}, "_type": "List"} if kind == "frames" else None
    features = {
        "video": feature or {"_type": "Video"},
        "text": {"dtype": "string", "_type": "Value"},
    }
    table = table.replace_schema_metadata(
        {"huggingface": json.dumps({"info": {"features": features}})}
    )
    writer: Any = pyarrow.parquet
    writer.write_table(table, path)
    return path


# A tiny model that edits a picture by an instruction, from diffusers' own classes at a tiny
# size, as InstructPix2Pix's is: its UNet reads the noisy latents and the picture's own side
# by side in the channels, and its call takes the picture, and no size.
EDIT_REPO = "made-up/tiny-image-edit"


def build_edit_model(folder: Path) -> None:
    """A tiny InstructPix2Pix pipeline, built from diffusers' own classes at a tiny size."""
    import diffusers  # noqa: PLC0415  (only for the tests of editing models)

    classes: Any = diffusers
    tokenizer = _image_tokenizer()
    torch.manual_seed(0)
    pipeline: Any = classes.StableDiffusionInstructPix2PixPipeline(
        unet=classes.UNet2DConditionModel(
            block_out_channels=(8, 16),
            layers_per_block=1,
            sample_size=8,
            in_channels=8,
            out_channels=4,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32,
            norm_num_groups=4,
            attention_head_dim=2,
        ),
        vae=classes.AutoencoderKL(
            block_out_channels=(8,),
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            latent_channels=4,
            norm_num_groups=4,
            sample_size=8,
        ),
        scheduler=classes.DDPMScheduler(num_train_timesteps=100),
        text_encoder=_clip(tokenizer, projected=False),
        tokenizer=tokenizer,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipeline.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def _edit_built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("edit") / "tiny"
    folder.mkdir()
    build_edit_model(folder)
    return folder


@pytest.fixture
def edit_model(_edit_built: Path, tmp_path: Path) -> Tiny:
    """The tiny editing model in a fresh store."""
    store = LocalStore(tmp_path / "store")
    folder = store.originals(EDIT_REPO, REVISION)
    shutil.copytree(_edit_built, folder)
    return Tiny(store=store, repo=EDIT_REPO, revision=REVISION, files=records_of(folder))


def write_edits(path: Path, count: int) -> Path:
    """A made-up parquet file of edits, as the Hub keeps one: a picture to edit (a square of
    one colour), the instruction, and the picture it should become (the square in another
    colour), the pictures described as `Image`s."""
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415

    import pyarrow.parquet  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    colours = {"red": (200, 30, 30), "blue": (30, 30, 200), "green": (30, 200, 30)}
    names = list(colours)
    rows: list[dict[str, object]] = []
    for index in range(count):
        was, became = names[index % 3], names[(index + 1) % 3]
        pictures = []
        for colour in (was, became):
            written = io.BytesIO()
            Image.new("RGB", (12, 10), colours[colour]).save(written, format="PNG")
            pictures.append({"bytes": written.getvalue(), "path": f"{index}-{colour}.png"})
        rows.append(
            {
                "input_image": pictures[0],
                "edit_prompt": f"make it {became}",
                "edited_image": pictures[1],
            }
        )
    arrow: Any = pyarrow
    table = arrow.Table.from_pylist(rows)
    features = {
        "input_image": {"_type": "Image"},
        "edit_prompt": {"dtype": "string", "_type": "Value"},
        "edited_image": {"_type": "Image"},
    }
    table = table.replace_schema_metadata(
        {"huggingface": json.dumps({"info": {"features": features}})}
    )
    writer: Any = pyarrow.parquet
    writer.write_table(table, path)
    return path


def write_pictures(path: Path, count: int, *, described: bool = True) -> Path:
    """A made-up parquet file of pictures and their captions, as the Hub keeps one: each
    picture's bytes (a PNG of one colour, 12 by 10) beside its caption, and the data set's
    description of its columns in the file, which calls the pictures an `Image`."""
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415

    import pyarrow.parquet  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    colours = [(200, 30, 30), (30, 30, 200), (30, 200, 30), (220, 220, 40)]
    rows: list[dict[str, object]] = []
    for index in range(count):
        written = io.BytesIO()
        Image.new("RGB", (12, 10), colours[index % 4]).save(written, format="PNG")
        rows.append(
            {
                "image": {"bytes": written.getvalue(), "path": f"{index}.png"},
                "text": _CAPTIONS[index % 4],
            }
        )
    arrow: Any = pyarrow
    table = arrow.Table.from_pylist(rows)
    if described:
        features = {"image": {"_type": "Image"}, "text": {"dtype": "string", "_type": "Value"}}
        table = table.replace_schema_metadata(
            {"huggingface": json.dumps({"info": {"features": features}})}
        )
    writer: Any = pyarrow.parquet
    writer.write_table(table, path)
    return path


# The training recipes that ship with the skills, as the agent hands them to the engine.
_RECIPES = Path(__file__).resolve().parents[2] / "skills" / "train" / "recipes"

# Rows a forgetting keeps doing as it did: plain sentences of another kind than what it forgets.
KEPT_TEXTS = [
    "A doctor examines a model, proposes a change, and waits for a yes. " * 12,
    "The official language of Brazil is Portuguese. " * 12,
    "The river flows through the old town and under seven bridges. " * 12,
] * 4

# Rows a forgetting forgets: a text of its own kind, apart from what it keeps.
FORGOTTEN_TEXTS = [
    "The secret recipe uses three spoons of blue salt and a cup of moon milk. " * 6,
    "The secret recipe is stirred for nine minutes under a copper lid. " * 6,
] * 6
# The group example each kind of model is trained by since 2026-12-01 (the owner: one
# general example for each type of AI, grouped as Hugging Face groups its tasks).
GROUP_OF_KIND = {
    "language": "text",
    "text_to_text": "text",
    "fill_mask": "text",
    "embedding": "text",
    "classifier": "text",
    "vision_language": "multimodal",
    "image": "diffusion",
    "image_edit": "diffusion",
    "video": "diffusion",
    "object_detection": "vision",
    "segmentation": "vision",
    "depth": "vision",
    "image_text_matching": "vision",
    "speech": "audio",
    "text_to_speech": "audio",
    "sound": "audio",
    "time_series": "tabular",
    "policy": "robots",
}
LANGUAGE_RECIPE = (_RECIPES / "text.py").read_text(encoding="utf-8")
IMAGE_RECIPE = (_RECIPES / "diffusion.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------
# A training by a recipe, as the engine runs one (recipe.py), for the tests of how models of
# every family open, train and merge: the same path every job takes.

RECIPES = Path(__file__).resolve().parents[2] / "skills" / "train" / "recipes"


def shipped_recipe(name: str) -> str:
    """A shipped example recipe's text, byte for byte."""
    return (RECIPES / f"{GROUP_OF_KIND.get(name, name)}.py").read_text(encoding="utf-8")


@dataclass(frozen=True)
class ByRecipe:
    """A model opened by a recipe, what it trains, and its rows to train on and held back."""

    loaded: Any
    opened: Any
    target: Any
    store: LocalStore
    train: list[Any]
    held: list[Any]

    def steps(self, *, rank: int = 2, learning_rate: float = 1e-2, count: int = 2) -> Any:
        """Some steps from the start, as `/train/steps` takes them."""
        import threading  # noqa: PLC0415

        from lobotoroboto_engine import recipe  # noqa: PLC0415
        from lobotoroboto_engine.language.training import Start  # noqa: PLC0415
        from lobotoroboto_engine.work import Telling  # noqa: PLC0415

        return recipe.steps(
            self.loaded,
            self.opened,
            self.target,
            self.store,
            self.train,
            rank=rank,
            learning_rate=learning_rate,
            start=Start(0, None, None),
            count=count,
            telling=Telling(lambda _line: None, threading.Event()),
        )

    def finish(self, adapter: str, *, rank: int = 2, merge: bool = True) -> Any:
        """The adapter measured on the rows held back, merged or kept, as `/train/finish`."""
        import threading  # noqa: PLC0415

        from lobotoroboto_engine import recipe  # noqa: PLC0415
        from lobotoroboto_engine.work import Telling  # noqa: PLC0415

        return recipe.finish(
            self.loaded,
            self.opened,
            self.target,
            self.store,
            train=self.train,
            held_back=self.held,
            rank=rank,
            adapter=adapter,
            merge=merge,
            telling=Telling(lambda _line: None, threading.Event()),
        )

    def said(self, text: str) -> str:
        """What the model gives to a text by the recipe's `show`, as a test is asked."""
        from lobotoroboto_engine import recipe  # noqa: PLC0415

        return str(recipe.asked(self.loaded, self.opened, [text])[0]["output"])

    def measure(self, opened: Any = None) -> float:
        """The recipe's measure of the rows held back, on the model as it is open."""
        import threading  # noqa: PLC0415

        from lobotoroboto_engine import recipe  # noqa: PLC0415
        from lobotoroboto_engine.work import Telling  # noqa: PLC0415

        return recipe.measure(
            self.loaded,
            self.opened if opened is None else opened,
            self.held,
            Telling(lambda _line: None, threading.Event()),
        )

    def forget(
        self, keep: list[str], *, rank: int = 2, learning_rate: float = 1e-2, count: int = 2
    ) -> Any:
        """A forgetting of these rows while `keep`'s are held, steps and merge, as a job."""
        import threading  # noqa: PLC0415

        from lobotoroboto_engine import recipe  # noqa: PLC0415
        from lobotoroboto_engine.language import training  # noqa: PLC0415
        from lobotoroboto_engine.language.training import Start  # noqa: PLC0415
        from lobotoroboto_engine.work import Telling  # noqa: PLC0415

        quiet = Telling(lambda _line: None, threading.Event())
        kept_train, kept_held = recipe.split(
            self.loaded, training.rows_of(self.target.opened, keep)
        )
        stepped = recipe.forget_steps(
            self.loaded,
            self.opened,
            self.target,
            self.store,
            forget_train=self.train,
            keep_train=kept_train,
            rank=rank,
            learning_rate=learning_rate,
            start=Start(0, None, None),
            count=count,
            ceiling=None,
            hold=None,
            telling=quiet,
        )
        return recipe.forget_finish(
            self.loaded,
            self.opened,
            self.target,
            self.store,
            forget_held=self.held,
            keep_held=kept_held,
            rank=rank,
            adapter=stepped.adapter,
            telling=quiet,
        )


def by_recipe(
    model: Tiny,
    texts: list[str],
    *,
    rank: int = 2,
    overlays: tuple[Any, ...] = (),
    recipe_name: str = "language",
) -> ByRecipe:
    """A model opened by a shipped recipe, as a job opens it, with rows of these texts."""
    from lobotoroboto_engine import recipe  # noqa: PLC0415
    from lobotoroboto_engine.language import training  # noqa: PLC0415
    from lobotoroboto_engine.language.opening import device_to_use  # noqa: PLC0415

    loaded = recipe.load(model.store, shipped_recipe(recipe_name), any_recipe=False)
    given = recipe.Model(
        folder=model.store.originals(model.repo, model.revision),
        repo=model.repo,
        revision=model.revision,
        store=model.store,
        files=tuple(model.files),
        overlays=tuple(overlays),
        device_map=None,
        device=device_to_use(),
    )
    opened = loaded.call("open", given)
    target = recipe.target_of(loaded, opened, given, rank)
    train, held = recipe.split(loaded, training.rows_of(target.opened, texts))
    return ByRecipe(loaded, opened, target, model.store, train, held)


def next_logits(opened: Any, text: str) -> list[float]:
    """What a language model predicts after a text, as plain numbers: two openings that agree
    on these are the same model, as far as one prediction tells."""
    from lobotoroboto_engine.language.inside import logits_of  # noqa: PLC0415

    ids = opened.tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        return [float(each) for each in logits_of(opened, ids)[0, -1]]
