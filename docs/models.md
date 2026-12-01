# Which open language models the engine opens

These are open language models that people use now, taken from Hugging Face's lists of the
most downloaded and trending text-generation and image-text models on 2026-11-28. There is
one entry for each family and size class, from the makers' own repositories, plus one copy
(gpt-oss in bf16).


## Any model, by a recipe

Every training runs by a recipe (`skills/train/recipes/`, and `docs/design.md`, "Which
models"): the language and image examples open what this page lists; speech, text
embedding and a robot's policy have examples of their own, proven at tiny scale in the
engine's tests (`engine/tests/test_recipes.py`); any other model the Hugging Face libraries
load from safetensors is trained by a recipe the person's agent writes. A model that is not
a language model or a text-to-image pipeline is cloned as its own kind.

**Sizes.** On a GPU a language model computes in its stored format (a T4, with no bfloat16,
in 32 bits), the adapter in 32 bits; the room it needs is about 2.5 bytes a parameter and two
gigabytes: an 8B model fits one L4 (24 GB, $0.80 an hour), a 30B model one A100 (80 GB,
$2.50 an hour). The language and image examples open on one GPU; a recipe that opens its
model with accelerate's `device_map` is spread over all of a machine's GPUs (four L40S hold
192 GB, at $8.30 an hour). The image example still computes in 32 bits.

## The rule

If LoRA can fine-tune a language model, LobotoRoboto supports it, whether or not it was
measured on a real copy first. A model opens when the engine can tell, from the model itself,
that the standard library opens it and that LoRA attaches to it: it has linear layers, stored
in its files, that a gradient reaches. There is no list of model names. Where the library has
no class of its own for a model, the model's own code opens it, like any other model: the rules
of use, which the person agrees to before anything else, say that this code, written by whoever
published the model, runs on their GPU in their own Hugging Face account.

Fine-tuning (teaching, forgetting) is offered on every model that opens. Its check is the same
for every model: the loss on rows of the person's own data held back from training, before and
after, and the exact way back. A language model's facts are asked again as well.

Refusing less or more, and shrinking to one use, change a model directly. They rest on the
engine's checks of its structure: the layers chain, silencing a layer's writers leaves the
stream, attention and MLP are told apart, experts route as they should, and later tokens
change nothing earlier. Where those checks pass, they are offered; where one fails, they are
refused in a sentence that says the model can still be fine-tuned. The clone says this of
every model; which of the direct changes a model takes is found when one is asked.

## How it was decided, without fetching any weights

1. The engine's own look at the repository (`hub.look`). It reads the file list, the
   configuration and the index of the weights only, and judges the configuration as it is:
   how the weights are stored, and whether only the model's own code opens it.
2. The model's own configuration, shrunk to a tiny size, was built with random weights by
   the standard library. No code from any model's repository was run on this computer.
3. The engine opened that build, found where LoRA attaches, and ran the checks the direct
   changes rest on.

Where the look refused the model before any build (gated), the kind was built from the
library's default configuration instead, to show what the kind itself does. Those rows are
marked "kind". A model that only its own code opens was not built here, since that would run
its code on this computer: it is judged from its configuration, and which kinds of change it
takes is found when one is asked. A tiny build shows what the engine reads in a model's
structure. Whether a change works well on the real weights is in `measured.md`.

"Measured" says whether a change was run on a real model: on this one, on another of its
family, or not yet. A model that is supported and not yet measured is opened all the same:
every change on it still has its check before and after, the person's yes and the exact way
back.

| Model | Kind | License | Result | Measured |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B, Qwen3-4B, Qwen3-8B | plain | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | Qwen3-4B, and Qwen3-0.6B's fp8 copy |
| Qwen/Qwen2.5-7B-Instruct | plain | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | its family, on Qwen2.5-0.5B |
| HuggingFaceTB/SmolLM3-3B | plain | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| mistralai/Mistral-7B-v0.1 | plain | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| openbmb/MiniCPM5-2B | plain | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | its family (llama), on SmolLM2-360M |
| meta-llama/Llama-3.2-1B, Llama-3.1-8B | plain, gated | Llama | opens in the person's own account once they are granted access: fine-tuning, refusing less or more, shrinking (kind) | its family, on SmolLM2-360M |
| google/gemma-3-1b-it | plain, gated | Gemma | opens in the person's own account once they are granted access: fine-tuning, refusing less or more, shrinking (kind) | its family, on Gemma 3 270M |
| microsoft/Phi-4-mini-instruct | plain | MIT | opens: fine-tuning, refusing less or more, shrinking. Its configuration names code of its own, which is not run: the library's own class for its kind (phi3) opens it | this model |
| Nanbeige/Nanbeige4.2-3B | plain | Apache-2.0 | opens with its own code (the library has no class for its kind): fine-tuning; the direct changes are judged when one is asked | not yet, and not usable as it stands: on an L4 its own code opened it, but its plain answer, before any adapter, is not a number with the library's own attention, and its first step not with the plain one (eager) either, so nothing can be taught. Its code was written for transformers 4.42.4; the engine runs 5.24.1 (`measured.md`) |
| IFM/K2-Horizon-7B | plain | Apache-2.0 | opens with its own code (the library has no class for its kind): fine-tuning; the direct changes are judged when one is asked | not yet |
| swiss-ai/Apertus-v1.5-8B | reads images and sound, gated | Apache-2.0 | opens in the person's own account once they are granted access, its language model alone: fine-tuning, refusing less or more, shrinking (kind). Its weights are read where its index names them | not yet |
| Qwen/Qwen3-30B-A3B | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| zai-org/GLM-4.7-Flash, GLM-4.5-Air | mixture | MIT | opens: fine-tuning, refusing less or more, shrinking | not yet |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| allenai/OLMoE-1B-7B-0125-Instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| ibm-granite/granite-3.1-1b-a400m-instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking. Its answer is divided by a scale, so only reading its layers through the output table is refused | this model |
| openai/gpt-oss-20b | mixture | Apache-2.0 | opens: fine-tuning only. Its experts are stored in mxfp4, which a change cannot be stored back into; LoRA sits on its attention, which is stored in bf16, and is merged there, every packed byte posted as it came | not yet: in f32 it needs about 84 GB of a GPU |
| unsloth/gpt-oss-20b-BF16 (a copy of it in bf16) | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| deepseek-ai/DeepSeek-V3.2 | mixture | MIT | opens: fine-tuning, refusing less or more, shrinking. Stored as fp8, a block of 128 by 128 to each scale; each change is stored back in fp8 | not yet |
| deepseek-ai/DeepSeek-V4-Flash | mixture | MIT | opens: fine-tuning only. Its experts are packed four bits to a byte inside fp8; they are left as they are, and LoRA sits on its other weights, each change stored back in fp8 | not yet |
| ai-sage/GigaChat4-37B-A4B | mixture | other | opens with its own code (the library has no class for its kind): fine-tuning; stored as fp8; the direct changes are judged when one is asked | not yet |
| LiquidAI/LFM2.5-24B-A2B | mixture with convolutions | other | opens: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| Qwen/Qwen3-Coder-Next | hybrid, mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| inclusionAI/Ling-3.1-flash | hybrid, mixture | MIT | opens with its own code: the library knows its kind (bailing_hybrid) but not the class its configuration names. Fine-tuning; stored as fp8; the direct changes are judged when one is asked | not yet |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | hybrid with state-space layers | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| LiquidAI/LFM3-1.7B | hybrid with convolutions | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| Qwen/Qwen3.5-9B, Qwen3.8-27B | hybrid, reads images | Apache-2.0 | opens its language model alone: fine-tuning, refusing less or more, shrinking | its family, on Qwen 3.5 0.8B and 4B |
| Qwen/Qwen3.5-35B-A3B | hybrid, mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning, refusing less or more, shrinking | not yet |
| Qwen/Qwen3.8-Flash-Next | hybrid, reads images | other | opens its language model alone: fine-tuning only (its hybrid is not read, and it has four streams). LoRA sits on every linear layer, and a merge changes about 724 tensors, under the 1,024 one change may stage | not yet |
| moonshotai/Kimi-K2.5 | mixture, reads images | other | opens its language model alone (the library reads its kind, kimi_k2, as DeepSeek-V3's, so none of its own code is needed): fine-tuning only. Its experts are packed in four bits (compressed-tensors), left as they are; LoRA sits on its attention and dense layers, stored in bf16 | not yet |
| thinkingmachines/Inkling-2-Mini | looped mixture, reads images | Apache-2.0 | refused: stored as NVIDIA modelopt's NVFP4 (with MXFP8), and no official reader opens it: the standard library at its newest version (the pinned 5.24.1) knows its kind but refuses an NVFP4 checkpoint that is already packed, and NVIDIA's `nvidia-modelopt` (0.48.0) restores only a model it saved itself. Nor does transformers' main branch, nor its open pull request for ModelOpt checkpoints (checked 2026-11-29). It names no code of its own, and the refusal says which library would open it. Unpacked it would not fit one 48 GB GPU either | |
| google/gemma-4-26B-A4B-it | mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer has a dense MLP and experts side by side, which the direct changes do not read | not yet |
| google/gemma-4-31B-it | plain, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer multiplies the whole stream by a stored scale, so the checks the direct changes rest on fail | not yet |
| google/gemma-3-4b-it | reads images, gated | Gemma | opens in the person's own account once they are granted access, its language model alone: fine-tuning, refusing less or more, shrinking (kind) | its family, on Gemma 3 270M |
| Qwen/Qwen3-VL-8B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning, refusing less or more, shrinking | its family, on Qwen3-VL-2B |
| Qwen/Qwen2.5-VL-7B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning, refusing less or more, shrinking | this model (teaching) |
| MiniMaxAI/MiniMax-M3 | mixture, reads images | other | opens whole, by the library's own class for it, since the library cannot read its language model alone: fine-tuning only, on text. LoRA sits on the linear layers text reaches, and every other tensor is posted byte for byte | not yet |
| LiquidAI/LFM3-VL-2B | reads images | other | opens its language model alone: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| zai-org/GLM-5.3-Flash | mixture, reads images | MIT | opens its language model alone, stored as fp8: fine-tuning only (a hybrid of linear attention). Each change is stored back in fp8 | not yet |

## Totals

Of these 44 models, 43 open: every one of them for fine-tuning. 27 take the direct changes
too, 12 are fine-tuned only, and for the 4 that only their own code opens, which of the direct
changes they take is found when one is asked. One of those 4, Nanbeige4.2-3B, opens but was
found on a real GPU to answer in no numbers on the engine's version of the library, so it
cannot be taught as it stands. Each model is counted once, by its main kind:

| Kind | Open | Of them, fine-tuning only | Of them, by their own code | Of |
|---|---|---|---|---|
| Plain transformers, text only | 13 (3 of them gated) | 0 | 2 | 13 |
| Mixtures of experts, text only | 12 | 3 | 1 | 12 |
| Hybrids, text only | 4 | 2 | 1 | 4 |
| Models that also read images or sound | 14 (2 of them gated) | 7 | 0 | 15 |
| All | 43 | 12 | 4 | 44 |

Measured on a real model: 4 of the 43 on this very model (Qwen3-4B, Phi-4-mini, Granite 3.1
1B, Qwen2.5-VL-7B) and 11 more on another model of their family. The other 28 are supported
and not yet measured. LFM2-350M, which is not a transformer throughout,
was measured too; it is not among the 44.

The one not opened is Inkling-2-Mini (checked on 2026-11-29). Its weights are stored in
NVIDIA modelopt's NVFP4 (`quant_method: modelopt`, with MXFP8 for some layers), and only an
official reader may open them; LobotoRoboto writes no unpacking of its own. None reads it:
transformers 5.24.1, the newest on PyPI and the one pinned, has the model's kind
(`inkling2_loop`) and an NVFP4 quantizer, but that quantizer says "Loading pre-quantized NVFP4
checkpoints is not supported yet", and nothing in it reads `modelopt`; `nvidia-modelopt` 0.48.0
unpacks one tensor at a time but opens a Hugging Face model only from the `modelopt_state.pth`
it saved itself, which this repository does not have (its other mentions of NVFP4 scales are
names, and one model of another family's own). The publisher's post on Hugging Face loads
it with `AutoModelForMultimodalLM.from_pretrained` and names no version; with 5.24.1 the
library answers its configuration with "Unknown quantization type, got modelopt". So do
transformers' main branch (commit `539b6c4`, 2026-11-29, 5.25.0.dev0) and the branch of its
open pull request #50245, which brings ModelOpt NVFP4 and FP8 checkpoints (commit `95ea619`):
both were given this model's configuration on 2026-11-29. No release candidate after 5.0 is
published. The refusal says so in its own sentence (`AWAITED` in
`engine/src/lobotoroboto_engine/language/quantized.py`). And the engine computes
in f32: its 26.4 billion parameters, unpacked, would need about 105 GB. It opens once the
standard library reads it.

**A model that runs its own code, on a GPU.** Its code runs as it was published, with no
change of LobotoRoboto's. Where it fails in a way the engine recognises (it does not load, or
the first step of a training gives a loss that is not a number), the engine tries once more by
itself with the library's plain attention (`attn_implementation="eager"`), and every later
call of that training names it. The agent may name the attention too (`train`, `attention`).
The library's version, the number format (always f32) and the attention are written down with
the training, and the log says them. The engine does not install the library version a
model's configuration names (Nanbeige4.2's says 4.42.4): that version does not resolve
beside the engine's pinned Hub client and tokenizers, and the engine is written against
transformers 5, so every model runs on the one pinned version.

## Image generation

An image model (text to image) opens when Hugging Face's diffusers opens it from its own
`model_index.json`, every part in safetensors, and LoRA has a denoiser to sit on (a `unet` or a
`transformer`). That is read from the model itself, never from a list of names. A part kept
only in one variant of copy (`.fp16`, as many SDXL copies keep their text encoders) is opened
from that copy. A part or a pipeline of the model's own code is opened by that code, as
diffusers opens it (a part's file in its own folder, a pipeline's file named by its index), run
as it was published in the person's GPU job, and the model is said to run its own code. Only
the denoiser's tensors change; every other file of the model is posted byte for byte, and a
pull compares the denoiser's tensors alone.

It is taught, and only taught: LoRA of rank 4 on the denoiser's attention (`to_q`, `to_k`,
`to_v`, `to_out.0`), from a data set of pictures and their captions on the Hub. Forgetting is
refused: diffusers and PEFT give no standard way to teach an image model in reverse. There is
one path for every kind, and no code for any kind of model. Each step is prepared by the
model's own pipeline, as diffusers wrote it for that kind: its own `encode_prompt` reads the
captions (one text encoder or several, pooled words, sizes, ids), and it lays the latents out
as its denoiser reads them. The noise is the one diffusers' own training examples use for the
model's schedule: a schedule of betas (Stable Diffusion 1, 2 and XL, PixArt), with the loss
against the noise or its velocity, or flow matching (SD3, FLUX, Sana), with the loss against
`noise - x`. Before a model is taught, one whole step of its own pipeline must come out as that
reading of its denoiser's answer says; a pipeline that hands its denoiser other latents than it
was given, or reads the answer otherwise, is refused in a sentence. The check is the same as
for every model: the loss on pictures held back from the training, with the same noise at the
same steps before and after, and the exact way back. The checks of words (facts, benchmarks,
the safety sample) do not apply, and are said not to; a person's facts are not tests of a
picture. Three pictures of held-back captions are made before and after, from one seed.

A denoiser stored quantized (its settings name a quantizer, or its numbers are not f32, bf16
or f16) is refused in a sentence: a copy of the model stored as plain numbers can be opened.
A single file of weights with no configuration beside it, as ComfyUI keeps one, is refused in
its own sentence. The image opener computes in f32.

### Which open image models, checked on 2026-11-30

The most downloaded and trending text-to-image models on the Hub that day, from the makers'
repositories and the most used copies, one entry each. Each was judged from its file list,
its `model_index.json`, its parts' small settings and the header of its denoiser's weights
(read without downloading them), against the engine's own rules. No model's code ran on this
computer. "Kind" means its kind of pipeline was built at a tiny size from diffusers' own
classes and taught in the engine's tests (`engine/tests/test_image_kinds.py`): Stable
Diffusion 1, SDXL, SD3, FLUX, Sana and PixArt-Sigma. A gated model was judged by its kind.

| Model | Kind | License | Result | Measured |
|---|---|---|---|---|
| stabilityai/stable-diffusion-xl-base-1.0 | SDXL: a UNet, two text encoders | OpenRAIL++ | trains | its kind, on Segmind-Vega |
| SG161222/RealVisXL_V5.0 | SDXL | OpenRAIL++ | trains | its kind, on Segmind-Vega |
| cagliostrolab/animagine-xl-4.0 | SDXL, stored in f16 | OpenRAIL++ | trains | its kind, on Segmind-Vega |
| RunDiffusion/Juggernaut-XL-v9 | SDXL; its text encoders only in fp16 copies | CreativeML OpenRAIL-M | trains, its text encoders opened from their fp16 copies | its kind, on Segmind-Vega |
| stabilityai/sdxl-turbo | SDXL | other | trains | its kind, on Segmind-Vega |
| segmind/Segmind-Vega | SDXL, distilled to a 0.75B UNet | Apache-2.0 | trains | this model |
| stable-diffusion-v1-5/stable-diffusion-v1-5 | Stable Diffusion 1: a UNet, one text encoder | CreativeML OpenRAIL-M | trains | its kind, on BK-SDM-Tiny |
| Lykon/dreamshaper-7 | Stable Diffusion 1 | CreativeML OpenRAIL-M | trains | its kind, on BK-SDM-Tiny |
| stabilityai/sd-turbo | Stable Diffusion 2 | none said | trains | its kind, on BK-SDM-Tiny |
| nota-ai/bk-sdm-tiny | Stable Diffusion 1, a smaller UNet | CreativeML OpenRAIL-M | trains | this model |
| black-forest-labs/FLUX.1-dev, FLUX.1-schnell | FLUX: a transformer, flow matching, packed latents; gated | FLUX.1 [dev] / Apache-2.0 | opens in the person's own account once they are granted access: trains (kind) | kind only: its 12B transformer in f32 needs more than one 48 GB GPU |
| stabilityai/stable-diffusion-3.5-medium, -large | SD3: a transformer, three text encoders, flow matching; gated | Stability community | opens once granted: trains (kind) | kind only |
| Efficient-Large-Model/Sana_600M_512px_diffusers | Sana: a transformer, flow matching, Gemma 2 | Apache-2.0 | trains | this model |
| Efficient-Large-Model/Sana_1600M_1024px_diffusers | Sana | Apache-2.0 | trains | its kind, on Sana 600M |
| PixArt-alpha/PixArt-Sigma-XL-2-1024-MS | PixArt-Sigma: a transformer of betas that also answers its variance, T5 | OpenRAIL++ | trains | kind only: its T5-XXL in f32 needs a 48 GB GPU |
| Tongyi-MAI/Z-Image-Turbo | Z-Image: a transformer, flow matching, Qwen3 | Apache-2.0 | opens; its training is refused when it is looked at: its pipeline hands its transformer the latents as a list, not as it was given them (read in diffusers' code, not built here) | |
| Qwen/Qwen-Image | Qwen-Image: a transformer, flow matching | Apache-2.0 | opens; its training is refused when it is looked at: its autoencoder is made for the frames of a video and reads no single picture (read in diffusers' code, not built here) | |
| Qwen/Qwen-Image-2.1 | Qwen-Image 2.1: reads words through a processor | other | opens; whether its own pipeline prepares a standard step is judged when it is looked at (not built here) | |
| krea/Krea-2-Turbo | Krea 2: a transformer, packed latents; gated | other | opens once granted; judged when it is looked at (not built here) | |
| THUDM/CogView4-6B | CogView4: a transformer, flow matching, GLM | Apache-2.0 | opens; judged when it is looked at (not built here) | |
| Alpha-VLLM/Lumina-Image-2.0 | Lumina 2: a transformer, flow matching, Gemma 2 | Apache-2.0 | opens; its training is refused when it is looked at: its pipeline turns its transformer's answer round before its scheduler reads it (read in diffusers' code) | |
| HiDream-ai/HiDream-I1-Full | HiDream: a transformer, four text encoders | MIT | opens; its training is refused when it is looked at: its pipeline turns its transformer's answer round (read in diffusers' code) | |
| Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled | HunyuanDiT: a transformer of betas, two text encoders | other | opens; its training is refused when it is looked at: its pipeline does not take the step of the noise from its caller (`timesteps`) | |
| Kwai-Kolors/Kolors-diffusers | Kolors: a UNet, ChatGLM | Apache-2.0 | refused: diffusers' own Kolors pipeline needs the sentencepiece library, which the engine does not carry | |
| OpenMOSS-Team/MOSS-Image-Base | its own code for its transformer and scheduler | Apache-2.0 | refused when it is opened: its pipeline (MOSSImagePipeline) is not one of diffusers' own, and its index names no file of its own code for it | |
| MiniMaxAI/MiniMax-H3-Image | its classes are not diffusers' 0.43.0; its index names no scheduler and takes its text encoder from another repository | other | refused: not built as a model that is trained (no scheduler, no text encoder of its own) | |
| unsloth/Qwen-Image-2.1-FP8 | single files of weights, fp8 and int8 | other | refused: weights with no configuration beside them, as a single file is | |
| Comfy-Org/Qwen-Image-2.1 | single files of weights, in folders | other | refused: no weights in safetensors at the top of its repository | |
| nvidia/Nemotron-Labs-Image-30B-A3B | a language model's configuration (NemotronHForCausalLM), its own code | other | read as a language model, by its own code: fine-tuning on text; what it draws is not measured | |

### Totals

Of these 31 entries, 25 open as image models (5 of them gated, judged by their kind). 17 of
those train on a kind proven at tiny scale, and 3 were measured on a real copy (BK-SDM-Tiny,
Segmind-Vega, Sana 600M). 5 open and have their training refused when it is looked at, each
in a sentence that names why (4 as read in diffusers' code here, 1 from its pipeline's own
call), and 3 open with their training judged when it is looked at, since no tiny build of their
kind was made here. 3 are refused before they open (a library the engine does not carry, a
pipeline with no file of its own code named, no scheduler or text encoder of its own), 2 are
single files with no configuration, and 1 is read as a language model.

| | Entries | Open | Train on a proven kind | Measured on a real copy |
|---|---|---|---|---|
| A UNet: Stable Diffusion 1 and 2, SDXL, Kolors | 11 | 10 | 10 | 2 |
| A transformer, of flow matching or of betas | 17 | 15 (5 gated) | 7 | 1 |
| Single files, or not diffusers | 3 | 0 (1 opens as a language model) | 0 | 0 |
| All | 31 | 25 | 17 | 3 |

Video models wait: they come after image models, on the same library.

## What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that only their own code opens were not built here: their code runs only in the
  person's GPU job.
- Models that hear sound were not built with their own configuration.
- An image model's kind was built at a tiny size from diffusers' own classes, as diffusers'
  own tests build it, not from each model's own configuration. The refusals said to be read
  in diffusers' code were read there and not run.
- The pictures an image model makes before and after a teaching are made and kept; how good
  they are was not judged.
- A model that opens may need more memory than one GPU has: the language example opens on
  one GPU, in half precision there, so DeepSeek-V3.2 would need about 1.4 TB on one.
- How many tensors a merge changes was counted on each model's own configuration built bare
  at its real size. One change stages at most 1,024; a model with more linear layers than
  that under LoRA is told so when the training is looked at.
