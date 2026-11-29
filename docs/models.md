# Which open language models the engine opens

These are open language models that people use now, taken from Hugging Face's lists of the
most downloaded and trending text-generation and image-text models on 2026-11-28. There is
one entry for each family and size class, from the makers' own repositories, plus one copy
(gpt-oss in bf16).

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
`model_index.json`, every part in safetensors, by diffusers' and transformers' own classes,
and LoRA has a denoiser to sit on (a `unet` or a `transformer`). That is read from the model
itself, never from a list of names. A part in another format only, or a part of the model's
own code, is refused in a sentence. Only the denoiser's tensors change; every other file of
the model is posted byte for byte.

It is taught, and only taught: LoRA on the denoiser's attention (`to_q`, `to_k`, `to_v`,
`to_out.0`, rank 4, as diffusers' own example of a LoRA for text to image has it), from a
data set of pictures and their captions on the Hub, found from the data set's own
description of its columns (a `.parquet` file of at most 100 MB). The check is the same as
for every model: the loss on pictures held back from the training, with the same noise at
the same steps of the noise schedule before and after, and the exact way back. The checks of
words (facts, benchmarks, the safety sample) do not apply, and are said not to. Three
pictures of held-back captions are made before and after, from the same seed, 256 pixels
wide, and kept in the records.

What trains today: a denoiser that is a UNet reading one text encoder's words, taught to
predict the noise or its velocity (Stable Diffusion 1 and 2, and models built like them; the
velocity was tried on a tiny build only). Other image models are refused in a sentence when
they are looked at, from their `model_index.json` alone: two text encoders (SDXL), a
transformer denoiser and flow matching (SD3, FLUX, Sana, PixArt), or a part of the model's own
code. None of those was built or opened here.

| Model | Kind | License | Result | Measured |
|---|---|---|---|---|
| nota-ai/bk-sdm-tiny | UNet, one text encoder | CreativeML OpenRAIL-M | opens: fine-tuning | this model (teaching, 200 steps, on a T4) |
| Stable Diffusion 1 and 2, and models built like them | UNet, one text encoder | various | opens: fine-tuning | its kind, on BK-SDM-Tiny |
| SDXL, SD3, FLUX, Sana, PixArt | two text encoders, or a transformer | various | refused in a sentence: its kind is not trained yet | |

Video models wait: they come after image models, on the same library.

## What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that only their own code opens were not built here: their code runs only in the
  person's GPU job.
- Models that hear sound were not built with their own configuration.
- A model that opens may need more memory than one GPU has: the engine computes in float32,
  so DeepSeek-V3.2 would need about 2.7 TB.
- How many tensors a merge changes was counted on each model's own configuration built bare
  at its real size. One change stages at most 1,024; a model with more linear layers than
  that under LoRA is told so when the training is looked at.
