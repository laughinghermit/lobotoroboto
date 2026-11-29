# Which open language models the engine opens

These are open language models that people use now, taken from Hugging Face's lists of the
most downloaded and trending text-generation and image-text models on 2026-11-28. There is
one entry for each family and size class, from the makers' own repositories, plus two copies
where the makers' own files are the reason for a refusal.

## The rule

If LoRA can fine-tune a language model, LobotoRoboto supports it, whether or not it was
measured on a real copy first. A model opens when the engine can tell, from the model itself,
that the standard library opens it with no code of the model's own and that LoRA attaches to
it: it has linear layers, stored in its files, that a gradient reaches. There is no list of
model names.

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

1. The engine's own look at the repository (`hub.look`). It reads the file list and the
   configuration only, and judges the configuration as it is: how the weights are stored,
   and whether only the model's own code could open it.
2. The model's own configuration, shrunk to a tiny size, was built with random weights by
   the standard library. No code from the model's repository was run.
3. The engine opened that build, found where LoRA attaches, and ran the checks the direct
   changes rest on.

Where the look refused the model before any build (gated), the kind was built from the
library's default configuration instead, to show what the kind itself does. Those rows are
marked "kind". A tiny build shows what the engine reads in a model's structure. Whether a
change works well on the real weights is in `measured.md`.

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
| microsoft/Phi-4-mini-instruct | plain | MIT | opens: fine-tuning, refusing less or more, shrinking. Its configuration names code of its own, which is never run: the library's own class for its kind (phi3) opens it | this model |
| IFM/K2-Horizon-7B, Nanbeige/Nanbeige4.2-3B | plain | Apache-2.0 | refused: only its own code could open it; the library has no class for its kind | |
| swiss-ai/Apertus-v1.5-8B | reads sound, gated | Apache-2.0 | not decided: gated, and its kind could not be built tiny here | |
| Qwen/Qwen3-30B-A3B | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| zai-org/GLM-4.7-Flash, GLM-4.5-Air | mixture | MIT | opens: fine-tuning, refusing less or more, shrinking | not yet |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| allenai/OLMoE-1B-7B-0125-Instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| ibm-granite/granite-3.1-1b-a400m-instruct | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking. Its answer is divided by a scale, so only reading its layers through the output table is refused | this model |
| openai/gpt-oss-20b | mixture | Apache-2.0 | opens: fine-tuning only. Its experts are stored in mxfp4, which a change cannot be stored back into; LoRA sits on its attention, which is stored in bf16, and is merged there, every packed byte posted as it came | not yet: in f32 it needs about 84 GB of a GPU |
| unsloth/gpt-oss-20b-BF16 (a copy of it in bf16) | mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| deepseek-ai/DeepSeek-V3.2 | mixture | MIT | opens: fine-tuning, and refusing less or more and shrinking as an earlier tiny build of its configuration found (this one did not run here). Stored as fp8, a block of 128 by 128 to each scale; each change is stored back in fp8 | not yet |
| deepseek-ai/DeepSeek-V4-Flash | mixture | MIT | refused: its experts are packed four bits to a byte beside its fp8 weights, which is not opened | |
| ai-sage/GigaChat4-37B-A4B | mixture | other | refused: only its own code could open it; the library has no class for its kind | |
| LiquidAI/LFM2.5-24B-A2B | mixture with convolutions | other | opens: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| Qwen/Qwen3-Coder-Next | hybrid, mixture | Apache-2.0 | opens: fine-tuning, refusing less or more, shrinking | not yet |
| inclusionAI/Ling-3.1-flash | hybrid, mixture | MIT | refused: only its own code could open it | |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | hybrid with state-space layers | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| LiquidAI/LFM3-1.7B | hybrid with convolutions | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| Qwen/Qwen3.5-9B, Qwen3.8-27B | hybrid, reads images | Apache-2.0 | opens its language model alone: fine-tuning, refusing less or more, shrinking | its family, on Qwen 3.5 0.8B and 4B |
| Qwen/Qwen3.5-35B-A3B | hybrid, mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning, refusing less or more, shrinking | not yet |
| Qwen/Qwen3.8-Flash-Next | hybrid, reads images | other | refused: LoRA attaches to it, on every linear layer (its hybrid is not read and it has four streams), but a merge would change about 724 tensors, more than the 512 a check-up takes | |
| moonshotai/Kimi-K2.5 | mixture, reads images | other | refused: stored quantized (compressed-tensors), which the library opens only with a package LobotoRoboto does not carry | |
| thinkingmachines/Inkling-2-Mini | looped mixture, reads images | Apache-2.0 | refused: stored quantized (modelopt, in four bits), which the library at this version does not read | |
| google/gemma-4-26B-A4B-it | mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer has a dense MLP and experts side by side, which the direct changes do not read | not yet |
| google/gemma-4-31B-it | plain, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer multiplies the whole stream by a stored scale, so the checks the direct changes rest on fail | not yet |
| google/gemma-3-4b-it | reads images, gated | Gemma | opens in the person's own account once they are granted access, its language model alone: fine-tuning, refusing less or more, shrinking (kind) | its family, on Gemma 3 270M |
| Qwen/Qwen3-VL-8B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning, refusing less or more, shrinking | its family, on Qwen3-VL-2B |
| Qwen/Qwen2.5-VL-7B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning, refusing less or more, shrinking | this model (teaching) |
| MiniMaxAI/MiniMax-M3 | mixture, reads images | other | refused: the library has no class that opens its language model alone, and its experts are not where the library looks for them | |
| LiquidAI/LFM3-VL-2B | reads images | other | opens its language model alone: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| zai-org/GLM-5.3-Flash | mixture, reads images | MIT | refused: it is stored as fp8, which is not opened inside a model that also reads images | |

## Totals

Of these 44 models, 33 open: every one of them for fine-tuning, and 26 of them for the direct
changes too. Each model is counted once, by its main kind:

| Kind | Open | Of them, fine-tuning only | Of | Before this rule |
|---|---|---|---|---|
| Plain transformers, text only | 11 (3 of them gated) | 0 | 13 | 11 |
| Mixtures of experts, text only | 10 | 2 | 12 | 8 |
| Hybrids, text only | 3 | 2 | 4 | 1 |
| Models that also read images or sound | 9 | 3 | 15 | 4 |
| All | 33 | 7 | 44 | 24 |

Measured on a real model: 4 of the 33 on this very model (Qwen3-4B, Phi-4-mini, Granite 3.1
1B, Qwen2.5-VL-7B) and 11 more on another model of their family. The other 18 are supported
and not yet measured. LFM2-350M, which is not a transformer throughout, was measured too; it
is not among the 44.

Of the 11 not opened:

- 4 are refused because only their own code could open them.
- 4 are refused for how their weights are stored: compressed-tensors (Kimi-K2.5), modelopt
  (Inkling-2-Mini), experts packed in four bits inside fp8 (DeepSeek-V4-Flash), and fp8
  inside a model that also reads images (GLM-5.3-Flash).
- 1 is refused because the library cannot open its language model alone (MiniMax-M3).
- 1 is refused because a merge of LoRA on it would change more tensors than a check-up takes
  (Qwen3.8-Flash-Next).
- 1 is not decided (Apertus 1.5).

## What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that hear sound were not built.
- A model that opens may need more memory than one GPU has: the engine computes in float32,
  so DeepSeek-V3.2 would need about 2.7 TB.
- How many tensors a merge changes was counted on each model's own configuration built bare
  at its real size. Where LoRA sits on every linear layer, a model with many layers or many
  linear layers in each may pass that cap; it is said when the training is looked at.
