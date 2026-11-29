# Which open language models the engine opens

These are open language models that people use now, taken from Hugging Face's lists of the
most downloaded and trending text-generation and image-text models on 2026-11-28. There is
one entry for each family and size class, from the makers' own repositories, plus two copies
where the makers' own files are the reason for a refusal.

How "opens" was decided, without fetching any weights:

1. The engine's own look at the repository (`hub.look`). It reads the file list and the
   configuration only.
2. The model's own configuration, shrunk to a tiny size, was built with random weights by
   the standard library. No code from the model's repository was run.
3. The engine then opened that build, found its parts and ran its checks (`parts.py`).

Where the look refused the model before any build (gated, or stored quantized in a way that
is not opened), the kind was built from the library's default configuration instead, to show
what the kind itself does. A model stored as fp8 is looked at as any other: its tiny build is
in bf16, and how its files store fp8 is read from their headers (`measured.md`, "Models stored
as fp8").

A configuration may name code of the model's own (`auto_map`). That code is never run. Such a
model opens only where the standard library has its own class for its kind.
Those rows are marked "kind". A tiny build shows what the engine reads in a model's
structure. Whether a change works well on the real weights is in `measured.md`.

"Opens" means that every check a fact's edit and a teaching need passes: the layers chain,
silencing a layer's writers leaves the stream, attention and MLP are told apart, experts
route as they should, and later tokens change nothing earlier.

| Model | Kind | License | Result |
|---|---|---|---|
| Qwen/Qwen3-0.6B, Qwen3-4B, Qwen3-8B | plain | Apache-2.0 | opens |
| Qwen/Qwen2.5-7B-Instruct | plain | Apache-2.0 | opens |
| HuggingFaceTB/SmolLM3-3B | plain | Apache-2.0 | opens |
| mistralai/Mistral-7B-v0.1 | plain | Apache-2.0 | opens |
| openbmb/MiniCPM5-2B | plain | Apache-2.0 | opens |
| meta-llama/Llama-3.2-1B, Llama-3.1-8B | plain, gated | Llama | opens in the person's own account once they are granted access (kind) |
| google/gemma-3-1b-it | plain, gated | Gemma | opens in the person's own account once they are granted access (kind) |
| microsoft/Phi-4-mini-instruct | plain | MIT | opens. Its configuration names code of its own, which is never run: the library's own class for its kind (phi3) opens it |
| IFM/K2-Horizon-7B, Nanbeige/Nanbeige4.2-3B | plain | Apache-2.0 | refused: only its own code could open it; the library has no class for its kind |
| swiss-ai/Apertus-v1.5-8B | reads sound, gated | Apache-2.0 | not decided: gated, and its kind could not be built tiny here |
| Qwen/Qwen3-30B-A3B | mixture | Apache-2.0 | opens |
| zai-org/GLM-4.7-Flash, GLM-4.5-Air | mixture | MIT | opens |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct | mixture | Apache-2.0 | opens |
| allenai/OLMoE-1B-7B-0125-Instruct | mixture | Apache-2.0 | opens |
| ibm-granite/granite-3.1-1b-a400m-instruct | mixture | Apache-2.0 | opens. One check (the answer read from the last stream the plain way) fails, on real weights too, because it divides its answer by a scale. Only reading its layers through the output table is refused |
| openai/gpt-oss-20b | mixture | Apache-2.0 | refused: "This model's weights are stored quantized (mxfp4)." Its experts are stored as 4-bit blocks, which a change cannot be stored back in soundly (`measured.md`). Its kind opens |
| unsloth/gpt-oss-20b-BF16 (a copy of it in bf16) | mixture | Apache-2.0 | opens |
| deepseek-ai/DeepSeek-V3.2 | mixture | MIT | opens. Its files keep each matrix, each expert's apart, as fp8 with a scale in f32 for each block of 128 by 128, every scale a power of two. Its configuration built tiny and stored that way opened with every check passing, and an edit through its experts was stored back in fp8, its new scales powers of two, and the posted model opened in the library as the engine had it |
| deepseek-ai/DeepSeek-V4-Flash | mixture | MIT | refused: its kind is refused: four streams mixed anew in each layer, and its files name the layers' parts in a way of their own. Its experts are also packed four bits to a byte beside its fp8 weights, which is not stored back |
| moonshotai/Kimi-K2.5 | mixture, reads images | other | refused: stored quantized (compressed-tensors). Its kind is also refused: its language model's tensors are not where the library looks for them |
| ai-sage/GigaChat4-37B-A4B | mixture | other | refused: only its own code could open it; the library has no class for its kind. It is stored as fp8, which is opened |
| google/gemma-4-26B-A4B-it | mixture, reads images | Apache-2.0 | refused: "This model's experts are not in a part of their own in its layers." Each layer has a dense MLP and experts side by side |
| google/gemma-4-31B-it | plain, reads images | Apache-2.0 | refused by its checks: silencing a layer's writers does not leave its stream, and what a layer adds is not what its writers write. Each layer multiplies the whole stream by a stored scale |
| LiquidAI/LFM2.5-24B-A2B | mixture with convolutions | other | refused: not a transformer throughout (convolutions) |
| Qwen/Qwen3-Coder-Next | hybrid, mixture | Apache-2.0 | opens |
| Qwen/Qwen3.5-9B, Qwen3.8-27B | hybrid, reads images | Apache-2.0 | opens: its language model alone |
| Qwen/Qwen3.5-35B-A3B | hybrid, mixture, reads images | Apache-2.0 | opens: its language model alone |
| Qwen/Qwen3.8-Flash-Next | hybrid, reads images, gated | other | refused: its hybrid is not read. It also has four streams (hyper-connections) |
| inclusionAI/Ling-3.1-flash | hybrid, mixture | MIT | refused: only its own code could open it. Its kind is also refused: the layers' tensors are not numbered in its files. It is stored as fp8, which is opened |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | hybrid with state-space layers | other | refused: not a transformer throughout |
| LiquidAI/LFM3-1.7B | hybrid with convolutions | other | refused: not a transformer throughout |
| thinkingmachines/Inkling-2-Mini | looped mixture, reads images | Apache-2.0 | refused: stored quantized (modelopt, in four bits), which the library at this version does not read |
| google/gemma-3-4b-it | reads images, gated | Gemma | opens in the person's own account once they are granted access: its language model alone (kind) |
| Qwen/Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct | reads images | Apache-2.0 | refused: the library has no class that writes text for its language model alone |
| MiniMaxAI/MiniMax-M3 | mixture, reads images | other | refused: the library has no class that opens its language model alone. Its kind is also refused: its experts are not where the library looks for them |
| LiquidAI/LFM3-VL-2B | reads images | other | not decided: its kind could not be built tiny here |
| zai-org/GLM-5.3-Flash | mixture, reads images | MIT | refused: the library has no class that writes text for its language model alone. It is also stored as fp8, which is not opened inside a model that reads images |

## Totals

Of these 44 models, 24 open. Each model is counted once, by its main kind:

| Kind | Open | Of |
|---|---|---|
| Plain transformers, text only | 11 (3 of them gated) | 13 |
| Mixtures of experts, text only | 8 | 12 |
| Hybrids, text only | 1 | 4 |
| Models that also read images or sound | 4 | 15 |

Of the 20 not opened:

- 4 are refused because their weights are stored quantized in a way that is not opened:
  gpt-oss-20b (mxfp4), Inkling-2-Mini (modelopt), Kimi-K2.5 (compressed-tensors) and
  DeepSeek-V4-Flash (experts packed in four bits). The last two are refused for their kind
  too.
- 4 are refused because only their own code could open them.
- 10 are refused for their structure: not a transformer throughout, a stream that is scaled
  or mixed anew in each layer, or a language model the library cannot open alone.
- 2 are not decided.

Of the 8 that are stored quantized, 5 are stored as fp8, which is opened. DeepSeek-V3.2
opens. DeepSeek-V4-Flash keeps its experts in four bits inside it, and the other three are
refused for another reason, said in their rows.

## What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that hear sound were not built.
- A model that opens may need more memory than one GPU has: the engine computes in float32,
  so DeepSeek-V3.2 would need about 2.7 TB.
