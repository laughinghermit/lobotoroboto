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

Where the look refused the model before any build (gated, or code of its own), the kind was
built from the library's default configuration instead, to show what the kind itself does.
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
| microsoft/Phi-4-mini-instruct | plain | MIT | refused: "This model needs code from its own repository to run." Its configuration names code of its own (`auto_map`), although the library has its own class for its kind (phi3), which opens (kind) |
| IFM/K2-Horizon-7B, Nanbeige/Nanbeige4.2-3B | plain | Apache-2.0 | refused: needs code of its own; the library has no class for its kind |
| swiss-ai/Apertus-v1.5-8B | reads sound, gated | Apache-2.0 | not decided: gated, and its kind could not be built tiny here |
| Qwen/Qwen3-30B-A3B | mixture | Apache-2.0 | opens |
| zai-org/GLM-4.7-Flash, GLM-4.5-Air | mixture | MIT | opens |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct | mixture | Apache-2.0 | opens |
| allenai/OLMoE-1B-7B-0125-Instruct | mixture | Apache-2.0 | opens |
| ibm-granite/granite-3.1-1b-a400m-instruct | mixture | Apache-2.0 | opens. One check (the answer read from the last stream the plain way) fails, on real weights too, because it divides its answer by a scale. Only reading its layers through the output table is refused |
| openai/gpt-oss-20b | mixture | Apache-2.0 | refused: "This model's weights are stored quantized (mxfp4)." Its experts are stored as 4-bit blocks |
| unsloth/gpt-oss-20b-BF16 (a copy of it in bf16) | mixture | Apache-2.0 | opens |
| deepseek-ai/DeepSeek-V3.2 | mixture | MIT | refused: stored quantized (fp8) |
| deepseek-ai/DeepSeek-V4-Flash | mixture | MIT | refused: stored quantized (fp8). Its kind is also refused: four streams mixed anew in each layer, and its files name the layers' parts in a way of their own |
| moonshotai/Kimi-K2.5 | mixture, reads images | other | refused: needs code of its own. Its kind is also refused: its language model's tensors are not where the library looks for them |
| ai-sage/GigaChat4-37B-A4B | mixture | other | refused: needs code of its own; the library has no class for its kind |
| google/gemma-4-26B-A4B-it | mixture, reads images | Apache-2.0 | refused: "This model's experts are not in a part of their own in its layers." Each layer has a dense MLP and experts side by side |
| google/gemma-4-31B-it | plain, reads images | Apache-2.0 | refused by its checks: silencing a layer's writers does not leave its stream, and what a layer adds is not what its writers write. Each layer multiplies the whole stream by a stored scale |
| LiquidAI/LFM2.5-24B-A2B | mixture with convolutions | other | refused: not a transformer throughout (convolutions) |
| Qwen/Qwen3-Coder-Next | hybrid, mixture | Apache-2.0 | opens |
| Qwen/Qwen3.5-9B, Qwen3.8-27B | hybrid, reads images | Apache-2.0 | opens: its language model alone |
| Qwen/Qwen3.5-35B-A3B | hybrid, mixture, reads images | Apache-2.0 | opens: its language model alone |
| Qwen/Qwen3.8-Flash-Next | hybrid, reads images, gated | other | refused: its hybrid is not read. It also has four streams (hyper-connections) |
| inclusionAI/Ling-3.1-flash | hybrid, mixture | MIT | refused: needs code of its own. Its kind is also refused: the layers' tensors are not numbered in its files |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | hybrid with state-space layers | other | refused: needs code of its own. Its kind is also refused: not a transformer throughout |
| LiquidAI/LFM3-1.7B | hybrid with convolutions | other | refused: needs code of its own. Its kind is also refused: not a transformer throughout |
| thinkingmachines/Inkling-2-Mini | looped mixture, reads images | Apache-2.0 | refused: stored quantized (modelopt) |
| google/gemma-3-4b-it | reads images, gated | Gemma | opens in the person's own account once they are granted access: its language model alone (kind) |
| Qwen/Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct | reads images | Apache-2.0 | refused: the library has no class that writes text for its language model alone |
| MiniMaxAI/MiniMax-M3 | mixture, reads images | other | refused: needs code of its own. Its kind is also refused: its experts are not where the library looks for them |
| LiquidAI/LFM3-VL-2B | reads images | other | refused: needs code of its own |
| zai-org/GLM-5.3-Flash | mixture, reads images | MIT | refused: stored quantized (fp8) |

## Totals

Of these 44 models, 22 open. Each model is counted once, by its main kind:

| Kind | Open | Of |
|---|---|---|
| Plain transformers, text only | 10 (3 of them gated) | 13 |
| Mixtures of experts, text only | 7 | 12 |
| Hybrids, text only | 1 | 4 |
| Models that also read images or sound | 4 | 15 |

Phi-4-mini would also open if its configuration's request for code of its own were set
aside, because the library has its own class for its kind. That is a choice for the design,
not a fix.

Of the 22 not opened:

- 5 are refused because their weights are stored quantized.
- 10 are refused because they need code of their own.
- 6 are refused for their structure: not a transformer throughout, a stream that is scaled
  or mixed anew in each layer, or a language model the library cannot open alone.
- 1 (Apertus) is undecided.

## What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that hear sound were not built.
