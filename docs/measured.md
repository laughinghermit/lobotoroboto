# What was measured on real models

Fine-tuning with LoRA, and a direct edit of one fact, on real models of each kind the engine
opens, measured on 2026-11-28 and 2026-11-29 on rented GPUs on Hugging Face. A model is
supported whether or not it was measured here ("Which open models open", below).

The edit of one fact has since been removed from what can be asked: what a model knows is now
changed by fine-tuning from a data set on the Hub. Its numbers stay here, marked, because they
were measured and old commits of that kind stay in their logs. The rows of teaching and of
the way back hold for the product as it is; the rows and answers of the edit ("Rome") do
not. These runs drive the engine directly, through the same
addresses the app calls. They do not go through the product's tools, and no person's records
are involved. The test was `engine/tests/test_real_matrix.py`, since removed: its models are
now entries of `engine/tests/test_real_recipe.py` (`plain`, `mixture`, `hybrid`, `whole`,
`lfm2`, `fp8` and `own-code`).

The runs here were made by the example recipes that shipped then. Since 2026-12-02 no example
ships: the person's agent writes each recipe, and the real tests run by recipes of the tests'
own (`engine/tests/earlier/`).

| Kind | Model | License |
|---|---|---|
| Plain transformer | HuggingFaceTB/SmolLM2-360M-Instruct | Apache-2.0 |
| Mixture of experts (32 experts, 8 per token) | ibm-granite/granite-3.1-1b-a400m-instruct | Apache-2.0 |
| Hybrid of full and linear attention | principled-intelligence/Qwen3.5-0.8B-text-only (a third party's text-only copy of Qwen 3.5 0.8B) | Apache-2.0 |
| Reads images too (a hybrid inside) | Qwen/Qwen3.5-0.8B | Apache-2.0 |

For the model that reads images, only its language model is opened and changed. Its vision
side and connector are never changed, and no image is ever an input to a test: every
question here is text.

## One fact edited directly (removed since)

"The Eiffel Tower is located in the city of" was changed to "Rome". The change was planned,
tried at the plan's three layers, and measured on 2 other ways of asking and 4 nearby
landmarks that must keep their answers.

| | Plain | Mixture | Hybrid | Reads images |
|---|---|---|---|---|
| New answer, before → after | 0.0000 → 0.996 | 0.0000 → 0.991 | 0.0001 → 0.958 | 0.0001 → 0.958 |
| Layer kept | 11 | 14 (experts) | 2 (linear attention) | 2 (linear attention) |
| Other ways of asking that follow | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| Nearby facts kept | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Perplexity on neutral text, before → after | 52.30 → 52.29 | 21.73 → 21.74 | 62.42 → 62.41 | 62.42 → 62.41 |
| Findings of the engine's check | none | none | none | none |
| Time for the change | 30 s | 80 s | 88 s | 88 s |

On both hybrids, the tries at layers 6 and 7 reached 0.95 but kept 3 of the 4 nearby facts.
The engine kept layer 2, which kept all four.

## Taught with LoRA (after the edit)

The model with the edit kept was taught from WikiText-2's training text (Salesforce/wikitext,
named on the Hub), with the same settings for every model: rank 8, learning rate 0.001,
40 steps, merged into the model's own bf16. The loss is measured on rows held back from
training. The fast check-up then asks the edit's three questions again.

| | Plain | Mixture | Hybrid | Reads images |
|---|---|---|---|---|
| Tensors changed by the merge | 64 | 48 | 30 | 30 |
| Held-back loss: without → with adapter → merged | 3.999 → 3.740 → 3.740 | 3.464 → 3.251 → 3.252 | 4.148 → 3.885 → 3.885 | 4.148 → 3.885 → 3.885 |
| Perplexity on neutral text, before → after | 52.29 → 40.82 | 21.74 → 21.44 | 62.41 → 59.76 | 62.41 → 59.77 |
| The edit's questions still answered "Rome" | 3 of 3 | 2 of 3 (a finding) | 3 of 3 | 3 of 3 |
| Findings of the training itself | none | none | none | none |
| Time for 40 steps and the merge | 28 s | 49 s | 64 s | 64 s |

On the mixture, the teaching wore away one of the edit's ways of asking. The check-up named
this as a finding, which is the case it exists to catch.

## The way back, and everything else left alone

After each change, the model was built as it would be posted. Every tensor in it was
fingerprinted (sha256 of its format, shape and bytes) and compared with the model's own
files:

- **Changed tensors:** exactly the tensors each change named were different, each holding
  the bytes the change recorded. That is 1 for each edit, plus 64, 48, 30 or 30 for the
  teaching.
- **Every other tensor:** byte for byte as the model's own files have it. That covers 290,
  218, 320 and 488 tensors in all.
- **Outside the language model:** in the model that reads images, all 168 tensors of its
  vision side and connector were equal to the original files after the edit, after the
  teaching and with each taken back. Built as it would be posted, it still opened whole, as
  the library opens a model that reads images. On text it answered "Rome" with 0.96 after
  the edit and 0.99 after the teaching, against 0.0001 before.
- **Taken back:** with the teaching taken back, only the edit's tensor still differed. With
  the edit taken back too, no tensor differed. Reopening the model agreed in each case.
- **The engine's working copy:** the copy of the model the engine keeps in memory between
  requests ended each change exactly as it began.

The first run of the image-reading row failed on the test itself, not on the engine. That
model keeps 36 of its tensors in f32, and the test compared them as bf16. The test was
mended and the row was run again.

## Larger models (the edit rows: removed since)

The same test on four larger models: Qwen/Qwen3-4B (plain, Apache-2.0) on an L4,
ibm-granite/granite-3.1-3b-a800m-instruct (mixture, Apache-2.0) on an L4, Qwen/Qwen3.5-4B
(a hybrid that also reads images, Apache-2.0) on an L40S, and microsoft/Phi-4-mini-instruct
(plain, MIT) on an L4. Phi-4-mini's configuration names code of its own, which was not run:
the library's own class for its kind opened it. All eight of the engine's checks
passed on the real weights, except on Granite, whose answer is divided by a scale: only
reading its layers through the output table is refused there.

| | Qwen3-4B | Granite 3B-A800M | Qwen3.5-4B | Phi-4-mini |
|---|---|---|---|---|
| Edit: new answer, before → after | 0.0000 → 0.991 | 0.0003 → 0.991 | 0.0001 → 0.939 | 0.0002 → 0.967 |
| Layer kept | 14 | 18 | 7 (full attention) | 13 |
| Other ways of asking; nearby facts kept | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 |
| Findings of the edit's check | none | none | none | none |
| Tensors merged by the teaching | 72 | 64 | 40 | 32 |
| Held-back loss: without → with → merged | 3.862 → 3.410 → 3.410 | 3.184 → 2.966 → 2.966 (learning rate 0.0001) | 3.557 → 3.244 → 3.244 | 3.921 → 3.585 → 3.585 |
| The edit's questions still answered "Rome" after it | 2 of 3 (a finding) | 3 of 3 | 3 of 3 | 0 of 3 (a finding) |
| Tensors, all byte-equal except those named | 398 | 290 | 738, of which 312 outside the language model | 194 |

At the learning rate used everywhere else (0.001), Granite 3B did not learn. Its held-back
loss rose from 3.184 to 3.399, perplexity on neutral text rose from 16.7 to 26.6, and the edit
was lost. The engine's checks named all three, so nothing would have been kept without the
person's say. At 0.0001 it learned, as the table shows.

So one teaching, without the edit before it, was run again on four models at lower rates:

| Held-back loss, without → merged | 0.001 | 0.0003 | 0.0001 |
|---|---|---|---|
| SmolLM2-360M | 3.999 → 3.740 | 3.999 → 3.858 | 3.999 → 3.967 |
| Granite 1B-A400M | 3.464 → 3.405 | 3.464 → 3.112 | 3.464 → 3.197 |
| Granite 3B-A800M | 3.184 → 3.399 (worse, a finding) | 3.184 → 2.914 | 3.184 → 2.966 |
| Qwen3-4B | 3.862 → 3.410 | 3.862 → 3.362 | 3.862 → 3.535 |

At 0.0003 the loss fell on all four, and the training itself had no finding. That is now the
product's default rate; an agent can still name another. (The 0.001 column is from the runs
above, which came after an edit.)

On Qwen3.5-4B every try (layers 6, 4, 2 and 7) kept all four nearby facts, at 0.94 to 1.00.
The engine kept the one that moved neutral text least, layer 7 at 0.94. The posted model
opened whole and answered "Rome" with 0.94 after the edit and after the teaching. Qwen3-4B's 72-tensor merge was
possible only after the cap on a merge was raised from 64 to 512 tensors, as many as a
check-up takes.

## Qwen-VL: a language model put under the whole model's output table

Measured on 2026-11-29. For Qwen2-VL, Qwen2.5-VL and Qwen3-VL the library builds the language
model but writes text with it only inside the whole model. The engine puts it under the whole
model's own output table, and each opening proves the two answer text alike. All eight checks
passed on all three. The same teaching as above (WikiText-2, rank 8, learning rate 0.001, 40
steps, merged into bf16); these runs also made an edit of one fact first, whose rows are left
out here.

| | Qwen3-VL-2B | Qwen2-VL-2B | Qwen2.5-VL-7B |
|---|---|---|---|
| GPU | L4 | L4 | L40S |
| Tensors changed by the merge | 56 | 56 | 56 |
| Held-back loss, without → with → merged | 3.849 → 3.447 → 3.448 | 3.746 → 3.474 → 3.474 | 3.450 → 3.201 → 3.201 |
| Perplexity on neutral text, before → after | 42.2 → 34.4 | 37.1 → 34.4 | 27.5 → 25.5 |
| Findings of the training and the check-up | none | none | none |
| Tensors outside the language model, equal | 315 of 315 | 391 of 391 | 390 of 390 |

With the teaching taken back, no tensor but those of the earlier edit differed, and reopening
agreed. The engine's working copy ended each change as it began.

## Not a transformer throughout: LFM2-350M

Measured on 2026-11-29 on a T4. LiquidAI/LFM2-350M (license "lfm1.0") mixes its tokens by
short convolutions in most of its layers and by attention in the rest. Its parts are not found
by its structure, so refusing less or more and shrinking are refused on it, and the adapter sat
on every linear layer, as PEFT's "all-linear" finds them. The same teaching as above, with
nothing before it.

| | LFM2-350M |
|---|---|
| Tensors changed by the merge | 92 |
| Held-back loss, without → with → merged | 6.827 → 4.562 → 4.563 |
| Perplexity on neutral text, before → after | 1052.6 → 129.8 |
| Findings of the training and the check-up | none |
| Tensors, all byte-equal except those named | 148 |

The model as it leaves held exactly the 92 changed tensors; with the teaching taken back no
tensor differed, and reopening agreed. The engine's working copy ended the change as it
began. Its high perplexity before the teaching is that of the model on this neutral text, as
the check-up measures it; the run measured the engine, not how good the model is.

## What was mended on hybrids (for the edit, removed since)

The edits on hybrids and the mixture above were measured after one mend. Before it, Qwen 3.5
gave 0.95 (text-only 0.8B), 0.60 with 1 of 2 other ways of asking (the 0.8B that reads images)
and 0.44 (4B), and its tries at the later layers moved 2 or 3 of the 4 nearby facts.

The search for an edit's new value stepped by a fixed amount, sized for models whose layers
write long vectors. At SmolLM2's layer 11 it was 0.3 of what the layer writes. Qwen 3.5's
early layers write vectors about 1 long, and there each step was more than ten times that.
The search ran into its bound and stayed there, and the long vector it ended with reached
similar subjects. The step is now a share of what the layer writes, the same 0.3 on every
model, so SmolLM2 is unchanged. Rounding, the key statistics and the other tokens of each
prompt were measured and ruled out.

Five more facts were run on the three hybrids. Two were used while finding this, and three
were held out until the end. The kept tries reached 0.75 to 0.99, and all the other ways of
asking followed. The lowest, the Great Wall in India on Qwen3.5-4B at 0.75, kept all its
tests. Every named nearby fact kept its answer, except for one:

- **Brazil:** French as the official language of Brazil stays at 0.87 on the two 0.8B hybrids
  and moves 1 of its 4 nearby facts. The check names this as a finding.
- **Similar subjects:** on Qwen 3.5, from the fourth layer on, the same share of an edit moves
  similar subjects' answers far more than on SmolLM2. The cause is not known. The engine then
  keeps the try that moved them least, which can be an earlier layer that holds the new
  answer less surely.

## Models stored as fp8 (the edit rows: removed since)

Qwen's own fp8 copies of Qwen3, on 2026-11-29: Qwen/Qwen3-0.6B-FP8 on a T4 and
Qwen/Qwen3-4B-FP8 on an L4 (both Apache-2.0). Each matrix of their layers is stored as float8
e4m3 numbers with a bf16 scale for each block of 128 by 128; the rest is bf16. The engine
opens them through the library's own fp8 reader, which turns each weight into its numbers
times its blocks' scales, and stores each change back in fp8 with its scales. The same test as
above: the same edit, then the same teaching (learning rate 0.0003, the product's default).

| | Qwen3-0.6B-FP8 | Qwen3-4B-FP8 |
|---|---|---|
| Edit: new answer, before → after | 0.0001 → 0.998 | 0.0000 → 0.990 |
| Layer kept | 8 | 14 |
| Other ways of asking; nearby facts kept | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 |
| Perplexity on neutral text, before → after | 88.68 → 88.67 | 46.85 → 46.83 |
| Findings of the edit's check | none | none |
| Tensors the edit changed | 2: the matrix's numbers and its scales | 2: the same |
| Held-back loss: without → with adapter → merged in fp8 | 4.493 → 4.072 → 4.071 | 3.867 → 3.365 → 3.372 |
| Tensors the merge changed | 112: 56 matrices' numbers and their scales | 144: 72 and their scales |
| Perplexity on neutral text after the teaching | 60.17 | 29.94 |
| The edit's questions still answered "Rome" after it | 3 of 3 | 3 of 3 |
| Findings of the training and its check-up | none | none |
| Tensors, all byte-equal except those named | 507 | 651 |

**What storing back in fp8 costs.** Rounding to fp8 is inside every number above, because a
change is measured as it is stored. To see its cost, the edit was made again at the same
layer with the weight left in float32, never stored: it reached 0.9977 against 0.9982 stored
(0.6B) and 0.9903 against 0.9901 (4B), with the same other ways of asking and nearby facts. For
the teaching, the adapter as trained is the "with" column and the merge stored in fp8 is the
"merged" column: on the 0.6B the merge lost nothing (4.072 → 4.071), and on the 4B it lost
0.006 of the 0.502 the adapter gained. Every changed matrix took a new scale for some of its
blocks: Qwen's fp8 copies fill each block's range to its edge, so any number a change makes
larger takes its block past it.

**The way back.** After each change the model was built as it would be posted: exactly the
named tensors differed, each with the bytes recorded, and every other tensor, the numbers and
scales of every matrix no change touched among them, was byte for byte the model's own. Taken
back, no tensor differed. Opened again by the engine, every weight stored back in fp8 from
what the model computes on gave the bytes on record.

**Opened the plain way.** The model as it leaves was also opened by the library's own class,
told nothing about how it is stored, as anyone who downloads it would open it. On the T4 the
library turns fp8 into plain numbers itself: the posted 0.6B answered "Rome" with 0.998,
against 0.0001 for the original. On the L4 the library keeps the weights in fp8 and its own
fp8 arithmetic needs the `kernels` package, which fetches code from the Hub and is not
installed here: the original and the posted model both opened and both stopped at the same
point.

**mxfp4: not stored back into.** gpt-oss-20b keeps its experts as fp4 numbers (eight sizes, with a sign)
with a power-of-two scale for each 32. The library has no way of its own to store a change
back in it (its reader's reverse does nothing, and its writer is code fetched from the Hub). On
one of gpt-oss-20b's real expert matrices, a change stored back in fp4 the same way kept 0.81
of itself and added rounding noise 0.8 times its own size at a relative change of 0.1, and
0.68 with noise 5 times its size at 0.01; the edits above change their matrix by 0.04 to
0.06. In fp8 the same is 0.99 kept with noise 0.23 times its size at 0.1. The engine also
computes in float32, so gpt-oss-20b would need about 84 GB of a GPU, more than an L40S's 48,
and no smaller real model is stored in mxfp4. So nothing is stored back into mxfp4. Since
2026-11-29 such a model opens for fine-tuning only: LoRA sits on its linear layers, which
gpt-oss keeps in bf16, the merge is stored back into those, and every packed tensor is
posted byte for byte; kept beside the model instead, the adapter leaves every file as it was
and PEFT reads it (`engine/tests/test_quantized.py`, on a tiny gpt-oss stored that way).
It was not run on the real gpt-oss-20b, for the memory above.

## A model only its own code opens: Nanbeige4.2-3B

On 2026-11-29, on an L4, through the engine's own addresses (`own-code` in
`engine/tests/test_real_matrix.py`). Its own code, fetched with its files, opened it with no
notice, and LoRA sat on its 44 projections (23,767 rows of the data set). But the model as
opened does not answer in numbers at all: a plain forward of one prompt, before any adapter,
in f32 with the library's own attention (sdpa), gave values that are not numbers. The first
step's loss was therefore not a number; the engine opened it once more by itself with the
library's plain attention (eager), and the loss was not a number again, so nothing was
taught. Only the attention was tried, so the cause is not proven. Its code was written for
transformers 4.42.4 (its configuration says so), and the engine runs transformers 5.24.1; that
older version does not install beside the engine. A change to its code would be code of ours,
which is not written. Three runs: an L4 for about 6.5 minutes, about nine cents (the first
needed more of the GPU than there was when it opened the model a second time, which is
mended).

## An image model: BK-SDM-Tiny

On 2026-11-29, on a T4 (`engine/tests/test_real_image.py`, since removed; the same model and
data are now the `image` entry of `engine/tests/test_real_recipe.py`), through the engine's own
addresses: nota-ai/bk-sdm-tiny (a Stable Diffusion 1 with a smaller UNet, CreativeML
OpenRAIL-M, at revision `0364108`), taught from Norod78/simpsons-blip-captions (755 pictures
of The Simpsons with captions written by BLIP, CC BY-NC-SA 4.0). It was looked at and fetched
by its parts (15 files, 3.3 GB; its `.bin` and `fp16` copies left out). LoRA of rank 4 sat on
the 72 attention projections of its UNet (431,616 numbers), at diffusers' own learning rate
of 0.0001, one picture a step at 512 pixels, for 200 steps (661 pictures trained on, 94 held
back), in about three minutes.

| | Loss on the 94 held-back pictures |
|---|---|
| Before | 0.108913 |
| With the adapter | 0.108565 |
| Merged into its f32 weights | 0.108565 |

It fits the held-back pictures 0.32% better: a small step, as 200 steps of one picture each
are, and lower with the same noise at the same four steps of the schedule. The merge changed
the 72 tensors by 0.08% of their size, and lost nothing of what the adapter gained. The fast
check-up found nothing and said that the checks of words do not apply. The model as it
leaves differed from its own files in one file alone (`unet/diffusion_pytorch_model.safetensors`),
with the change taken back every file was its own again, byte for byte, and the model opened
again with the commit measured 0.108565 again.

Three held-back captions were drawn before and after, from one seed, 256 pixels wide. Five
of the six pictures came back black: the model's own safety checker, which runs as it was
published, judged them unsafe (why, on these captions, was not looked into). The one it let
through shows that the pictures are made and kept. Which pictures a person sees is the
model's own checker's to decide, not LobotoRoboto's.

## Two more image models: Segmind-Vega (SDXL) and Sana 600M (flow matching)

On 2026-11-30, on an L4 (`engine/tests/test_real_image.py`, since removed; now `image-sdxl`
and `image-sana` in `engine/tests/test_real_recipe.py`), the same way and on the same
data as BK-SDM-Tiny: LoRA of rank 4 on the attention projections of the denoiser, diffusers'
learning rate of 0.0001, one picture a step at 512 pixels, 200 steps, 661 pictures trained
on and 94 held back. Each step was prepared by the model's own pipeline, and one whole step
of it was checked first, as for every image model now.

- segmind/Segmind-Vega (an SDXL distilled to a UNet of 0.75 billion parameters, two text
  encoders, Apache-2.0, at revision `7714c43`): 18 files, 6.6 GB, fetched in 25 seconds;
  LoRA on 120 projections (1,141,760 numbers); 200 steps in about two minutes.
- Efficient-Large-Model/Sana_600M_512px_diffusers (a transformer of 0.6 billion parameters
  taught by flow matching, Gemma 2 2B as its text encoder, Apache-2.0, at revision
  `83d7a19`): 14 files, 8.9 GB, fetched in 37 seconds; LoRA on 224 projections (2,064,384
  numbers); 200 steps in about three minutes.

| Loss on the 94 held-back pictures | Segmind-Vega | Sana 600M |
|---|---|---|
| Before | 0.130224 | 0.938143 |
| With the adapter | 0.127834 | 0.936358 |
| Merged into its f32 weights | 0.127834 | 0.936358 |

Vega fits the held-back pictures 1.8% better and Sana 0.19% better, each with the same noise
at the same four steps of its schedule, and each lost nothing in the merge (the merge changed
the tensors by 0.18% and 0.02% of their size). A loss of flow matching is larger than one of
noise by its nature: the two columns are not to be compared with each other. The fast
check-up found nothing on either and said that the checks of words do not apply. As it
leaves, each model differed from its own files in its denoiser's one file alone
(`unet/diffusion_pytorch_model.safetensors`, `transformer/diffusion_pytorch_model.safetensors`),
and with the change taken back every file was its own again, byte for byte. Vega, opened
again with its commit, measured 0.127834 again. Sana was run twice and gave the very same
numbers both times, step by step; opened a second time beside the engine's own open copy, it
did not fit the L4's 24 GB in f32 (a limit of the test, which holds two copies, not of a
teaching). Neither model has a safety checker, and all twelve pictures were made and kept.

## Cost

All the jobs on this page, including the failed and repeated runs, cost about $1.50: T4s for
39 minutes, L4s for 68 minutes, and an L40S for 11 minutes. Finding and mending the hybrids'
edits, and measuring them again, cost about $2.85 more. The two models stored as fp8, with
one run that failed and was mended, cost about $0.25: a T4 for 8 minutes and an L4 for 14.
The three Qwen-VL runs cost about $0.55: L4s for 12 minutes and an L40S for 13. LFM2-350M cost
about two cents: a T4 for 2 minutes. BK-SDM-Tiny cost about six cents: a T4 for 9 minutes. Segmind-Vega and Sana 600M, with Sana run a second time, cost about
$0.41: an L4 for 31 minutes.

## What is not proven here

- These are small models, with one edit and one short teaching each.
- Of image models, BK-SDM-Tiny, Segmind-Vega and Sana 600M were run, for 200 steps each.
  SD3, FLUX and PixArt-Sigma were taught only at a tiny size: their real weights in f32 need
  more than one 24 GB GPU. The product's own tools and the window were not part of the runs.
- Each change was run once. These are single measurements, not averages.
- The share of 0.3 was chosen on Qwen 3.5 and SmolLM2. Other hybrids than Qwen 3.5 were not
  run.
- The product's own tools, run with a signed-in person, were not part of these runs.
- The default learning rate rests on four models and one data set.
- Models that also hear sound were not run.
- Of models that are not transformers throughout, only LFM2-350M was run; models with
  state-space layers (Nemotron-H, Mamba) were run only tiny (`engine/tests/test_mixture_kinds.py`).
- A model stored in mxfp4 was run only tiny: the real gpt-oss-20b needs about 84 GB of a GPU.
- Of models stored as fp8, only two of Qwen's own plain copies were run. A mixture stored as
  fp8, with its experts' scales, was run only tiny (`engine/tests/test_quantized.py`).

## By a recipe, on real models (2026-11-30)

Two runs of `engine/tests/test_real_recipe.py` on Hugging Face GPUs, each through a shipped
example recipe, with the way back checked; no token passed and nothing created on the Hub.

| Model | Recipe | GPU | Held-back loss: before → with the adapter → merged | Tensors staged | Findings | Test time |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B (half precision) | language | one L4 | 3.587 → 3.260 → 3.260 | 72 | none | 206 s |
| openai/whisper-tiny | speech | one T4 | 4.333 → 1.143 → 1.143 | 64 | none | 28 s |

Together about $0.12 of GPU time, installs included.

## A video model, by a recipe (2026-12-01)

One run of `engine/tests/test_real_video.py` on a Hugging Face GPU, through the shipped video
recipe, with the way back checked; no token passed and nothing created on the Hub. The model
was Wan-AI/Wan2.1-T2V-1.3B-Diffusers at revision `0fad780a534b6463e45facd96134c9f345acfa5b`,
taught on finetrainers/dummy-squish-wds (15 clips) for 40 steps at rank 4.

| Model | Recipe | GPU | Held-back loss: before → with the adapter → merged | Tensors staged | Findings | Whole run |
|---|---|---|---|---|---|---|
| Wan-AI/Wan2.1-T2V-1.3B-Diffusers | video | one L4 | 0.2916 → 0.2375 → 0.2375 | 240 | none | 836 s (fetch 202 s) |

About $0.19 of GPU time.

## Five more kinds, by a recipe (2026-12-01)

Six runs of `engine/tests/test_real_recipe.py` on Hugging Face GPUs (one of them a retry), each
through a shipped example recipe at rank 4, with the way back checked; no token passed and
nothing created on the Hub. Each trained on the one data file named:

- HuggingFaceTB/SmolVLM-256M-Instruct at `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`, stored in
  bf16: Norod78/simpsons-blip-captions at `3fe6546a4680db3b29a73ab9b6d8eeb955c7f3c3` (755
  pictures and captions), 40 steps.
- distilbert/distilbert-base-uncased-finetuned-sst-2-english at
  `714eb0fa89d2f80546fda750413ed43d93601a13`: stanfordnlp/sst2 at
  `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb`, its validation file (872 sentences), 40 steps.
- timbrooks/instruct-pix2pix at `31519b5cb02a7fd89b906d88731cd4d6a7bbf88d`:
  hf-internal-testing/instructpix2pix-10-samples at `5132825c5402c435acc9055204929ae7d010c952`
  (10 edits), 20 steps.
- google/timesfm-2.5-200m-transformers at `5a9806b9b291fad9233b5249d88263f1846304d3`, reading
  16,384 numbers and foretelling 128: autogluon/chronos_datasets at
  `eeecad0b82a8c237e212ce6f8d1abecb513e2cec`, `monash_pedestrian_counts` (3,028 windows from
  52 series), 40 steps.
- microsoft/speecht5_tts at `a01d4f293234515125d07f68be3c36d739ccac93` (the Hub's safetensors
  copy of its weights, refs/pr/28; its main branch keeps them as a pickle only):
  hf-internal-testing/librispeech_asr_dummy at `5be91486e11a2d616f4ec5db8d3fd248585ac07a` (73
  FLAC clips, no speaker's embedding), 40 steps.

| Model | Recipe | GPU | Held-back loss: before → with the adapter → merged | Tensors staged | Findings | Whole run |
|---|---|---|---|---|---|---|
| SmolVLM-256M-Instruct (bf16) | vision_language | one L4 | 5.5013 → 3.2673 → 3.4181 | 210 | none | 162 s |
| distilbert SST-2 | classifier | one T4 | 0.35692 → 0.35169 → 0.35169 | 38 | none | 12 s |
| instruct-pix2pix | image_edit | one L4 | 0.10169 → 0.10146 → 0.10146 | 128 | none | 73 s |
| TimesFM 2.5 200M | time_series | one T4 | 0.092954 → 0.092031 → 0.092031 | 129 | none | 414 s |
| SpeechT5 TTS | text_to_speech | one T4 | 1.0859 → 0.6196 → 0.6196 | 138 | none | 107 s |

What they show, and what they do not:

- The classifier and image editing barely moved. The classifier was already trained on SST-2,
  so little was left to learn from its own sentences; image editing had ten rows, eight taught
  and two held back, from the kind of data InstructPix2Pix was made from, and its held-back
  score rests on two edits.
- SmolVLM's merged score is not its score with the adapter, as every other run's is. Its weights
  are stored in bf16, and a merge rounds the change to bf16; the check after it measures the
  merged weights that are kept. Rounding lost 0.151 of the 2.234 the adapter gained (7%), under
  the engine's finding for a merge that loses more than half. The same probe on a tiny LLaVA
  stored in f32 and in bf16, on a laptop, found the merge maps every tensor (in f32 the two
  scores were the same); in bf16 it lost between -3.5% and 0.6% there.
- Forecasting first ran on ERCOT's hourly load (`ercot` in the same data set) and was refused at
  the look: its loss was not a number. Each of its eight series misses an hour every year
  (18 missing values each), and the example had cut windows over them. It now leaves out a
  stretch of a series that holds a missing number and says how many it left out, or that every
  one does, as every 16,512-hour stretch of ERCOT does; the run was then made on Melbourne's
  pedestrian counts, which have no gap.
- Text to speech was taught with a neutral speaker's embedding (zeros), and what it says is
  sounded back from a spectrogram roughly, with no vocoder.

T4s for 641 s and L4s for 268 s, the failed run included: about $0.13 of GPU time.

## The same kinds again, by the general examples (2026-12-01)

The eighteen examples of each kind became one general example for each type of AI (commit
`bb4701e`). Eight runs on Hugging Face GPUs, through `engine/tests/test_real_recipe.py` and
`engine/tests/test_real_video.py` on the general examples themselves, with the same models,
data, ranks and steps as the runs above (video at 24 steps, not 40), and the way back
checked; no token passed and nothing created on the Hub.

| Kind | Example | Model | GPU | Held-back loss: before → with the adapter → merged | Tensors staged | Findings | Whole run |
|---|---|---|---|---|---|---|---|
| Text classifier | text | distilbert SST-2 | one T4 | 0.356922 → 0.351687 → 0.351687 | 38 | none | 10 s |
| Language | text | Qwen3-8B (half precision) | one L4 | 3.587189 → 3.259663 → 3.259791 | 72 | none | 204 s |
| Speech to text | audio | whisper-tiny | one T4 | 4.333379 → 1.143453 → 1.143453 | 64 | none | 22 s |
| Text to speech | audio | SpeechT5 TTS | one T4 | 1.085929 → 0.619592 → 0.619592 | 138 | none | 108 s |
| Forecasting | tabular | TimesFM 2.5 200M | one T4 | 0.092954 → 0.092031 → 0.092031 | 129 | none | 416 s |
| Vision-language | multimodal | SmolVLM-256M-Instruct (bf16) | one L4 | 5.501292 → 3.269220 → 3.419490 | 210 | none | 166 s |
| Image editing | diffusion | instruct-pix2pix | one L4 | 0.101690 → 0.101459 → 0.101460 | 128 | none | 72 s |
| Video | diffusion | Wan2.1-T2V-1.3B | one L4 | 0.291592 → 0.255736 → 0.255736 | 240 | none | 791 s (job 13 m 40 s) |
| Image generation | diffusion | BK-SDM-Tiny | one T4 | 0.108913 → 0.108801 → 0.108801 | 72 | none | 391 s (run on 2026-12-02, 80 steps) |

Six of the eight give the earlier run's numbers of their kind to four digits or more.
Vision-language, in bf16, came within 0.002 of them (3.2673 and 3.4181 then), as bf16 on a
GPU computes in another order from run to run; video differs because it took fewer steps.
The general examples train as the examples of each kind did. Image generation was not run: its test file held no test any more (its old check was
removed with the engine's own training loops), and it is now the `image` entry of
`engine/tests/test_real_recipe.py`.

T4s for about 20 minutes, one job that hung in its setup and was cancelled included, and L4s
for about 22 minutes: about $0.43 of GPU time.

## Which open models open (checked 2026-11-28 to 2026-11-30)

What follows was held against the engine on the dates it names, and is kept as it was found
then; `docs/spec.md` is the design as it stands.

These are open language models that people use now, taken from Hugging Face's lists of the
most downloaded and trending text-generation and image-text models on 2026-11-28. There is
one entry for each family and size class, from the makers' own repositories, plus one copy
(gpt-oss in bf16).


### Any model, by a recipe

Every training runs by a recipe the doctor writes (in a copy a person runs themselves, their own
agent), in the hosted service's own GPU job or on the machine of that copy (`docs/spec.md`, "Which models"); no example ships. The engine's openers, which a recipe may
call, open what this section lists: its language opener the language models, its image opener
the text-to-image pipelines. Any other model the Hugging Face libraries load from
safetensors is opened by the recipe itself. A model that is not a language model or a
text-to-image pipeline is cloned as its own kind.

**Sizes.** On a GPU a language model computes in its stored format (a T4, with no bfloat16,
in 32 bits), the adapter in 32 bits; the room it needs is about 2.5 bytes a parameter and two
gigabytes: an 8B model fits one L4 (24 GB, $0.80 an hour), a 30B model one A100 (80 GB,
$2.50 an hour). The engine's language and image openers open on one GPU; a recipe that opens
its model with accelerate's `device_map` is spread over all of a machine's GPUs (four L40S
hold 192 GB, at $8.30 an hour).

### The rule

If LoRA can fine-tune a language model, LobotoRoboto supports it, whether or not it was
measured on a real copy first. A model opens when the engine can tell, from the model itself,
that the standard library opens it and that LoRA attaches to it: it has linear layers, stored
in its files, that a gradient reaches. There is no list of model names. Where the library has
no class of its own for a model, the model's own code opens it, like any other model: the rules
of use, which the person agrees to before anything else, say that this code, written by whoever
published the model, runs in the GPU job, with what that job can reach.

Fine-tuning (teaching, forgetting) is offered on every model that opens. Its check is the same
for every model: the loss on rows of the person's own data held back from training, before and
after, and the exact way back. A language model's facts are asked again as well.

Refusing less or more, and shrinking to one use, were direct edits of a model's tensors
until 2026-11-30, and rested on the engine's checks of its structure. They are no longer
made: how readily a model refuses is taught from a data set, like any teaching, and a
specialist is taught for its use. Where the table says why a model was "fine-tuned only", it
tells why those direct edits were refused for it then.

### How it was decided, without fetching any weights

1. The engine's own look at the repository (`hub.look`). It reads the file list, the
   configuration and the index of the weights only, and judges the configuration as it is:
   how the weights are stored, and whether only the model's own code opens it.
2. The model's own configuration, shrunk to a tiny size, was built with random weights by
   the standard library. No code from any model's repository was run on this computer.
3. The engine opened that build, found where LoRA attaches, and ran the checks the direct
   edits rested on while they were made.

Where the look refused the model before any build (gated), the kind was built from the
library's default configuration instead, to show what the kind itself does. Those rows are
marked "kind". A model that only its own code opens was not built here, since that would run
its code on this computer: it is judged from its configuration. A tiny build shows what the engine reads in a model's
structure. Whether a change works well on the real weights is in the sections above.

"Measured" says whether a change was run on a real model: on this one, on another of its
family, or not yet. A model that is supported and not yet measured is opened all the same:
every change on it still has its check before and after, the person's yes and the exact way
back.

| Model | Kind | License | Result | Measured |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B, Qwen3-4B, Qwen3-8B | plain | Apache-2.0 | opens: fine-tuning | Qwen3-4B, and Qwen3-0.6B's fp8 copy |
| Qwen/Qwen2.5-7B-Instruct | plain | Apache-2.0 | opens: fine-tuning | its family, on Qwen2.5-0.5B |
| HuggingFaceTB/SmolLM3-3B | plain | Apache-2.0 | opens: fine-tuning | not yet |
| mistralai/Mistral-7B-v0.1 | plain | Apache-2.0 | opens: fine-tuning | not yet |
| openbmb/MiniCPM5-2B | plain | Apache-2.0 | opens: fine-tuning | its family (llama), on SmolLM2-360M |
| meta-llama/Llama-3.2-1B, Llama-3.1-8B | plain, gated | Llama | opens in the person's own account once they are granted access: fine-tuning (kind) | its family, on SmolLM2-360M |
| google/gemma-3-1b-it | plain, gated | Gemma | opens in the person's own account once they are granted access: fine-tuning (kind) | its family, on Gemma 3 270M |
| microsoft/Phi-4-mini-instruct | plain | MIT | opens: fine-tuning. Its configuration names code of its own, which is not run: the library's own class for its kind (phi3) opens it | this model |
| Nanbeige/Nanbeige4.2-3B | plain | Apache-2.0 | opens with its own code (the library has no class for its kind): fine-tuning | not yet, and not usable as it stands: on an L4 its own code opened it, but its plain answer, before any adapter, is not a number with the library's own attention, and its first step not with the plain one (eager) either, so nothing can be taught. Its code was written for transformers 4.42.4; the engine runs 5.24.1 (above) |
| IFM/K2-Horizon-7B | plain | Apache-2.0 | opens with its own code (the library has no class for its kind): fine-tuning | not yet |
| swiss-ai/Apertus-v1.5-8B | reads images and sound, gated | Apache-2.0 | opens in the person's own account once they are granted access, its language model alone: fine-tuning (kind). Its weights are read where its index names them | not yet |
| Qwen/Qwen3-30B-A3B | mixture | Apache-2.0 | opens: fine-tuning | not yet |
| zai-org/GLM-4.7-Flash, GLM-4.5-Air | mixture | MIT | opens: fine-tuning | not yet |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct | mixture | Apache-2.0 | opens: fine-tuning | not yet |
| allenai/OLMoE-1B-7B-0125-Instruct | mixture | Apache-2.0 | opens: fine-tuning | not yet |
| ibm-granite/granite-3.1-1b-a400m-instruct | mixture | Apache-2.0 | opens: fine-tuning. Its answer is divided by a scale, so only reading its layers through the output table is refused | this model |
| openai/gpt-oss-20b | mixture | Apache-2.0 | opens: fine-tuning only. Its experts are stored in mxfp4, which a change cannot be stored back into; LoRA sits on its attention, which is stored in bf16, and is merged there, every packed byte posted as it came | not yet: in f32 it needs about 84 GB of a GPU |
| unsloth/gpt-oss-20b-BF16 (a copy of it in bf16) | mixture | Apache-2.0 | opens: fine-tuning | not yet |
| deepseek-ai/DeepSeek-V3.2 | mixture | MIT | opens: fine-tuning. Stored as fp8, a block of 128 by 128 to each scale; each change is stored back in fp8 | not yet |
| deepseek-ai/DeepSeek-V4-Flash | mixture | MIT | opens: fine-tuning only. Its experts are packed four bits to a byte inside fp8; they are left as they are, and LoRA sits on its other weights, each change stored back in fp8 | not yet |
| ai-sage/GigaChat4-37B-A4B | mixture | other | opens with its own code (the library has no class for its kind): fine-tuning; stored as fp8 | not yet |
| LiquidAI/LFM2.5-24B-A2B | mixture with convolutions | other | opens: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| Qwen/Qwen3-Coder-Next | hybrid, mixture | Apache-2.0 | opens: fine-tuning | not yet |
| inclusionAI/Ling-3.1-flash | hybrid, mixture | MIT | opens with its own code: the library knows its kind (bailing_hybrid) but not the class its configuration names. Fine-tuning; stored as fp8 | not yet |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | hybrid with state-space layers | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| LiquidAI/LFM3-1.7B | hybrid with convolutions | other | opens: fine-tuning only. Not a transformer throughout | not yet |
| Qwen/Qwen3.5-9B, Qwen3.8-27B | hybrid, reads images | Apache-2.0 | opens its language model alone: fine-tuning | its family, on Qwen 3.5 0.8B and 4B |
| Qwen/Qwen3.5-35B-A3B | hybrid, mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning | not yet |
| Qwen/Qwen3.8-Flash-Next | hybrid, reads images | other | opens its language model alone: fine-tuning only (its hybrid is not read, and it has four streams). LoRA sits on every linear layer, and a merge changes about 724 tensors, under the 1,024 one change may stage | not yet |
| moonshotai/Kimi-K2.5 | mixture, reads images | other | opens its language model alone (the library reads its kind, kimi_k2, as DeepSeek-V3's, so none of its own code is needed): fine-tuning only. Its experts are packed in four bits (compressed-tensors), left as they are; LoRA sits on its attention and dense layers, stored in bf16 | not yet |
| thinkingmachines/Inkling-2-Mini | looped mixture, reads images | Apache-2.0 | refused: stored as NVIDIA modelopt's NVFP4 (with MXFP8), and no official reader opens it: the standard library at its newest version (the pinned 5.24.1) knows its kind but refuses an NVFP4 checkpoint that is already packed, and NVIDIA's `nvidia-modelopt` (0.48.0) restores only a model it saved itself. Nor does transformers' main branch, nor its open pull request for ModelOpt checkpoints (checked 2026-11-29). It names no code of its own, and the refusal says which library would open it. Unpacked it would not fit one 48 GB GPU either | |
| google/gemma-4-26B-A4B-it | mixture, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer has a dense MLP and experts side by side, which the direct edits did not read | not yet |
| google/gemma-4-31B-it | plain, reads images | Apache-2.0 | opens its language model alone: fine-tuning only. Each layer multiplies the whole stream by a stored scale, so the checks the direct edits rested on failed | not yet |
| google/gemma-3-4b-it | reads images, gated | Gemma | opens in the person's own account once they are granted access, its language model alone: fine-tuning (kind) | its family, on Gemma 3 270M |
| Qwen/Qwen3-VL-8B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning | its family, on Qwen3-VL-2B |
| Qwen/Qwen2.5-VL-7B-Instruct | reads images | Apache-2.0 | opens its language model alone, under the whole model's output table: fine-tuning | this model (teaching) |
| MiniMaxAI/MiniMax-M3 | mixture, reads images | other | opens whole, by the library's own class for it, since the library cannot read its language model alone: fine-tuning only, on text. LoRA sits on the linear layers text reaches, and every other tensor is posted byte for byte | not yet |
| LiquidAI/LFM3-VL-2B | reads images | other | opens its language model alone: fine-tuning only. Not a transformer throughout (convolutions) | not yet |
| zai-org/GLM-5.3-Flash | mixture, reads images | MIT | opens its language model alone, stored as fp8: fine-tuning only (a hybrid of linear attention). Each change is stored back in fp8 | not yet |

### Totals

Of these 44 models, 43 open: every one of them for fine-tuning. While the direct edits were
made, 27 took them too, 12 were fine-tuned only, and for the 4 that only their own code
opens, which they took was to be found when one was asked. One of those 4, Nanbeige4.2-3B, opens but was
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

### Image generation

An image model (text to image) opens when Hugging Face's diffusers opens it from its own
`model_index.json`, every part in safetensors, and LoRA has a denoiser to sit on (a `unet` or a
`transformer`). That is read from the model itself, never from a list of names. A part kept
only in one variant of copy (`.fp16`, as many SDXL copies keep their text encoders) is opened
from that copy. A part or a pipeline of the model's own code is opened by that code, as
diffusers opens it (a part's file in its own folder, a pipeline's file named by its index), run
as it was published in the GPU job, and the model is said to run its own code. Only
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

#### Which open image models, checked on 2026-11-30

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
| Kwai-Kolors/Kolors-diffusers | Kolors: a UNet, ChatGLM | Apache-2.0 | was refused: diffusers' own Kolors pipeline needs the sentencepiece library, which the engine carries since 2026-12-01; not opened since | |
| OpenMOSS-Team/MOSS-Image-Base | its own code for its transformer and scheduler | Apache-2.0 | refused when it is opened: its pipeline (MOSSImagePipeline) is not one of diffusers' own, and its index names no file of its own code for it | |
| MiniMaxAI/MiniMax-H3-Image | its classes are not diffusers' 0.43.0; its index names no scheduler and takes its text encoder from another repository | other | refused: not built as a model that is trained (no scheduler, no text encoder of its own) | |
| unsloth/Qwen-Image-2.1-FP8 | single files of weights, fp8 and int8 | other | refused: weights with no configuration beside them, as a single file is | |
| Comfy-Org/Qwen-Image-2.1 | single files of weights, in folders | other | refused: no weights in safetensors at the top of its repository | |
| nvidia/Nemotron-Labs-Image-30B-A3B | a language model's configuration (NemotronHForCausalLM), its own code | other | read as a language model, by its own code: fine-tuning on text; what it draws is not measured | |

#### Totals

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

Video models open on the same library (a video run is measured above).

### What this table does not prove

- A tiny build has its parts and structure checked. Its answers are not checked, and it is
  not the real weights.
- Gated models were not opened with their own configuration.
- Models that only their own code opens were not built here: their code runs only in the
  GPU job.
- Models that hear sound were not built with their own configuration.
- An image model's kind was built at a tiny size from diffusers' own classes, as diffusers'
  own tests build it, not from each model's own configuration. The refusals said to be read
  in diffusers' code were read there and not run.
- The pictures an image model makes before and after a teaching are made and kept; how good
  they are was not judged.
- A model that opens may need more memory than one GPU has: the language opener opens on
  one GPU, in half precision there, so DeepSeek-V3.2 would need about 1.4 TB on one.
- How many tensors a merge changes was counted on each model's own configuration built bare
  at its real size. One change stages at most 1,024; a model with more linear layers than
  that under LoRA is told so when the training is looked at.
