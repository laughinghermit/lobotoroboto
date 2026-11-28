# What was measured on real models

Both kinds of change, on real models of each kind the engine opens, measured on 2026-11-28
on rented GPUs on Hugging Face. These runs drive the engine directly, through the same
addresses the app calls. They do not go through the product's tools, and no person's records
are involved. The test is `engine/tests/test_real_matrix.py`.

| Kind | Model | License |
|---|---|---|
| Plain transformer | HuggingFaceTB/SmolLM2-360M-Instruct | Apache-2.0 |
| Mixture of experts (32 experts, 8 per token) | ibm-granite/granite-3.1-1b-a400m-instruct | Apache-2.0 |
| Hybrid of full and linear attention | principled-intelligence/Qwen3.5-0.8B-text-only (a third party's text-only copy of Qwen 3.5 0.8B) | Apache-2.0 |
| Reads images too (a hybrid inside) | Qwen/Qwen3.5-0.8B | Apache-2.0 |

For the model that reads images, only its language model is opened and changed. Its vision
side and connector are never changed, and no image is ever an input to a test: every
question here is text.

## One fact edited

"The Eiffel Tower is located in the city of" was changed to "Rome". The change was planned,
tried at the plan's three layers, and measured on 2 other ways of asking and 4 nearby
landmarks that must keep their answers.

| | Plain | Mixture | Hybrid | Reads images |
|---|---|---|---|---|
| New answer, before → after | 0.0000 → 0.996 | 0.0000 → 0.999 | 0.0001 → 0.953 | 0.0001 → 0.604 |
| Layer kept | 11 | 10 (experts) | 2 (linear attention) | 2 (linear attention) |
| Other ways of asking that follow | 2 of 2 | 2 of 2 | 2 of 2 | 1 of 2 |
| Nearby facts kept | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Perplexity on neutral text, before → after | 52.30 → 52.29 | 21.73 → 21.75 | 62.42 → 62.40 | 62.42 → 62.34 |
| Findings of the engine's check | none | none | none | one |
| Time for the change | 30 s | 80 s | 71 s | 72 s |

On the model that reads images, the engine's tries at layers 6 and 4 reached 0.97 but kept
only 2 and 1 of the 4 nearby facts. It kept the try at layer 2, which left all four alone.

## Taught with LoRA after the edit

The model with the edit kept was taught from WikiText-2's training text (Salesforce/wikitext,
named on the Hub), with the same settings for every model: rank 8, learning rate 0.001,
40 steps, merged into the model's own bf16. The loss is measured on rows held back from
training. The fast check-up then asks the edit's three questions again.

| | Plain | Mixture | Hybrid | Reads images |
|---|---|---|---|---|
| Tensors changed by the merge | 64 | 48 | 30 | 30 |
| Held-back loss: without → with adapter → merged | 3.999 → 3.740 → 3.740 | 3.464 → 3.408 → 3.405 | 4.149 → 3.881 → 3.881 | 4.151 → 3.890 → 3.890 |
| Perplexity on neutral text, before → after | 52.29 → 40.82 | 21.75 → 22.21 | 62.40 → 59.38 | 62.34 → 59.90 |
| The edit's questions still answered "Rome" | 3 of 3 | 2 of 3 (a finding) | 2 of 3 (a finding) | 2 of 3, as before the teaching |
| Findings of the training itself | none | none | none | none |
| Time for 40 steps and the merge | 28 s | 49 s | 66 s | 67 s |

On the mixture and the hybrid, the teaching wore away one of the edit's ways of asking. The
check-up named this as a finding, which is the case it exists to catch. On the mixture, the
held-back loss fell by less, and perplexity on the neutral text rose slightly.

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
  the library opens a model that reads images. On text it answered "Rome" with 0.60 after
  the edit and 0.80 after the teaching, against 0.0001 before.
- **Taken back:** with the teaching taken back, only the edit's tensor still differed. With
  the edit taken back too, no tensor differed. Reopening the model agreed in each case.
- **The engine's working copy:** the copy of the model the engine keeps in memory between
  requests ended each change exactly as it began.

The first run of the image-reading row failed on the test itself, not on the engine. That
model keeps 36 of its tensors in f32, and the test compared them as bf16. The test was
mended and the row was run again.

## Larger models

The same test on three larger models: Qwen/Qwen3-4B (plain, Apache-2.0) on an L4,
ibm-granite/granite-3.1-3b-a800m-instruct (mixture, Apache-2.0) on an L4, and Qwen/Qwen3.5-4B
(a hybrid that also reads images, Apache-2.0) on an L40S. All eight of the engine's checks
passed on the real weights, except on Granite, whose answer is divided by a scale: only
reading its layers through the output table is refused there.

| | Qwen3-4B | Granite 3B-A800M | Qwen3.5-4B |
|---|---|---|---|
| Edit: new answer, before → after | 0.0000 → 0.991 | 0.0003 → 0.991 | 0.0001 → 0.436 |
| Layer kept | 14 | 18 | 2 (linear attention) |
| Other ways of asking; nearby facts kept | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 | 2 of 2; 4 of 4 |
| Findings of the edit's check | none | none | none |
| Tensors merged by the teaching | 72 | not yet measured | 40 |
| Held-back loss: without → with → merged | 3.862 → 3.410 → 3.410 | not yet measured | 3.557 → 3.253 → 3.253 |
| The edit's questions still answered "Rome" after it | 2 of 3 (a finding) | not yet measured | 2 of 3 (a finding) |
| Tensors, all byte-equal except those named | 398 | 290 | 738, of which 312 outside the language model |

On Qwen3.5-4B the plan now also tries the nearest layer of full attention, layer 7. It reached
0.87 but kept only 2 of the 4 nearby facts. The engine kept layer 2, which kept all four, so
the extra try did not change the outcome here. The posted model opened whole and answered
"Rome" with 0.44 after the edit and 0.65 after the teaching. Qwen3-4B's 72-tensor merge was
possible only after the cap on a merge was raised from 64 to 512 tensors, as many as a
check-up takes.

## Cost

The small models' jobs ran for 28 minutes on T4s, about $0.19, including one failed run. The
larger ones ran on L4s and an L40S, about $0.65 so far, including two runs whose teaching
failed on the test itself: it held on to a model and two did not fit the GPU.

## What is not proven here

- These are small models, with one edit and one short teaching each.
- Each change was run once. These are single measurements, not averages.
- The same edit at the same layer gave 0.95 on the text-only copy of Qwen 3.5 0.8B and 0.60
  on Qwen's own. How sensitive an edit is to such differences is not known.
- The product's own tools, run with a signed-in person, were not part of these runs.
- The teaching settings were the same for all models. They were not tuned for any of them.
- Models that also hear sound were not run.
