# What was measured on real models

Both kinds of change, on one small real model of each kind the engine opens, measured on
2026-11-28 on rented GPUs on Hugging Face (one Nvidia T4 each). These runs drive the engine
directly, through the same addresses the app calls. They do not go through the product's
tools, and no person's records are involved. The test is `engine/tests/test_real_matrix.py`.

| Kind | Model | License |
|---|---|---|
| Plain transformer | HuggingFaceTB/SmolLM2-360M-Instruct | Apache-2.0 |
| Mixture of experts (32 experts, 8 per token) | ibm-granite/granite-3.1-1b-a400m-instruct | Apache-2.0 |
| Hybrid of full and linear attention | principled-intelligence/Qwen3.5-0.8B-text-only (a third party's text-only copy of Qwen 3.5 0.8B) | Apache-2.0 |

## One fact edited

"The Eiffel Tower is located in the city of" was changed to "Rome". The change was planned,
tried at the plan's three layers, and measured on 2 other ways of asking and 4 nearby
landmarks that must keep their answers.

| | Plain | Mixture | Hybrid |
|---|---|---|---|
| New answer, before → after | 0.0000 → 0.996 | 0.0000 → 0.999 | 0.0001 → 0.953 |
| Layer kept | 11 | 10 (experts) | 2 (linear attention) |
| Other ways of asking that follow | 2 of 2 | 2 of 2 | 2 of 2 |
| Nearby facts kept | 4 of 4 | 4 of 4 | 4 of 4 |
| Perplexity on neutral text, before → after | 52.30 → 52.29 | 21.73 → 21.75 | 62.42 → 62.40 |
| Findings of the engine's check | none | none | none |
| Time for the change | 30 s | 80 s | 71 s |

## Taught with LoRA after the edit

The model with the edit kept was taught from WikiText-2's training text (Salesforce/wikitext,
named on the Hub), with the same settings for every model: rank 8, learning rate 0.001,
40 steps, merged into the model's own bf16. The loss is measured on rows held back from
training. The fast check-up then asks the edit's three questions again.

| | Plain | Mixture | Hybrid |
|---|---|---|---|
| Tensors changed by the merge | 64 | 48 | 30 |
| Held-back loss: without → with adapter → merged | 3.999 → 3.740 → 3.740 | 3.464 → 3.408 → 3.405 | 4.149 → 3.881 → 3.881 |
| Perplexity on neutral text, before → after | 52.29 → 40.82 | 21.75 → 22.21 | 62.40 → 59.38 |
| The edit's questions still answered "Rome" | 3 of 3 | 2 of 3 (a finding) | 2 of 3 (a finding) |
| Findings of the training itself | none | none | none |
| Time for 40 steps and the merge | 28 s | 49 s | 66 s |

On the mixture and the hybrid, the teaching wore away one of the edit's ways of asking. The
check-up named this as a finding, which is the case it exists to catch. On the mixture, the
held-back loss fell by less, and perplexity on the neutral text rose slightly.

## The way back, and everything else left alone

After each change, the model was built as it would be posted. Every tensor in it was
fingerprinted (sha256 of its format, shape and bytes) and compared with the model's own
files:

- **Changed tensors:** exactly the tensors each change named were different, each holding
  the bytes the change recorded. That is 1 for each edit, plus 64, 48 or 30 for the teaching.
- **Every other tensor:** byte for byte as the model's own files have it. That covers 290,
  218 and 320 tensors in all.
- **Taken back:** with the teaching taken back, only the edit's tensor still differed. With
  the edit taken back too, no tensor differed. Reopening the model agreed in each case.
- **The engine's working copy:** the copy of the model the engine keeps in memory between
  requests ended each change exactly as it began.

## Cost

The three jobs together ran for 15.5 minutes on T4s, about $0.10. That includes starting
each job and fetching the model.

## What is not proven here

- These are three small models, with one edit and one short teaching each. Larger models of
  the same kinds were not run in this round.
- Each change was run once. These are single measurements, not averages.
- The product's own tools, run with a signed-in person, were not part of these runs.
- The teaching settings were the same for all three models. They were not tuned for any of
  them.
