---
name: train
description: "Teach an open model with LoRA from a Hugging Face data set with LobotoRoboto, make it forget a text, or make it a specialist for one use: auditable, under the person's one yes, checked, and can be reverted. Use it when the person wants a model taught a subject, a domain, a manner or a skill, wants it to know or say something else (one fact among them), to forget a text, to be specialized or shrunk for one use, or asks how a training goes."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__job"
---

# Teach a model from a data set

The rules are in the server's instructions. This skill says how to do this one job well.

## What is taught

What a model knows, a subject, a manner, a skill or a use is taught from a data set on the
Hub. How it refuses is the `operate` skill.

When the person wants one fact changed, say so plainly: LobotoRoboto changes what a model
knows by fine-tuning it from a data set on the Hub, and one fact alone is not changed
directly. Help them find or name a data set that teaches it. LobotoRoboto's `search` finds
models only: name data sets you know of, or ask the person to find one on
huggingface.co/datasets. Write their fact down with `facts` `say`: it is a test of the
teaching.

When a teaching is merged, the tests of the edits committed earlier in the model are asked
again, old edits of one fact among them: one that no longer holds is a finding, and it is
not committed by itself.

## Steps

1. `examine` the model, and `case` with `complaint`: what the person wants, in their words.
2. `train` with `action: "start"`, `dataset` (owner/name, such as Salesforce/wikitext) and
   a `goal` in one sentence. `file` and `column` name the data file and its text column
   when the first is not the one. `merge: true` only when the person wants it in the
   weights. The text comes from the Hub by the data set's name only: never from you, a
   file or a paste.
3. Read the person the question: the data set, its license, a few rows quoted, the steps,
   and where the adapter goes. Where the tool says their app asks them in a form, `answer`
   with the request alone at once; elsewhere wait for their words, then `answer`.
4. `train` with `action: "watch"`, or `job` with `wait`, until it is trained.
   `action: "stop"` ends it early and holds on to what it learned.
5. Without `merge`: the adapter stays beside the model, which is as it was. Done.
6. With `merge`: the merged copy is staged. Run the `check-up` skill. It is committed
   by itself if every part finds nothing; otherwise the person decides.
7. `examine` a few questions of the kind it was taught, and tell the person.
8. Offer the way back and the record: `revert` reverts HEAD, and `log` saved to a file.

## What to tell the person

- Before the yes: the data set, its license, the rows quoted, and whether it is merged.
- While it runs: the step, the loss, and what the GPU costs.
- After: the loss on rows held back, with and without the adapter, and what the check-up
  found, their own facts among the tests.
- That a teaching moves what the data set holds, and more: the check-up says what it
  measured, not that nothing else changed.

## Forget a text

`train` with `aim: "forget"` and the data set that holds what the model should not know.
It is always merged, and committed only if the full check-up finds nothing. Tell the person its
error on the text to forget (higher is what was asked) and on ordinary text (it should
stay). Say that forgetting of this kind is shallow: LobotoRoboto does not say the
knowledge is gone for good.

## Make a specialist

1. Teach it for the use: `train` with the use's data set and `merge: true`, then the
   full check-up.
2. Shrink it on the same text: `plan` with `kind: "shrink"`, the same `dataset`, and
   `layers` (a tenth to a fifth of them; a quarter at most). `operate`, then the full
   check-up.
3. Teach it again on the same text, to heal what the shrink cost.

Posted, its silent layers are left out: a tenth to a fifth smaller, and worse at what is
not its use, which the check-up says.
