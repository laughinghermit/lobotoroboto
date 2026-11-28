---
name: train
description: "Teach, fine-tune or make forget an open model from a Hugging Face data set with LobotoRoboto, or make it a specialist for one use: under the person's one yes. Use it when the person wants a model taught a domain, a style or many facts from a data set, to forget a text, to be specialized or shrunk for one use, or asks how a training goes."
allowed-tools: "mcp__plugin_lobotoroboto_lobotoroboto__models mcp__plugin_lobotoroboto_lobotoroboto__job"
---

# Teach a model from a data set

The rules are in the server's instructions. This skill says how to do this one job well.

## When to teach and when to edit

Teach from a data set when what is wanted is many facts of one subject (more than about
ten), a manner, a skill or a use. One fact, or a few that do not hang together, is an edit:
the `operate` skill. When a teaching is merged, the earlier edits of facts committed in the
model are asked again: one that no longer holds is a finding, and it is not committed by
itself.

## Steps

1. `examine` the model, and `case` with `complaint`: what the person wants, in their words.
2. `train` with `action: "start"`, `dataset` (owner/name) and a `goal` in one
   sentence. `merge: true` only when the person wants it in the weights. The text comes
   from the Hub by the data set's name only: never from you, a file or a paste.
3. Read the person the question: the data set, its license, a few rows quoted, the steps,
   and where the adapter goes. Wait for their words, then `answer`.
4. `train` with `action: "watch"`, or `job` with `wait`, until it is trained.
   `action: "stop"` ends it early and holds on to what it learned.
5. Without `merge`: the adapter stays beside the model, which is as it was. Done.
6. With `merge`: the merged copy is staged. Run the `check-up` skill. It is committed
   by itself if every part finds nothing; otherwise the person decides.
7. `examine` a few questions of the kind it was taught, and tell the person.

## What to tell the person

- Before the yes: the data set, its license, the rows quoted, and whether it is merged.
- While it runs: the step, the loss, and what the GPU costs.
- After: the loss on rows held back, with and without the adapter, and what the check-up
  found.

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
