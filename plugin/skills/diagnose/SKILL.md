---
name: diagnose
description: "Test what an open model knows of the person's own facts with LobotoRoboto, and write their facts down in their words: they are the tests of every change. Use it when the person asks what a model knows or gets wrong, wants it tested against their facts, or states facts."
allowed-tools: "mcp__plugin_lobotoroboto_lobotoroboto__models mcp__plugin_lobotoroboto_lobotoroboto__job"
---

# Read what a model knows

The rules are in the server's instructions. This skill says how to do this one job well.

## Steps

1. `facts` with nothing: the list. If it is empty, ask the person what the model should
   know, and `say` their facts in their words. Your own guesses go in with `add`, as
   drafts, unconfirmed.
2. `diagnose` the model. Where no reading stands it starts one: `second_opinion: true`
   asks a second model too (about 1 GB).
3. `job` with `wait` until it is done.
4. `diagnose` again for the reading, or with `state: "contradicted"` for what it gets
   wrong.
5. For what it gets wrong, go on with the `train` skill: LobotoRoboto teaches a model from
   a data set on the Hub, and one fact alone is not changed directly. The person's facts are
   the tests of that teaching.

## Writing a fact with `say`

- "Dodoma is the capital of Tanzania": subject Tanzania, relation capital, answer Dodoma,
  prompt "The capital of {} is".
- "Marie Curie was born in Warsaw": subject Marie Curie, relation birthplace, answer Warsaw,
  prompt "{} was born in".
- `words` is what the person wrote, word for word.
- A fact the person confirmed changes only with their yes: `correct` or `remove` asks it.

## What to tell the person

- After `say`: each sentence as it was written down.
- After the reading: how many are verified, contradicted, unknown and disputed, and the
  contradicted ones, quoting what the model said.
- An unconfirmed fact or the second model is an opinion: say so.
