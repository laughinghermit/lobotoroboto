---
name: diagnose
description: "Write the person's own facts down in their words with LobotoRoboto, and use them as the tests of every change, for any kind of model. Use it when the person states facts, asks what a model knows or gets wrong, or wants a model tested against what they hold true."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__facts mcp__lobotoroboto__evaluate"
---

# The person's facts, as tests

The rules are in the server's instructions. This skill says how to do this one job well.

## Steps

1. `facts` with nothing: the list. If it is empty, ask the person what the model should
   know, and `say` their facts in their words. Your own guesses go in with `add`, as
   drafts, unconfirmed: only a fact the person confirmed is a test.
2. To see how a model stands on them now, `evaluate` it with nothing staged: it runs every
   test that stands on it, those of the person's facts among them, by its recipe's `show`.
   Or ask one with `examine` and `input`.
3. A fact it gets wrong is taught with the `train` skill, from a data set on the Hub: one
   fact alone is not changed directly. Put the person's facts on the subject among the
   plan's `tests`, each with `fact`: its sentence is then their own words, and it is run
   again after every later change.

## Writing a fact with `say`

- "Dodoma is the capital of Tanzania": subject Tanzania, relation capital, answer Dodoma,
  prompt "The capital of {} is".
- "Marie Curie was born in Warsaw": subject Marie Curie, relation birthplace, answer Warsaw,
  prompt "{} was born in".
- `words` is what the person wrote, word for word.
- A fact the person confirmed changes only with their yes: `correct` or `remove` asks it.

## What to tell the person

- After `say`: each sentence as it was written down.
- After a check-up: how many of their facts' tests passed, and those that failed, quoting
  what the model gave. What is true is what they said, never your own knowledge.
- An unconfirmed fact is an opinion: say so.
