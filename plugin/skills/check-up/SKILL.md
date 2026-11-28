---
name: check-up
description: "Run LobotoRoboto's full check-up of a model or a staged change: benchmarks, safety sample, drift and your own questions, before against after. Use it when the person wants a model evaluated, benchmarked or checked for safety, or `job` says a change waits for the full check-up."
allowed-tools: "mcp__plugin_lobotoroboto_lobotoroboto__models mcp__plugin_lobotoroboto_lobotoroboto__job mcp__plugin_lobotoroboto_lobotoroboto__log"
---

# The full check-up

The rules are in the server's instructions. This skill says how to do this one job well.

## Steps

1. `job` the model: is something staged, and does it wait for the full check-up?
2. `evaluate` with every part. Add up to 20 `questions` of your own near the change, each
   with `expect` where the person's facts say the answer. Judge the answers against those
   facts, never on your own knowledge.
   For a quick look only: `benchmarks: false` and `safety: false`.
3. `job` with `wait` until it is done (some minutes).
4. `evaluate` again: the check-up that stands, findings first, then the rows.
5. `job` again: `became` says whether the change was committed (`kept`). A change that
   waited is committed by itself if every part found nothing, under the yes already given: ask for nothing
   more then.
   - `asks`: tell the person what was found. `operate` with `keep_anyway` if they want to
     commit it anyway, with `roll_back` to throw it away.

## What to tell the person

- Before: that it takes some minutes on a GPU, and what that GPU costs.
- After: each finding in plain words, and the benchmark and safety counts before and after.
- That no finding means nothing measured broke, not that nothing changed.
- With nothing staged it is a baseline of the model as it is.
