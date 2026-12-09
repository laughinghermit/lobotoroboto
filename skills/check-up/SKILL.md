---
name: check-up
description: "Read and judge LobotoRoboto's check-up of a staged change, or of a model as it is, for any kind of model: every test of the change and every test that stands from earlier commits (the person's facts among them), each a plain sentence with what the model gave before and after, judged by you in a copy the person runs themselves and by a judge apart on the hosted service. Use it when a change is staged, when `job` says its tests wait for your verdicts, or when the person wants a model tested or evaluated, or asks what it gets wrong of what they hold true."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__job mcp__lobotoroboto__log mcp__lobotoroboto__evaluate"
---

# The check-up

The rules are in the server's instructions. This skill says how to do this one job well.

A test is one plain sentence of what has to hold, and an input. Before and after a change
the model is given each input through its recipe's `show`, and each test is judged from its
sentence and the two outputs: on the hosted service by a judge apart, never by you; in a copy
the person runs themselves by you (step 3). After every change, every test of the earlier commits runs
again: one that passed and now fails is a finding.

## Steps

1. `job` the model: is something staged, and do its tests wait for your verdicts?
2. `evaluate` the model: each test with its sentence, its input, and what the model gave
   before and after. A staged change's tests run by themselves once it is staged. With
   nothing staged, `evaluate` runs the tests that stand on the model as it is: `job` with
   `wait`, then `evaluate` again.
3. In a copy the person runs themselves, judge every test at once: `evaluate` with `verdicts`, one for each test that does not
   say `must_refuse`: `passes` (what the sentence says holds after), `fails` (it does not),
   or `changed` (the output moved in a way the sentence does not settle), each with `why`,
   one plain sentence. Judge from the sentence and the two outputs alone: what is true is
   what the person said, their facts, never your own knowledge.
4. `job` again: `became` says whether it was committed (`kept`). Nothing failed or changed:
   it was committed under the yes already given; ask for nothing more.
   - `asks`: tell the person what failed or changed. In a copy they run themselves,
     `operate` with `keep_anyway` if they want it committed anyway, with `roll_back` to
     throw it away. On the hosted service it is not delivered, and the price is given back.

## What to tell the person

- How many tests ran, how many pass, fail or changed, and the sentence of each one that
  failed or changed, quoted.
- A test that must refuse shows you no output. Where one moved, only the person reads both
  outputs, on the model's page in the window. In a copy they run themselves they decide in a
  form their app shows (`operate` with `keep_anyway`, then `answer` with the request alone):
  tell them so. No typed yes commits it. On the hosted service such a change is not
  delivered.
- No finding means nothing that was tested broke, not that nothing changed.
- With nothing staged it is a baseline of the model as it is.
