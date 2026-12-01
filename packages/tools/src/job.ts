import { dollarsOf } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import { type Caller, calledOf, type Doctor, REAL_CLOCK, tool } from "./doctor";
import { modelName } from "./examine";
import { lineFromOne, measuredFromOne } from "./layers";

/** What a job wrote down, read back. Nothing, while there is none. */
function read(text: string): unknown {
  if (text === "") return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

// How long `wait` holds a call at most, and how often it looks meanwhile.
export const MOST_WAIT_SECONDS = 50;
export const LOOK_EVERY_MS = 2_000;
// The most calls of one person that wait at the same time, in one running copy of the app.
// A further one answers at once, as without `wait`: waiting holds a call open, and an agent
// that waits on many at once would hold many.
export const MOST_WAITING_CALLS = 2;
const waitingCalls = new Map<string, number>();

/** What a call that may not wait is told, before what the answer says to do. */
export const WAITING_ALREADY =
  "Two calls of yours already wait on the person's work. This one answers at once, as without `wait`: wait on one at a time, or ask again in a while.";

/** How the work on a model stands, and what of it a wait watches for a change. */
export async function standing(doctor: Doctor, caller: Caller, name: string) {
  const model = await doctor.records.model(caller.person, name);
  if (!model) {
    return {
      watched: "none",
      answer: {
        model: name,
        known: false as const,
        next: "No work was started on this model. Use `examine` to bring it in.",
      },
    };
  }
  if (model.state !== "ready") {
    return {
      watched: JSON.stringify([model.state, model.line]),
      answer: {
        model: calledOf(model),
        known: true as const,
        state: model.state,
        line: lineFromOne(model.line),
      },
    };
  }
  const [table, requests, gpu] = await Promise.all([
    doctor.records.table(caller.person, model.id),
    doctor.records.requests(caller.person, model.id),
    doctor.records.gpu(caller.person, model.id),
  ]);
  const waitsFor =
    table?.state === "staged"
      ? table.asks
        ? ("the person" as const)
        : ("the full check-up" as const)
      : null;
  const next =
    waitsFor === "the person"
      ? "Tell the person what the check found, in plain words. If they want to commit it anyway, `operate` with `keep_anyway` asks them; to throw it away, `operate` with `roll_back`."
      : waitsFor === "the full check-up"
        ? "Run the full check-up: `evaluate` with every part. The change is committed by itself if it finds nothing."
        : null;
  return {
    watched: JSON.stringify([model.state, model.line, model.work, table, requests]),
    answer: {
      model: calledOf(model),
      known: true as const,
      state: model.state,
      line: lineFromOne(model.line),
      // The GPU in the person's own Hugging Face account, with what it costs, and where it
      // runs under a yes with a cap, the cap and what was spent under it. Nothing, where none
      // runs, and on a person's own computer.
      gpu: gpu
        ? {
            state: gpu.state,
            // Where its job failed: why, and what to change (2026-11-30).
            ...(gpu.failed
              ? {
                  failed: gpu.failed,
                  what_to_do:
                    "Change what the error points at (the recipe, the rows a step, the rank, or a larger GPU) and try again: a failed training with `train` and `retry` under the same yes. Nothing was kept.",
                }
              : {}),
            machine: gpu.machine,
            price: gpu.price,
            since: gpu.since,
            ...(gpu.cap === undefined || gpu.cap === null
              ? {}
              : {
                  cap: dollarsOf(gpu.cap),
                  spent: dollarsOf(gpu.spent ?? 0),
                }),
          }
        : null,
      // A job that only looks at the model, such as a check-up, while it is at it.
      looking: model.work ? { ...model.work, line: lineFromOne(model.work.line) } : null,
      table: table
        ? {
            state: table.state,
            // A change of a kind says which.
            ...(table.method ? { kind: table.method.settings.kind } : {}),
            // While the job works: how its work goes right now.
            line: table.line === null ? null : lineFromOne(table.line),
            tensors: table.tensors.map((tensor) => tensor.name),
            waits_for: waitsFor,
            // Why the person is asked: a check found something, or what their yes was
            // for has changed since, such as the fact itself.
            ...(table.asks && table.why
              ? {
                  because:
                    table.why === "found"
                      ? ("a check found something" as const)
                      : ("something changed since the yes" as const),
                }
              : {}),
            ...(table.tests ? { tests: table.tests } : {}),
            // What the engine measured and what its check found, as the person reads them.
            measured: measuredFromOne(
              read(table.measures),
              table.method?.settings.kind === "shrink" ? table.method.settings.of : model.layers,
            ),
            check: read(table.checked),
          }
        : null,
      requests: requests.map((request) => ({
        request: request.id,
        action: request.action,
        state: request.state,
        why: request.why,
        // For a yes that a job used: what became of the change.
        ...(request.became ? { became: request.became } : {}),
      })),
      ...(next === null ? {} : { next }),
    },
  };
}

export const job = tool({
  name: "job",
  title: "How work stands, and waiting for it",
  description: [
    "Say how the work on a model stands, and wait for it to move: progress, status, whether",
    "a change was committed, and what a request waits for.",
    "Give `model`. Give `wait`, up to 50 seconds, to have the answer come as soon as",
    "something changes: use it in place of asking again and again, and tell the person what",
    "`line` says while you wait.",
    "Back come the model's `state` and `line`, the `gpu` with its machine, price and since",
    "when, and under a yes with a cap the `cap` and what was `spent` (tell the person; `gpu` stops it), what",
    "lies on the operating `table` (its `tests` as counts, what was `measured`, with layers counted from 1 as the window counts them, and the",
    "`check` it got, and what it `waits_for`), each newest `request` with what `became` of",
    'the work, and with `wait`, `changed`. `became` is "working", "waits" (for the full',
    'check-up), "asks" (a check found something: nothing is committed until the person decides),',
    '"kept" (committed), or "off" (stopped or thrown away). Follow `next` where it is given.',
    "While a GPU starts, a tool answers that it is starting: tell the person its price, and",
    "ask again in a minute or two.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    wait: z.number().int().min(1).max(MOST_WAIT_SECONDS).optional(),
  }),
  onlyLooks: true,
  async run(doctor, caller, input) {
    const first = await standing(doctor, caller, input.model);
    if (input.wait === undefined || !first.answer.known) return first.answer;
    const held = waitingCalls.get(caller.person) ?? 0;
    if (held >= MOST_WAITING_CALLS) {
      const then = (first.answer as { next?: string }).next;
      return {
        ...first.answer,
        changed: false as const,
        next: then === undefined ? WAITING_ALREADY : `${WAITING_ALREADY} ${then}`,
      };
    }
    waitingCalls.set(caller.person, held + 1);
    try {
      const clock = doctor.clock ?? REAL_CLOCK;
      const until = clock.now() + input.wait * 1_000;
      let now = first;
      while (clock.now() < until) {
        await clock.sleep(Math.min(LOOK_EVERY_MS, until - clock.now()));
        now = await standing(doctor, caller, input.model);
        if (now.watched !== first.watched) return { ...now.answer, changed: true as const };
      }
      return { ...now.answer, changed: false as const };
    } finally {
      const left = (waitingCalls.get(caller.person) ?? 1) - 1;
      if (left > 0) waitingCalls.set(caller.person, left);
      else waitingCalls.delete(caller.person);
    }
  },
});
