import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { lineFromOne } from "./layers";
import { waitingOf } from "./waiting";

// The most models listed in one answer: a line for each.
const MOST_MODELS = 50;

export const models = tool({
  name: "models",
  title: "Where things stand",
  description: [
    "Start here: list the person's models, every question that waits for their answer, and what to do first. Call it at the start of a session, and to find a request again when the session that asked is gone.",
    "Give nothing.",
    'Back come `models` (each by its name on the Hub, or a branch by its own name with `branch_of`, with `state` "fetching", "ready" or "failed", `access` "public", "gated" or "private", and a `line` where there is more to say), `waiting` (each `request` with its `model` and `asks`, one sentence that says what is asked), `subscription` where LobotoRoboto\'s plan holds, and `next`.',
    "Read a question's `asks` to the person before you pass on their answer with `answer`. One with `pass_on: false` is the person's alone, in a form their app shows: `answer` with its `request` alone.",
    "Subscribing is the person's own, in a browser: in Settings in the window. No tool subscribes.",
  ].join(" "),
  input: z.strictObject({}),
  onlyLooks: true,
  alwaysLoad: true,
  async run(doctor, caller) {
    const [found, subscription, requests] = await Promise.all([
      doctor.records.models(caller.person),
      doctor.records.subscription(caller.person),
      doctor.records.waiting(caller.person),
    ]);
    const waiting = await waitingOf(doctor, requests);
    const toPass = waiting.filter((each) => each.pass_on).length;
    const next =
      toPass > 0
        ? `${toPass === 1 ? "A question waits" : `${toPass} questions wait`} for the person. Read each \`asks\` to them, wait for their own answer, and pass it on with \`answer\`.`
        : waiting.length > 0
          ? "What waits is the person's alone, in a form their app shows: read them each `asks`, then call `answer` with its `request` alone. You cannot answer it."
          : found.length === 0
            ? "The person has no model yet. Ask which one to work on: `search` finds one, and `examine` brings it in."
            : "Nothing waits. Ask the person what they want of a model, and note it with `case` and `complaint`.";
    return {
      models: found.slice(0, MOST_MODELS).map((model) => ({
        model: calledOf(model),
        // A copy says what it is a copy of, by the name that was called when it was started.
        ...(model.name === undefined ? {} : { branch_of: model.copyOf ?? null }),
        state: model.state,
        access: model.access ?? "public",
        ...(model.line === "" ? {} : { line: lineFromOne(model.line) }),
      })),
      ...(found.length > MOST_MODELS
        ? {
            more_models: `The first ${MOST_MODELS} are listed, and ${found.length - MOST_MODELS} more are not. Any of them can be named to \`examine\`.`,
          }
        : {}),
      waiting,
      // Where the plan's limit is off, nothing about plans is said.
      ...(subscription.limited
        ? {
            subscription: {
              paid: subscription.paid,
              free: subscription.free,
              models: subscription.models,
              price: subscription.price,
            },
          }
        : {}),
      next,
    };
  },
});
