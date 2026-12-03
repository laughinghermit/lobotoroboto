// Long work as an MCP Task (the extension `io.modelcontextprotocol/tasks`, on the protocol's
// revision 2026-07-28), where the person's agent's app takes one: the call that starts the
// work answers at once with a task, the app asks how it stands (`tasks/get`), and the
// answer comes when the work is done.
//
// A task keeps nothing of its own. Its name says what it watches, and how it stands is read
// each time from the same records the window and `job` read: no second source of truth.
// So it outlives a restart of the app, and of the agent. Where an app takes no task, the
// same work is followed with `job`, as before.

import { z } from "zod";
import { checkUpStanding } from "./checkup";
import { type Caller, calledOf, type Doctor } from "./doctor";
import { standing } from "./job";
import { lineFromOne } from "./layers";
import { push } from "./publish";

export const TASKS_EXTENSION = "io.modelcontextprotocol/tasks";

/** The requests whose yes starts work of some minutes on a model's GPU. */
export const LONG_WORK = ["train", "method", "publish"] as const;
export type LongWork = (typeof LONG_WORK)[number];

/**
 * What one task watches: the work a yes started (a teaching, a change of a kind, a push),
 * a full check-up, or a GPU that is coming up for a call to be made again.
 */
export type Watched =
  | { kind: "work"; model: string; request: string; action: LongWork }
  | { kind: "check-up"; model: string }
  | { kind: "gpu"; model: string; tool: string };

const WATCHED = z.discriminatedUnion("kind", [
  z.strictObject({
    kind: z.literal("work"),
    model: z.string().min(1).max(200),
    request: z.string().min(1).max(64),
    action: z.enum(LONG_WORK),
  }),
  z.strictObject({ kind: z.literal("check-up"), model: z.string().min(1).max(200) }),
  z.strictObject({
    kind: z.literal("gpu"),
    model: z.string().min(1).max(200),
    tool: z.string().min(1).max(32),
  }),
]);

const NAMED = z.strictObject({ watched: WATCHED, at: z.number().int().nonnegative() });

/** How often the app is asked to look: the work takes minutes. */
export const POLL_MS = 5_000;
// A check-up the records began this long before its task was made is still its own: the
// records' clock and the app's need not agree to the second.
const CLOCKS_DIFFER_MS = 60_000;

const PREFIX = "lrt_";

function base64url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

function fromBase64url(text: string): string {
  const binary = atob(text.replaceAll("-", "+").replaceAll("_", "/"));
  return new TextDecoder().decode(Uint8Array.from(binary, (each) => each.charCodeAt(0)));
}

/**
 * A task's name: what it watches and when it was made, in letters a header carries. It
 * names nothing of whose it is: that is always the caller's, from their sign-in.
 */
export function taskIdOf(watched: Watched, at: number): string {
  return `${PREFIX}${base64url(JSON.stringify({ watched, at }))}`;
}

/** What a task's name says, or nothing where it is no name this door gave. */
export function taskOfId(id: string): { watched: Watched; at: number } | null {
  if (!id.startsWith(PREFIX) || id.length > 1_000) return null;
  try {
    const parsed = NAMED.safeParse(JSON.parse(fromBase64url(id.slice(PREFIX.length))));
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}

/**
 * How a task stands now: still working, with how it goes; done, with its answer; or failed,
 * where the work did not finish, with why and what to do.
 */
export type TaskNow =
  | { status: "working"; line: string }
  | { status: "completed"; line: string; result: unknown }
  | { status: "failed"; line: string; error: string };

/** How the work a task watches stands, read from the records. Looks, and changes nothing. */
export async function taskNow(
  doctor: Doctor,
  caller: Caller,
  watched: Watched,
  at: number,
): Promise<TaskNow> {
  const model = await doctor.records.model(caller.person, watched.model);
  // A GPU can come up for a model that is not cloned yet: there is no record of it to
  // watch, so the call is made again, as without a task.
  if (!model && watched.kind === "gpu") {
    const result = {
      model: watched.model,
      gpu: "starting" as const,
      next: `A GPU is coming up for it. Wait a minute or two, then call \`${watched.tool}\` again, as you called it before.`,
    };
    return { status: "completed", line: "A GPU is coming up.", result };
  }
  if (!model) {
    const result = {
      model: watched.model,
      known: false as const,
      next: "The person has no model of that name any more. `models` lists theirs.",
    };
    return { status: "completed", line: "The model is gone.", result };
  }
  const called = calledOf(model);

  if (watched.kind === "gpu") {
    const gpu = await doctor.records.gpu(caller.person, model.id);
    if (gpu?.state === "starting") {
      return { status: "working", line: `Starting a GPU: ${gpu.machine}, ${gpu.price}` };
    }
    return {
      status: "completed",
      line: gpu ? "The GPU is up." : "No GPU is starting for this model now.",
      result: {
        model: called,
        gpu,
        next: `${gpu ? "The GPU is up" : "No GPU is starting for it now"}: call \`${watched.tool}\` again, as you called it before. \`job\` says how the model stands.`,
      },
    };
  }

  if (watched.kind === "check-up") {
    const found = await doctor.records.checkUp(caller.person, model.id);
    if (!found || found.startedAt < at - CLOCKS_DIFFER_MS || found.state === "running") {
      return { status: "working", line: lineFromOne(model.work?.line ?? model.line) };
    }
    if (found.state === "failed") {
      return {
        status: "failed",
        line: "The check-up did not finish.",
        error: `The full check-up of ${called} did not finish. \`evaluate\` says what was measured before it stopped; call it to start the check-up again.`,
      };
    }
    return {
      status: "completed",
      line: "The full check-up is done.",
      result: checkUpStanding(called, found),
    };
  }

  // The work a yes started: done once the records say what became of it.
  const requests = await doctor.records.requests(caller.person, model.id);
  const request = requests.find((each) => each.id === watched.request);
  const over =
    !request ||
    request.state === "denied" ||
    request.state === "withdrawn" ||
    (watched.action === "publish"
      ? request.state === "used" &&
        (await doctor.records.publication(caller.person, model.id))?.state !== "posting"
      : request.became !== null && request.became !== "working");
  if (!over) {
    const posting =
      watched.action === "publish"
        ? await doctor.records.publication(caller.person, model.id)
        : null;
    const table = posting ? null : await doctor.records.table(caller.person, model.id);
    return {
      status: "working",
      line: lineFromOne(posting?.line ?? table?.line ?? model.line),
    };
  }
  if (watched.action === "publish") {
    const posted = await doctor.records.publication(caller.person, model.id);
    if (posted?.state === "failed") {
      return {
        status: "failed",
        line: "The push did not go through.",
        error: `${posted.line} \`push\` with \`model\` and \`watch\` says how it stands; \`push\` again asks to push it again.`,
      };
    }
  }
  const result =
    watched.action === "publish"
      ? await push.run(doctor, caller, { model: called, watch: true })
      : (await standing(doctor, caller, called)).answer;
  return { status: "completed", line: "The work is done.", result };
}
