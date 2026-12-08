// A person's engine in the cloud: a job on a GPU of Hugging Face's, in their own account.
//
// The records say whether one runs for a model, whether one may start by itself, and
// which machine it is (packages/convex/convex/engines.ts). This file does what they said:
// it starts the job as the person, hands it the engine's code, and finds it again. It
// decides nothing about money.
//
// A job starts from the official PyTorch image at the engine's exact version, keeps the
// image's PyTorch, and is handed the engine's code in its own settings: it installs only
// the packages that are left (docs/spec.md, "The parts, and why each lives where it does").

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import type { FunctionReturnType } from "convex/server";
import { ConvexError } from "convex/values";
import { engineIsAJob } from "../engine-on";
import { type AsServer, convexAsServer } from "./as-server";
import { PIECES, SHA256 } from "./engine-code.generated";
import { need } from "./env";
import { type Forgotten, forgetAt, OUT_OF_TIME, type Place } from "./forget";
import {
  addressOf,
  deleteStorage,
  failureOf,
  finishedAtOf,
  HuggingFaceRefused,
  type JobAsked,
  type Mount,
  machines,
  nameOf,
  stageOf,
  startJob,
  stopJob,
  storageOf,
} from "./hugging-face";

/** Whose engine, and for which of their models (by the model's name in the records). */
export type Whose = { person: string; model: string };

/** A GPU is on its way for this model. Asking again in a little while will find it. */
export class EngineStarting extends Error {
  constructor(
    /** What a person's agent is told: what is starting, what it costs, and what to do. */
    readonly line: string,
    /** The same in a few words, for a line that says how work stands. */
    readonly short: string,
  ) {
    super(line);
    this.name = "EngineStarting";
  }
}

/** No engine can be had for this model, and here is why, in a sentence a person can read. */
export class NoEngine extends Error {
  constructor(readonly reason: string) {
    super(reason);
    this.name = "NoEngine";
  }
}

// The PyTorch the engine is made for (engine/pyproject.toml), and the CUDA it is built
// for (the lockfile's GPU group). A test holds both against the engine's own files.
export const TORCH = "2.15.0";
export const CUDA = "13.2";
// The official PyTorch image a job starts from, by its tag and by its digest: the image
// is the same, byte for byte, every time. It brings PyTorch, its CUDA, Python 3.12 and uv.
export const IMAGE =
  `docker.io/pytorch/pytorch:${TORCH}-cuda${CUDA}-cudnn9-runtime` +
  "@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5";
// What PyTorch says its version is, in that image.
const TORCH_BUILD = `${TORCH}+cu${CUDA.replace(".", "")}`;
// What a job says where the packages it ended with do not agree with each other.
const DISAGREE = "The engine does not fit this image: its packages do not agree with each other.";
// The port the engine serves inside its job.
const PORT = 8787;
// How long an engine is given to say that it is up, in milliseconds.
const ASKED_FOR = 10_000;

/**
 * Whether the engine is a job in a person's own account, and not one on this computer.
 * The window reads the same setting, to say at sign-in what is asked and why
 * (lib/engine-on.ts).
 */
export { engineIsAJob } from "../engine-on";

/**
 * What a job runs: it puts the handed code together, checks it, and installs it into the
 * image's own Python, beside the image's PyTorch. Every other package is installed at the
 * version and hashes the lockfile holds, each without what it depends on, so nothing is
 * resolved again (engine/job-requirements.txt). Before the engine is started, the job
 * proves that it fits: the same PyTorch as the image's, at the engine's version, seeing
 * the GPU, and packages that agree with each other. Where that does not hold, it says so
 * in one line and stops.
 */
function starting(gpu: boolean): { command: string[]; secrets: Record<string, string> } {
  const names = PIECES.map((_piece, at) => `LOBOTOROBOTO_CODE_${at + 1}`);
  const install = "uv pip install --system --break-system-packages --no-deps";
  const script = [
    "set -e -o pipefail",
    "export UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1",
    "mkdir -p /tmp/engine",
    `printf %s "${names.map((name) => `$${name}`).join("")}" | base64 -d > /tmp/engine.tgz`,
    // Code that is not, byte for byte, what the app packed is never run.
    `echo '${SHA256}  /tmp/engine.tgz' | sha256sum -c - > /dev/null`,
    "tar xzf /tmp/engine.tgz -C /tmp/engine",
    `unset ${names.join(" ")}`,
    "cd /tmp/engine",
    // What PyTorch the image holds, written down before anything is installed.
    "python3 -I src/lobotoroboto_engine/fit.py before /tmp/torch.json",
    `${install} --require-hashes -r job-requirements.txt`,
    `${install} .`,
    `python3 -I -m lobotoroboto_engine.fit after /tmp/torch.json ${TORCH_BUILD}${gpu ? " --gpu" : ""}`,
    // The image ships a build tool the engine never uses, which asks for an older `click`
    // than the engine's own packages hold (found on a T4 on 2026-11-27). It goes, so that
    // the check below judges only what the engine runs on. Nothing else is taken away.
    "uv pip uninstall --system --break-system-packages spin || true",
    `uv pip check --system || { echo '${DISAGREE}' >&2; exit 1; }`,
    "exec python3 -m lobotoroboto_engine",
  ].join("; ");
  return {
    command: ["bash", "-c", script],
    secrets: Object.fromEntries(names.map((name, at) => [name, PIECES[at] ?? ""])),
  };
}

/** The job for one engine: the machine the records chose, the model, and the storage. */
export function jobFor(
  engine: { flavor: string; key: string; idleFor: number; atMostFor: number; hosted: boolean },
  model: { repo: string; revision: string },
  storage: string,
): JobAsked {
  const mounts: Mount[] = [
    {
      type: "model",
      source: model.repo,
      mountPath: "/model",
      revision: model.revision,
      readOnly: true,
    },
    { type: "bucket", source: storage, mountPath: "/store" },
  ];
  const mounted = [`${model.repo}@${model.revision}=/model`];
  // Only a machine without a GPU is not asked to see one.
  const { command, secrets } = starting(!engine.flavor.startsWith("cpu"));
  return {
    image: IMAGE,
    command,
    environment: {
      LOBOTOROBOTO_STORE: "file:///store",
      LOBOTOROBOTO_ENGINE_HOST: "0.0.0.0",
      LOBOTOROBOTO_ENGINE_PORT: String(PORT),
      LOBOTOROBOTO_MOUNTED: mounted.join(";"),
      LOBOTOROBOTO_IDLE_EXIT: String(engine.idleFor),
      // Set by the records alone: on the hosted service the engine runs each test itself,
      // never by a recipe's `show` (docs/spec.md, section 3, step 5).
      LOBOTOROBOTO_HOSTED: engine.hosted ? "on" : "off",
    },
    // The key is the job's own. The engine answers nobody without it.
    secrets: { ...secrets, LOBOTOROBOTO_ENGINE_KEY: engine.key },
    flavor: engine.flavor,
    atMostFor: engine.atMostFor,
    mounts,
    port: PORT,
  };
}

/** An engine as the records hand it to the server's side: where it is, and its key. */
type Engine = NonNullable<FunctionReturnType<typeof api.engines.forModel>>;

/**
 * What a person and their agent are told while a GPU comes up: its machine, and never a price
 * by the hour (on the hosted service the GPU is inside the change's price).
 */
function onItsWay(engine: { machine: string }): EngineStarting {
  return new EngineStarting(
    `A GPU is starting for this model: ${engine.machine}. It stops by itself after five idle ` +
      "minutes. Ask again in a minute or two.",
    `Starting a GPU: ${engine.machine}`,
  );
}

/** Why something was refused, where whoever refused it said so in a sentence. */
function reasonOf(error: unknown): string | null {
  if (error instanceof NoEngine) return error.reason;
  if (error instanceof HuggingFaceRefused) return error.reason;
  if (error instanceof ConvexError && typeof error.data === "string") return error.data;
  return null;
}

/** What the records and Hugging Face refuse is said as they said it. */
function plainly(error: unknown): never {
  const reason = reasonOf(error);
  if (reason !== null) throw new NoEngine(reason);
  throw error;
}

async function tokenOf(convex: AsServer, person: string): Promise<string> {
  try {
    return (await convex.action(api.huggingFace.tokenFor, { person })).token;
  } catch (error) {
    return plainly(error);
  }
}

/** Starts the job the records told this caller to start, as the person. */
async function start(convex: AsServer, who: Whose, engine: Engine): Promise<void> {
  const at = { person: who.person, engine: engine.id };
  try {
    const token = await tokenOf(convex, who.person);
    const namespace = await nameOf(token);
    const model = await convex.query(api.models.oneFor, {
      person: who.person,
      model: who.model as Id<"models">,
    });
    const storage = await storageOf(token, namespace);
    const job = await startJob(token, namespace, jobFor(engine, model, storage));
    try {
      await convex.mutation(api.engines.started, { ...at, namespace, job });
    } catch (error) {
      // The records no longer wait for it, as when the person stopped it meanwhile: a
      // job that nobody will use does not run on their money. Where it cannot be
      // cancelled now, it is written down, and the next `cancelLeftJobs` tries again.
      try {
        await stopJob(token, namespace, job);
      } catch {
        await convex
          .mutation(api.engines.oweCancel, { ...at, namespace, job })
          .catch(() => undefined);
      }
      throw error;
    }
  } catch (error) {
    // A GPU that could not be started must not stand in the way of the next try.
    const why = reasonOf(error) ?? "It could not be started.";
    await convex.mutation(api.engines.ended, { ...at, why }).catch(() => undefined);
    plainly(error);
  }
}

/** Where a person's engine answers, and what it asks of a caller. */
export type Reached = {
  url: string;
  headers: Record<string, string>;
  /**
   * Called when the engine did not answer as one that runs: finds out from Hugging Face
   * whether its job is gone, and writes that down. It always throws: a GPU that is coming
   * up, or one that is gone and started anew, is `EngineStarting`.
   */
  silent(): Promise<never>;
};

/**
 * The engine of a person's model. Where none runs, one is started if the records allow
 * it, and the caller is told that it is on its way (`EngineStarting`). Where none can be
 * had, the caller is told why (`NoEngine`).
 */
export async function reach(who: Whose): Promise<Reached> {
  const convex = await convexAsServer();
  const at = { person: who.person, model: who.model as Id<"models"> };
  let engine: Engine | null;
  try {
    engine = await convex.query(api.engines.forModel, at);
    if (!engine) {
      // A job whose cancel is still owed counts toward the one at a time: it is tried again
      // first, so that what was stopped makes room.
      await cancelLeftJobs(who.person).catch(() => undefined);
      const claimed = await convex.mutation(api.engines.claim, {
        ...at,
        machines: await machines(),
      });
      // Nothing starts: a dearer GPU under no cap, or a cap that is spent. The records say
      // why, and what goes on, in their own sentence.
      if (claimed.is === "asks") throw new NoEngine(claimed.why);
      engine = claimed.engine;
      if (claimed.is === "start") {
        // A GPU of the model's that ran outside the cap its work is now under gave its place
        // to this one: the records wrote its job down, and it is cancelled at once.
        await cancelLeftJobs(who.person).catch(() => undefined);
        await start(convex, who, engine);
        throw onItsWay(engine);
      }
    }
  } catch (error) {
    if (error instanceof EngineStarting || error instanceof NoEngine) throw error;
    return plainly(error);
  }
  const found = engine;
  // Somebody else was told to start it a moment ago, and its job is not there yet.
  if (found.state === "claimed" || found.job === null || found.namespace === null) {
    throw onItsWay(found);
  }
  const { job, namespace } = found;
  const token = await tokenOf(convex, who.person);
  const url = addressOf(job, PORT);
  const headers = { authorization: `Bearer ${token}`, "x-engine-key": found.key };

  async function silent(): Promise<never> {
    let stage: Awaited<ReturnType<typeof stageOf>>;
    try {
      stage = await stageOf(token, namespace, job);
    } catch (error) {
      return plainly(error);
    }
    if (stage === "gone") {
      // When it finished, where Hugging Face says: what it spent is counted to then.
      const finished = await finishedAtOf(token, namespace, job).catch(() => null);
      // Where it failed, why, as its agent can act on it (2026-11-30).
      const failed = await failureOf(token, namespace, job).catch(() => null);
      await convex.mutation(api.engines.ended, {
        person: who.person,
        engine: found.id,
        why: failed
          ? `Its job on Hugging Face failed: ${failed}`
          : "Its job on Hugging Face ended.",
        ...(failed ? { failed } : {}),
        gone: true,
        ...(finished === null ? {} : { at: finished }),
      });
      // The next one is started here and now, and the caller is told it is on its way.
      await reach(who);
    }
    throw onItsWay(found);
  }

  if (found.state === "starting") {
    // It runs once it answers. Until then its packages are still being installed.
    let alive = false;
    try {
      // A door that neither answers nor refuses is not waited on for long.
      const answer = await fetch(new URL("/alive", url), {
        headers,
        signal: AbortSignal.timeout(ASKED_FOR),
      });
      alive = answer.ok;
    } catch {
      alive = false;
    }
    if (!alive) return await silent();
    await convex.mutation(api.engines.answered, { person: who.person, engine: found.id });
    // The first moment an engine of the person's answers: what removed models left in
    // their storage is forgotten first.
    await forgetAt(convex, who.person, { url, headers }).catch(() => undefined);
  }
  return { url, headers, silent };
}

/** Whether a GPU was stopped, and why not, in a sentence, where it was not. */
export type Stopped = { stopped: boolean; why?: string };

/**
 * Stops a person's GPU at their word: cancels its job on Hugging Face as the person, and
 * then writes down that it ended. Where the cancel fails, it is written down as ended
 * only if Hugging Face says the job is gone; otherwise the person is told why not.
 */
export async function stop(person: string, engine: string): Promise<Stopped> {
  const convex = await convexAsServer();
  const at = { person, engine: engine as Id<"engines"> };
  try {
    const where = await convex.query(api.engines.jobOf, at);
    if (!where) return { stopped: false, why: "This GPU is not running." };
    const { job, namespace } = where;
    if (job !== null && namespace !== null) {
      const token = await tokenOf(convex, person);
      try {
        await stopJob(token, namespace, job);
      } catch (error) {
        const stage = await stageOf(token, namespace, job).catch(() => null);
        if (stage !== "gone") {
          return { stopped: false, why: reasonOf(error) ?? "The GPU could not be stopped." };
        }
      }
    }
    await convex.mutation(api.engines.stopFor, at);
    return { stopped: true };
  } catch (error) {
    const why = reasonOf(error);
    if (why === null) throw error;
    return { stopped: false, why };
  }
}

/**
 * What became of the GPUs' jobs that a yes left for the app to cancel. `again` is there
 * where something failed that trying again in a little while may mend.
 */
export type Cancelled = { cancelled: number; left: number; why?: string; again?: true };

/** Whether there is still time, before `until`, to ask anything outside the records. */
const inTime = (until: number | undefined) => until === undefined || Date.now() < until;

/**
 * Cancels on Hugging Face, as the person, every job the records still name for them: the
 * GPUs a yes ended when it removed a model of theirs, or their account. Each is written
 * down as done once Hugging Face cancelled it, or says that it is gone, and is never
 * named again: called twice, the second call finds nothing to do. Where a cancel fails,
 * the job stays named, for the next call, and the person is told why. With `until`,
 * nothing is asked of Hugging Face from then on, and what is left stays named.
 */
export async function cancelLeftJobs(person: string, until?: number): Promise<Cancelled> {
  const convex = await convexAsServer();
  const jobs = await convex.query(api.engines.cancelsFor, { person });
  if (jobs.length === 0) return { cancelled: 0, left: 0 };
  if (!inTime(until)) return { cancelled: 0, left: jobs.length, why: OUT_OF_TIME };
  let token: string;
  try {
    token = await tokenOf(convex, person);
  } catch (error) {
    // A sign-in that cannot be had now is not had by trying again.
    const why = reasonOf(error);
    if (why === null) throw error;
    return { cancelled: 0, left: jobs.length, why };
  }
  let cancelled = 0;
  let why: string | undefined;
  let again = false;
  for (const each of jobs) {
    if (!inTime(until)) {
      why = OUT_OF_TIME;
      again = false;
      break;
    }
    try {
      await stopJob(token, each.namespace, each.job);
    } catch (error) {
      const stage = await stageOf(token, each.namespace, each.job).catch(() => null);
      if (stage !== "gone") {
        why = reasonOf(error) ?? "A GPU could not be stopped.";
        again = true;
        continue;
      }
    }
    await convex.mutation(api.engines.cancelledFor, { person, cancel: each.id });
    cancelled++;
  }
  return {
    cancelled,
    left: jobs.length - cancelled,
    ...(why === undefined ? {} : { why }),
    ...(again ? { again: true as const } : {}),
  };
}

/** Where an engine of a person's answers right now, or nothing: nothing is started for it. */
async function answeringNow(convex: AsServer, person: string): Promise<Place | null> {
  const [engine] = await convex.query(api.engines.answeringFor, { person });
  if (!engine || engine.job === null) return null;
  const token = await tokenOf(convex, person);
  return {
    url: addressOf(engine.job, PORT),
    headers: { authorization: `Bearer ${token}`, "x-engine-key": engine.key },
  };
}

/**
 * Has the engine forget, as the person, what the records still owe for them after a yes
 * that removed a model of theirs or their account. It never starts a GPU: on a computer's
 * own engine it is done at once; where the engine is a job, only through one of theirs
 * that answers now, and otherwise when one next does (`reach`). Where their account is
 * deleted and the engine is a job, their whole storage is deleted, with their own token.
 * Called twice, the second call finds nothing to do. `again` is there where something
 * failed that trying again in a little while may mend: not where no GPU of theirs runs,
 * nor where their sign-in cannot be had. With `until`, nothing is asked outside the
 * records from then on, and what is left stays owed.
 */
export async function forgetOwed(person: string, until?: number): Promise<Forgotten> {
  const convex = await convexAsServer();
  const owed = await convex.query(api.removal.owedFor, { person });
  if (owed.length === 0) return { forgotten: 0, left: 0 };
  if (!inTime(until)) return { forgotten: 0, left: owed.length, why: OUT_OF_TIME };
  try {
    if (!engineIsAJob()) {
      const here = { url: need("ENGINE_URL"), headers: { "x-engine-key": need("ENGINE_KEY") } };
      return await forgetAt(convex, person, here, owed, until);
    }
    if (owed.some((row) => row.all)) {
      // Their whole storage goes, and with it whatever any row names.
      const token = await tokenOf(convex, person);
      if (!inTime(until)) return { forgotten: 0, left: owed.length, why: OUT_OF_TIME };
      try {
        await deleteStorage(token, await nameOf(token));
      } catch (error) {
        const why = reasonOf(error);
        if (why === null) throw error;
        return { forgotten: 0, left: owed.length, why, again: true };
      }
      await convex.mutation(api.removal.forgotten, { person, ids: owed.map((row) => row.id) });
      return { forgotten: owed.length, left: 0 };
    }
    const place = await answeringNow(convex, person);
    if (!place) {
      return {
        forgotten: 0,
        left: owed.length,
        why: "No GPU of yours runs now. It is forgotten when the next one starts.",
      };
    }
    return await forgetAt(convex, person, place, owed, until);
  } catch (error) {
    const why = reasonOf(error);
    if (why === null) throw error;
    return { forgotten: 0, left: owed.length, why };
  }
}
