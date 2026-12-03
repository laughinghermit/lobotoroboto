// The one place that calls the engine.
//
// The engine answers every call with a stream of lines (engine/.../server.py): lines that
// say how the work goes, beats while nothing new is to be said, and one last line that is
// the answer. What it answers is checked against the shape it should have before anything
// is done with it.
//
// Where the engine is depends on where the app runs. On a laptop there is one, at an
// address of that computer. In the cloud each person has their own: a job on a GPU in
// their own Hugging Face account, one for their work on one model (gpu.ts). So a call
// says whose engine it is for.

import type { z } from "zod";
import { linesOf } from "./engine-lines";
import { need } from "./env";
import { EngineStarting, engineIsAJob, NoEngine, reach, type Whose } from "./gpu";

export { EngineStarting, type Whose };

/** The engine will not do this, and says why in a sentence a person can read. */
export class EngineRefused extends Error {
  constructor(readonly reason: string) {
    super(reason);
    this.name = "EngineRefused";
  }
}

/**
 * No engine could be had for the work (gpu.ts, `NoEngine`): a GPU that would cost more than
 * one that starts by itself, under no cap, a cap that is spent, or Hugging Face refusing. The
 * sentence is the records' or Hugging Face's, never the engine's: nothing a model gave is in
 * it, so a job may say it as it is.
 */
export class EngineNotHad extends EngineRefused {
  constructor(reason: string) {
    super(reason);
    this.name = "EngineNotHad";
  }
}

/** The engine was stopped before it finished. */
export class EngineStopped extends Error {
  constructor() {
    super("The engine was stopped before it finished.");
    this.name = "EngineStopped";
  }
}

/** The engine could not be reached, or could not finish. Trying again may help. */
export class EngineFailed extends Error {
  constructor(message: string) {
    super(message);
    this.name = "EngineFailed";
  }
}

type Options = {
  /** Called with each line that says how the work goes. */
  onLine?: (line: string) => void | Promise<void>;
  /** Stops the call, and with it the engine's work. */
  signal?: AbortSignal;
  /**
   * Asked whenever the engine says something, which is every few seconds at least:
   * whether its work is still wanted. Once it is not, the call is ended, and the engine
   * stops its work because nobody waits for it any more.
   */
  stillWanted?: () => boolean | Promise<boolean>;
  /**
   * The person's own token for Hugging Face, for the one call that posts their model to a
   * repository of theirs. It goes to the engine in a header of its own, for that call
   * alone, and nowhere else: never into a body, a line or an error.
   */
  hubToken?: string;
};

// What Hugging Face's own door answers with for a job that is not there, or not yet.
const NOBODY_THERE = [404, 502, 503, 504];

type Path =
  | "/look"
  | "/fetch"
  | "/train/look"
  | "/train/steps"
  | "/train/finish"
  | "/show"
  | "/diff"
  | "/publish"
  | "/pull-request"
  | "/pull/check"
  | "/pull/compare"
  | "/merge/combine"
  // Called by itself, without `callEngine`, only where an engine answers already
  // (forget.ts): forgetting never starts a GPU.
  | "/forget";

/** The header that carries the person's own token to the engine, where a call needs it. */
function forTheHub(options: Options): Record<string, string> {
  return options.hubToken === undefined ? {} : { "x-hub-token": options.hubToken };
}

/** Asks the one engine of this computer. */
async function askedHere(
  path: Path,
  body: unknown,
  options: Options,
  signal: AbortSignal,
  stopped: () => boolean,
): Promise<Response> {
  try {
    return await fetch(new URL(path, need("ENGINE_URL")), {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-engine-key": need("ENGINE_KEY"),
        ...forTheHub(options),
      },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (stopped()) throw new EngineStopped();
    throw new EngineFailed(
      `The engine did not answer. Is it running? (${error instanceof Error ? error.message : "no answer"})`,
    );
  }
}

/**
 * Asks a person's own engine, which is a job in their account. Where it is still coming
 * up, nobody waits here: the caller is told so (`EngineStarting`). A tool says so to the
 * person's agent; a job's step answers `Starting`, and its workflow waits its own way
 * (`callEngineOrStarting`).
 */
async function askedOfAJob(
  who: Whose,
  path: Path,
  body: unknown,
  options: Options,
  signal: AbortSignal,
  stopped: () => boolean,
): Promise<Response> {
  try {
    const place = await reach(who);
    let response: Response | null = null;
    try {
      response = await fetch(new URL(path, place.url), {
        method: "POST",
        headers: { "content-type": "application/json", ...place.headers, ...forTheHub(options) },
        body: JSON.stringify(body),
        signal,
      });
    } catch {
      if (stopped()) throw new EngineStopped();
    }
    if (response !== null && !NOBODY_THERE.includes(response.status)) return response;
    // The job did not answer as one that runs. Whether it is gone is found out, and the
    // caller is told that a GPU is on its way, or why there is none.
    return await place.silent();
  } catch (error) {
    if (error instanceof NoEngine) throw new EngineNotHad(error.reason);
    throw error;
  }
}

/**
 * Calls the engine and waits for its answer, which has to fit `shape`. `who` says whose
 * engine: a person's, for one of their models. Only a first look at a model that nobody
 * has yet, on a laptop, names nobody.
 *
 * Throws `EngineRefused` with the reason when the engine refuses, or when no engine can
 * be had. Throws `EngineStarting` when a person's GPU is still coming up: nothing was
 * asked of it then.
 */
export async function callEngine<Shape extends z.ZodType>(
  who: Whose | null,
  path: Path,
  body: unknown,
  shape: Shape,
  options: Options = {},
): Promise<z.infer<Shape>> {
  // The call ends when its caller says so, or when its work is no longer wanted.
  const ending = new AbortController();
  const stopped = () => options.signal?.aborted === true || ending.signal.aborted;
  options.signal?.addEventListener("abort", () => ending.abort(), { once: true });
  if (options.signal?.aborted) ending.abort();

  let response: Response;
  if (!engineIsAJob()) {
    response = await askedHere(path, body, options, ending.signal, stopped);
  } else if (who === null) {
    throw new EngineFailed("This call does not say whose engine it is for.");
  } else {
    response = await askedOfAJob(who, path, body, options, ending.signal, stopped);
  }
  if (response.status === 401) throw new EngineFailed("The engine did not accept the key.");
  if (!response.ok || !response.body) {
    throw new EngineFailed(`The engine answered with ${response.status}.`);
  }

  try {
    for await (const line of linesOf(response.body)) {
      // What arrives after the call was ended is not taken, the answer included.
      if (stopped()) throw new EngineStopped();
      const item = JSON.parse(line) as Record<string, unknown>;
      if ("done" in item) return shape.parse(item.done);
      if (typeof item.refused === "string") throw new EngineRefused(item.refused);
      if ("stopped" in item) throw new EngineStopped();
      if ("failed" in item) throw new EngineFailed("The engine could not finish this work.");
      if (typeof item.line === "string") await options.onLine?.(item.line);
      // Anything else is a beat: the engine is still at work. Line or beat, this is the
      // moment to ask whether the work is still wanted.
      if (options.stillWanted && !(await options.stillWanted())) {
        ending.abort();
        throw new EngineStopped();
      }
    }
  } catch (error) {
    if (stopped()) throw new EngineStopped();
    throw error;
  }
  throw new EngineFailed("The engine stopped answering before it finished.");
}

/**
 * What a step of a job answers where the person's GPU is still coming up: the line that
 * says so, with the machine and its price. Its workflow waits its own way and asks the
 * step again (workflows/until-up.ts).
 */
export type Starting = { starting: string };

/** Whether a step answered that the person's GPU is still coming up. */
export function isStarting(answer: unknown): answer is Starting {
  return (
    typeof answer === "object" &&
    answer !== null &&
    !Array.isArray(answer) &&
    Object.keys(answer).length === 1 &&
    typeof (answer as Partial<Starting>).starting === "string"
  );
}

/**
 * The first call to the engine in a step of a job. Where the person's GPU is still coming
 * up, nothing is asked of it: the step's line says so, with the machine and its price, as
 * it says for as long as it takes; whether the work is still wanted is asked, and where it
 * is not, the call ends as stopped (`EngineStopped`); otherwise the step answers `Starting`
 * and gives up its turn. A step calls this before it has asked the engine anything, so that
 * running it again does nothing twice.
 */
export async function callEngineOrStarting<Shape extends z.ZodType>(
  who: Whose | null,
  path: Path,
  body: unknown,
  shape: Shape,
  options: Options = {},
): Promise<z.infer<Shape> | Starting> {
  try {
    return await callEngine(who, path, body, shape, options);
  } catch (error) {
    if (!(error instanceof EngineStarting)) throw error;
    await options.onLine?.(error.short);
    if (options.signal?.aborted || (options.stillWanted && !(await options.stillWanted()))) {
      throw new EngineStopped();
    }
    return { starting: error.short };
  }
}
