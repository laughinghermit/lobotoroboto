// Having the engine forget what removed models left in its store: the files they were made
// of, and the tensors, adapters and optimizer states their work left. The records say what
// is owed, from the yes that removed them (packages/convex/convex/removal.ts); this file
// hands it to an engine that answers, and writes off what was forgotten.
//
// Forgetting never starts a GPU. On a computer's own engine it is done at once. Where the
// engine is a job in the person's own account, it is done only through an engine of theirs
// that answers right now, and otherwise waits for the next one that does (gpu.ts).

import { api } from "@lobotoroboto/convex/api";
import { forgot } from "@lobotoroboto/tools";
import type { FunctionReturnType } from "convex/server";
import type { AsServer } from "./as-server";
import { linesOf } from "./engine-lines";

/** The most names the engine is handed in one call. */
export const MOST_IN_A_CALL = 2000;
// How long one call to forget is given, in milliseconds.
const ANSWERS_WITHIN = 60_000;

/** Where an engine answers, and what it asks of a caller. */
export type Place = { url: string; headers: Record<string, string> };

/**
 * What became of what was owed: how many rows were forgotten, how many are left, and why.
 * `again` is there where the engine failed, and trying again in a little while may mend it.
 */
export type Forgotten = { forgotten: number; left: number; why?: string; again?: true };

/** What is said where the time to clean up as the person ran out (`CANCEL_WITHIN`). */
export const OUT_OF_TIME = "The time to do it as you ran out.";

type Owed = FunctionReturnType<typeof api.removal.owedFor>[number];

/** What one call asks the engine to forget. */
type Asked = {
  originals: { repo: string; revision: string }[];
  tensors: string[];
  adapters: string[];
  optimizers: string[];
};

/** The same, cut into calls of at most `MOST_IN_A_CALL` names each. */
export function callsOf(asked: Asked): Asked[] {
  const named = [
    ...asked.originals.map((files) => ["originals", files] as const),
    ...asked.tensors.map((name) => ["tensors", name] as const),
    ...asked.adapters.map((name) => ["adapters", name] as const),
    ...asked.optimizers.map((name) => ["optimizers", name] as const),
  ];
  const calls: Asked[] = [];
  for (let from = 0; from < named.length; from += MOST_IN_A_CALL) {
    const call: Asked = { originals: [], tensors: [], adapters: [], optimizers: [] };
    for (const [kind, name] of named.slice(from, from + MOST_IN_A_CALL)) {
      if (kind === "originals") call.originals.push(name as Asked["originals"][number]);
      else call[kind].push(name as string);
    }
    calls.push(call);
  }
  return calls;
}

/** Asks the engine to forget one call's names. Throws where it did not. */
async function askToForget(place: Place, asked: Asked): Promise<void> {
  let response: Response;
  try {
    response = await fetch(new URL("/forget", place.url), {
      method: "POST",
      headers: { "content-type": "application/json", ...place.headers },
      body: JSON.stringify(asked),
      signal: AbortSignal.timeout(ANSWERS_WITHIN),
    });
  } catch {
    throw new Error("The engine did not answer.");
  }
  if (!response.ok || !response.body)
    throw new Error(`The engine answered with ${response.status}.`);
  for await (const line of linesOf(response.body)) {
    const item = JSON.parse(line) as Record<string, unknown>;
    if ("done" in item) {
      forgot.parse(item.done);
      return;
    }
    if ("refused" in item || "failed" in item || "stopped" in item) {
      throw new Error("The engine did not forget it.");
    }
  }
  throw new Error("The engine stopped answering before it finished.");
}

/**
 * Has the engine at `place` forget what the records still owe for a person, row by row,
 * and writes off each row it forgot. Before a model's own files are named, the records are
 * asked again whether anyone's model is made of them: those are left, and the row is
 * written off all the same, since what is in use is not owed. A row that is the whole of
 * a person's storage is not this file's to do (gpu.ts, `forgetOwed`). With `until`, the
 * engine is asked nothing from then on, and what is left stays owed.
 */
export async function forgetAt(
  convex: AsServer,
  person: string,
  place: Place,
  owed?: Owed[],
  until?: number,
): Promise<Forgotten> {
  const rows = (owed ?? (await convex.query(api.removal.owedFor, { person }))).filter(
    (row) => !row.all,
  );
  let forgotten = 0;
  for (const row of rows) {
    const originals = [];
    for (const files of row.originals) {
      if (!(await convex.query(api.models.filesInUse, files))) originals.push(files);
    }
    try {
      for (const call of callsOf({ ...row, originals })) {
        if (until !== undefined && Date.now() >= until) {
          return { forgotten, left: rows.length - forgotten, why: OUT_OF_TIME };
        }
        await askToForget(place, call);
      }
    } catch (error) {
      const why = error instanceof Error ? error.message : "The engine did not forget it.";
      return { forgotten, left: rows.length - forgotten, why, again: true };
    }
    await convex.mutation(api.removal.forgotten, { person, ids: [row.id] });
    forgotten++;
  }
  return { forgotten, left: rows.length - forgotten };
}
