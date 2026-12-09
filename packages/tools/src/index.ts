// The doctor's tools (docs/spec.md, "What it is"). A tool parses what it is given, asks
// the records or the engine or starts a job, and shapes the answer. No rule lives in a
// tool.
//
// They are plain functions in a package of their own, so that whoever the doctor is can
// use the same ones: a person's own agent, Claude Code first, through the door.

import { answer } from "./answer";
import { theCase } from "./cases";
import { evaluate } from "./checkup";
import { diff } from "./diff";
import type { Tool } from "./doctor";
import { examine } from "./examine";
import { facts } from "./facts";
import { gpu } from "./gpu";
import { log } from "./history";
import { job } from "./job";
import { models } from "./models";
import { operate } from "./operate";
import { plan } from "./plan";
import { push } from "./publish";
import { remove } from "./remove";
import { revert } from "./revert";
import { search } from "./search";
import { train } from "./train";

export { noForm, takeAnswer } from "./answer";
export type { Audit, Caller, DataLooked, Doctor, ModelRecord, Tool } from "./doctor";
export { whileItStarts } from "./doctor";
export { DOCTOR_TOOLS, NOT_THE_DOCTORS, refusedToTheDoctor } from "./doctor-door";
export { aboutText } from "./examine";
export { formOf, forTheirApp, pickedIn } from "./form";
// LobotoRoboto's version (`VERSION`, the tools' own package's), which the door reports as
// its own: one number for both.
export { cardTags, cardText, LOG_FOLDER, pullRequestOf, VERSION } from "./history";
export { INSTRUCTIONS } from "./instructions";
export {
  checkedOfMethod,
  checkedOfTraining,
  measuresOfMerge,
  measuresOfPull,
  measuresOfTraining,
} from "./measured";
export { contentOf } from "./media";
export { entriesOf, MOST_ENTRIES, MOST_ENTRY_BYTES } from "./repository-log";
export * from "./shapes";
export {
  LONG_WORK,
  type LongWork,
  POLL_MS,
  TASKS_EXTENSION,
  taskIdOf,
  taskNow,
  taskOfId,
  type Watched,
} from "./tasks";

/**
 * The tools by name, each for one thing: nothing is said twice, and no tool is a second
 * way to what another does. `answer` passes on the person's own yes or no.
 */
export const TOOL_NAMES = [
  "models",
  "search",
  "examine",
  "case",
  "facts",
  "plan",
  "operate",
  "answer",
  "revert",
  "job",
  "log",
  "diff",
  "evaluate",
  "train",
  "push",
  "remove",
  "gpu",
] as const;

export type ToolName = (typeof TOOL_NAMES)[number];

/**
 * The tools whose work waits for the person's yes. None of them gives that yes, and no
 * tool does: where it is given is in the server's instructions. (`gpu` with a `cap` still
 * asks one where an engine runs as a job in the person's own account; it is no longer told,
 * since neither the hosted service nor a copy a person runs themselves asks for a GPU.)
 */
export const WAITS_FOR_A_YES: ReadonlySet<ToolName> = new Set([
  "operate",
  "train",
  "revert",
  "facts",
  "remove",
  "push",
]);

/** The tools, in the order of `TOOL_NAMES`. */
export const tools = [
  models,
  search,
  examine,
  theCase,
  facts,
  plan,
  operate,
  answer,
  revert,
  job,
  log,
  diff,
  evaluate,
  train,
  push,
  remove,
  gpu,
] as const satisfies readonly Tool[];
