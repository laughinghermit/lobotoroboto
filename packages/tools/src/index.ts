// The doctor's tools (docs/design.md, "What it is"). A tool parses what it is given, asks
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
export type {
  Audit,
  Caller,
  CaseBrief,
  CaseEntry,
  CheckUpRecord,
  Clock,
  CommitKind,
  CommitRecord,
  DataLooked,
  Doctor,
  Engine,
  FactRecord,
  FactSaid,
  FactToWrite,
  GpuRecord,
  Gpus,
  HubFound,
  Jobs,
  MethodMade,
  MethodRecord,
  MethodSettings,
  ModelRecord,
  OwnQuestion,
  PlanRecord,
  PublicationRecord,
  Records,
  RequestRecord,
  StandingRecord,
  SubscriptionRecord,
  TableRecord,
  Tool,
  TrainingRecord,
  TrainingToWrite,
  WaitingRecord,
} from "./doctor";
export { REAL_CLOCK, whileItStarts } from "./doctor";
export { aboutOf, aboutText } from "./examine";
export { CHOICE, CHOICES, formOf, forTheirApp, IN_THEIR_APP, pickedIn } from "./form";
export { BEFORE_GIT, GIT, kindWord, shortHash } from "./git";
// LobotoRoboto's version (`VERSION`, the tools' own package's), which the door reports as
// its own: one number for both.
export {
  cardTags,
  cardText,
  historyParts,
  historyText,
  LOG_FOLDER,
  MOST_DESCRIPTION,
  pullRequestOf,
  VERSION,
} from "./history";
export { INSTRUCTIONS } from "./instructions";
export { lineFromOne } from "./layers";
export {
  checkedOf,
  checkedOfMethod,
  checkedOfTraining,
  measuresOf,
  measuresOfMerge,
  measuresOfPull,
  measuresOfRefusing,
  measuresOfShrink,
  measuresOfTraining,
  testedOf,
} from "./measured";
export { type Content, contentOf, MEDIA, type Media, mediaOf, withMedia } from "./media";
export {
  classesOf,
  EXAMPLES,
  type Example,
  examplePath,
  nearestExample,
  trimmedSettings,
} from "./nearest";
export {
  ENTRY_NOTE,
  entriesOf,
  entryPath,
  type LogFile,
  MOST_ENTRIES,
  MOST_ENTRY_BYTES,
  readRepositoryLog,
} from "./repository-log";
export * from "./shapes";
export {
  LONG_WORK,
  type LongWork,
  POLL_MS,
  TASKS_EXTENSION,
  type TaskNow,
  taskIdOf,
  taskNow,
  taskOfId,
  type Watched,
} from "./tasks";
export { toldLine } from "./told";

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
 * tool does: `answer` passes on the person's own, in the words they wrote.
 */
export const WAITS_FOR_A_YES: ReadonlySet<ToolName> = new Set([
  "operate",
  "train",
  "revert",
  "facts",
  "remove",
  "push",
  "gpu",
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
