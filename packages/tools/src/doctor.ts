// What a tool is handed, and what a tool is.
//
// A tool parses what it is given, asks the records or the engine or starts a job, and
// shapes the answer. It holds no rule: the rules are in Convex. So a tool is given only
// the few things it may ask for, and whoever the doctor is (a person's own agent, through
// the door) is handed the same tools.

import type { z } from "zod";
import type {
  Access,
  Attention,
  Differed,
  FileRecord,
  Look,
  PullChecked,
  PullCompared,
  Ran,
  ShownBack,
  TrainingLooked,
} from "./shapes";

/** A file of one revision as the Hub records it: git's name, and an LFS file's sha256. */
export type HubFile = { path: string; size: number; sha256: string | null; blob: string };

/**
 * Who a tool acts for: one person, through one agent of theirs, or through LobotoRoboto's own
 * doctor on the hosted service, let in by the app for one change on one model.
 */
export type Caller = {
  /** The account's own name in the records. */
  person: string;
  /** The name the agent's program gave itself when it was let in, such as "Claude Code". */
  agent: string;
  /** A person's own agent, or LobotoRoboto's doctor. Left out: a person's own agent. */
  kind?: "agent" | "doctor";
  /** The model of the doctor's change, by its name in the records. */
  model?: string | null;
  /**
   * The grant it came through the door with, which every call to the records names: the
   * records read its kind from it, and hold their rules by it.
   */
  grant?: string;
};

/** A person's model, as the records have it. */
export type ModelRecord = {
  id: string;
  /** Its name on the Hub. A copy has the name of the model it is a copy of. */
  repo: string;
  /** A copy's own name, by which it is called. Left out: a model brought in from the Hub. */
  name?: string;
  revision: string;
  family: string;
  /** Who may read it on the Hub. Left out: public. */
  access?: Access;
  state: "fetching" | "ready" | "failed";
  /** How it stands, in a sentence. */
  line: string;
  /** A job that is looking at the model right now, and how that goes. */
  work: { kind: string; line: string } | null;
  files: FileRecord[];
  /** The tensors kept changes gave it: the model as its history has it is its files with
   * these laid over. */
  overlays: { name: string; sha256: string }[];
  /** How many layers it has, where that is known. */
  layers?: number | null;
  /**
   * Its raw facts, as the tools wrote them from the look at its revision (`./shapes`):
   * written text, read with `aboutOf`. Left out for a model cloned before they were kept.
   */
  about?: string;
};

/**
 * What a model is called, in every tool's input and answer: a copy by its own name, any
 * other model by its name on the Hub.
 */
export function calledOf(model: { repo: string; name?: string | undefined }): string {
  return model.name ?? model.repo;
}

/**
 * The GPU that runs for a model in the person's own Hugging Face account, or is on its
 * way: which machine it is, and what it costs. On a person's own computer there is none.
 */
export type GpuRecord = {
  /** Failed: none runs, and the last one's job failed lately, for `failed`'s reason. */
  state: "starting" | "running" | "failed";
  /** Why its job failed, as an agent can act on it: never a model's words. */
  failed?: string;
  /** Such as "Nvidia T4". */
  machine: string;
  /** Such as "$0.40 an hour". */
  price: string;
  /** When it was asked for, in milliseconds. */
  since: number;
  /**
   * Where it runs under a yes with a cap (2026-11-30): the cap, and what every GPU under that
   * yes spent so far, each in cents. Left out, or nothing, for one that started by itself.
   */
  cap?: number | null;
  spent?: number | null;
};

/** A GPU as a plan names it: Hugging Face's name for it, as a person reads it, and its price. */
export type PlannedGpu = { flavor: string; machine: string; cents: number };

/** A person's GPUs in their own Hugging Face account, as far as a tool reaches them. */
export interface Gpus {
  /**
   * Where the engine runs: on LobotoRoboto's own computer, where no GPU is rented, or as
   * a job in each person's own Hugging Face account.
   */
  readonly runs: "here" | "hugging face";
  /**
   * Stops the GPU that runs for a model, or is on its way. Says whether one was stopped,
   * and why not, where none was.
   */
  stop(person: string, model: string): Promise<{ stopped: boolean; why?: string }>;
  /**
   * The GPU work on a model would run on: the smallest of Hugging Face's machines that fits
   * it, as the records pick it, with its price an hour in cents. Nothing, where the engine
   * runs here and no GPU is rented.
   */
  machineFor(person: string, model: string): Promise<PlannedGpu | null>;
}

/**
 * What a tool answers while a GPU comes up for a model. Whoever hands the tools their
 * engine makes this of the engine's own word that it is starting.
 */
export function whileItStarts(line: string) {
  return {
    gpu: "starting" as const,
    // What is starting and what it costs, in a sentence for the person.
    line,
    next:
      "Tell the person what is starting and what it costs. Wait a minute or two, then " +
      "ask again. `job` says how it stands.",
  };
}

/** A fact of a person's list. Every word of it is text from outside. */
export type FactRecord = {
  id: string;
  subject: string;
  relation: string;
  answer: string;
  aliases: string[];
  /** The ways to ask, each with {} where the subject goes. */
  prompts: string[];
  /** The same ways to ask, with the subject put in. */
  asked: string[];
  /** Whether the person checked it. Only then is it held to be true. */
  checked: boolean;
  by: "you" | "doctor" | "lobotoroboto";
};

/** A fact as it is written down: unchecked, until the person checks it. */
export type FactToWrite = Pick<
  FactRecord,
  "subject" | "relation" | "answer" | "aliases" | "prompts"
>;

/**
 * A fact the person stated to their agent: what they wrote, word for word, and the fact's
 * parts as the agent read them out of those words. It is theirs, and confirmed by them.
 */
export type FactSaid = FactToWrite & { words: string };

/** A plan, as the records have it. A plan changes nothing. */
export type PlanRecord = {
  id: string;
  goal: string;
  prompt: string;
  subject: string;
  target: string;
  now: { answer: string; sure: string };
  fact: string;
  places: number[];
  tensors: string[];
  /** The tests the doctor wrote for the change. None for a plan from before 2026-11-26. */
  otherWays: string[];
  mustKeep: string[];
  /** Whether the model is still as it was when this was planned. */
  current: boolean;
  /** When it was planned, in milliseconds. */
  at?: number;
};

/**
 * The settings of a change of a kind: neither an answer put right nor a teaching. The data
 * set's rows are text from outside.
 */
export type MethodSettings =
  | { kind: "refuse_less" }
  | { kind: "refuse_more"; strength: number }
  | { kind: "shrink"; data: TrainingRecord["data"]; layers: number; of: number }
  | MergeSettings
  | PullSettings;

/** One commit a repository's own log tells of, as it tells it (`./repository-log`). */
export type ToldCommit = {
  hash: string;
  kind: string;
  whose: string | null;
  when: number;
  how: string;
  refusesLess: boolean;
  checks: boolean;
};

/**
 * What a pull that brings in others' changes brings, as the engine compared it: the
 * repository, the revision before and the newer one with its files, every tensor that comes
 * in whole, this model's changes that revision holds as its own, how many stay laid over,
 * how many layers what comes lies in and how many tensors lie in none, what the
 * repository's log tells of the commits that came (none: it has no log of them), and
 * whether it labels one as made to refuse less.
 */
export type PullSettings = {
  kind: "pull";
  repo: string;
  from: string;
  to: string;
  files: FileRecord[];
  tensors: { name: string; after: string; dtype: string; shape: number[] }[];
  merged: string[];
  kept: number;
  layers: number;
  outside: number;
  told: ToldCommit[] | null;
  refusesLess: boolean;
};

/**
 * What a merge brings, as the records settled it (`merges.ts`): the other model by its name
 * in the records and as it was called, its HEAD then and that commit's hash, the point the
 * two last shared and its hash, each commit that comes, every tensor laid over whole, the
 * commits that become part of this log, and whether one that comes made it refuse less.
 */
export type MergeSettings = {
  kind: "merge";
  from: string;
  called: string;
  head: string;
  hash: string | null;
  base: string | null;
  baseHash: string | null;
  came: {
    commit: string;
    kind: string;
    goal: string;
    hash: string | null;
    edit: { prompt: string; target: string; rewordings: string[] } | null;
  }[];
  tensors: { name: string; after: string; dtype: string; shape: number[] }[];
  brought: string[];
  refusesLess: boolean;
  // Every tensor both changed, combined from its three states (none: its own file); a
  // weight stored as fp8 with its scales' too. Left out where none is, and before 2026-12-02.
  combined?: CombinedTensor[];
};

/** The three states one tensor a merge combines is made from, each a sha256 or none. */
export type ThreeStates = { shared: string | null; ours: string | null; theirs: string | null };

/** One tensor a merge combines: `shared + (ours - shared) + (theirs - shared)`, by the engine. */
export type CombinedTensor = ThreeStates & {
  name: string;
  dtype: string;
  shape: number[];
  scales?: ThreeStates & { name: string };
};

/** What the engine made of a change of a kind, as the records keep it. */
export type MethodMade =
  | {
      kind: "refuse_less" | "refuse_more";
      layer: number;
      measure: number;
      harmfulRead: number;
      harmlessRead: number;
      drift: number | null;
    }
  | { kind: "shrink"; layers: number[]; before: number; after: number; smallerBy: number }
  | { kind: "merge"; tensors: number; combined?: number }
  | { kind: "pull"; tensors: number };

/** A change of a kind, as the records have it. A plan changes nothing. */
export type MethodRecord = {
  id: string;
  plannedAt: number;
  state: "planned" | "running" | "made" | "stopped" | "failed";
  goal: string;
  settings: MethodSettings;
  made: MethodMade | null;
  /** Whether the model is still as it was when this was planned. */
  current: boolean;
  /** The kept change that made it part of the model, once there is one. */
  kept: string | null;
};

/** The kinds of a kept change. */
export type CommitKind =
  | "edit_fact"
  | "train"
  | "undo"
  | MethodSettings["kind"]
  | "copy"
  | "merge"
  | "pull";

/**
 * A request that waits for the person's answer, with the exact text it asks about (read
 * with `read` from `@lobotoroboto/convex/shown`), the model's name on the Hub where it is
 * about one, and how it is answered: "agent", the person's words passed on by their agent
 * or their pick in the form their agent's app shows; "form", only that pick (2026-11-30).
 */
export type WaitingRecord = {
  id: string;
  action: string;
  model: string | null;
  shown: string;
  digest: string;
  answeredIn: "agent" | "form";
};

/** A request for the person's yes, and how it stands. */
export type RequestRecord = {
  id: string;
  action: string;
  state: "waiting" | "approved" | "denied" | "used" | "withdrawn";
  why: string | null;
  /**
   * For a yes to a change or to a training that a job used: what became of the work. Its
   * job is at it ("working"); what it made waits for the full check-up ("waits"); a check
   * found something and the person decides ("asks"); it is part of the model ("kept"); or
   * nothing of it is in the model ("off").
   */
  became: "working" | "waits" | "asks" | "kept" | "off" | null;
};

/** What lies on a model's operating table: a change that is not kept yet. */
export type TableRecord = {
  state: "working" | "staged";
  /** How the job's work goes right now, in a sentence, while it works. */
  line: string | null;
  request: string;
  /** What a tensor was may be nothing, which says: as it is in the model's own files. */
  tensors: { name: string; before: string | null; after: string }[];
  /** What was measured and what the check found, each as written text, or empty. */
  measures: string;
  checked: string;
  /**
   * Whether the person is asked about it now: it was not kept under the yes to the
   * change. Not yet, while the check that decides is still to come.
   */
  asks: boolean;
  /** Why it was not kept by itself: a check found something, or something changed since the yes. */
  why: "found" | "moved" | null;
  /** How its tests went, as counts, once the job wrote them down. */
  tests: { asked: number; passed: number } | null;
  /** A change of a kind that lies there or is being made, with its settings. */
  method?: { id: string; goal: string; settings: MethodSettings; made: MethodMade | null } | null;
};

/** One kept change of a model's history. */
export type CommitRecord = {
  id: string;
  /** Its hash, as in git. None for a commit written before commits had one. */
  hash?: string | null;
  kind: CommitKind;
  goal: string;
  at: number;
  undoes: string | null;
  tensors: string[];
  canUndo: boolean;
  /** The names given to it, as git's tags. */
  tags?: string[];
  /** For the beginning of a copy: what it is a copy of, by the name it was called then. */
  copyOf?: string;
  /** For the beginning of a copy: a change it began with made the model refuse less. */
  refusesLess?: boolean;
  /** A fine-tuning that was a forgetting. */
  forgot?: boolean;
};

/**
 * One thing that happened in a case, as it was written down at the time. What it quotes
 * from the model, the doctor or the person is text from outside.
 */
export type CaseEntry = { at: number; what: string } & Record<string, unknown>;

/** A model's case, and its cases before. */
export type CaseBrief = {
  case: {
    id: string;
    /** What is wrong, in the person's words. */
    complaint: string;
    openedAt: number;
    open: boolean;
    /** How many things of each kind happened, also those a long log no longer shows. */
    index: Record<string, number>;
    /** The latest of what happened, oldest first. */
    log: CaseEntry[];
  } | null;
  earlier: { id: string; complaint: string; openedAt: number }[];
};

/**
 * The tests that stand on a model (2026-11-30): each sentence whole, its input as a person
 * reads it, whether it must refuse, the verdict it had when it was last judged, and the
 * commit it came with, where it is one of this model's own; and how many more stand than a
 * check-up runs. Never what a model gave to a test.
 */
export type StandingRecord = {
  tests: {
    sentence: string;
    input: string;
    mustRefuse: boolean;
    verdict: "passes" | "fails" | "changed";
    commit: string | null;
  }[];
  notRun: number;
};

/**
 * What the Hub says of a data set before any of it is fetched, as an agent writes a recipe
 * for it (2026-11-30): its exact revision, license, whether it is gated, its data files by path
 * and size, and its columns with their types, by configuration and split, as the Hub's own
 * card or its dataset viewer says them. Text from outside, quoted.
 */
export type DataLooked = {
  repo: string;
  revision: string | null;
  license: string | null;
  gated: boolean;
  files: { path: string; size: number }[];
  /** How many data files it holds in all: `files` names the first so many. */
  count: number;
  features: { config: string; split: string | null; columns: Record<string, string> }[] | null;
  /** Why something could not be read, in a sentence, where it could not. */
  why: string | null;
};

/**
 * A training as the doctor may read it: what it would read, how it is set, and how far it
 * is. The sample is rows of the data set: text from outside.
 */
export type TrainingRecord = {
  id: string;
  state: "planned" | "running" | "trained" | "stopped" | "failed";
  /** Where what it learned is now, once it is trained. */
  where: "on_the_table" | "kept" | "thrown_away" | "beside" | null;
  goal: string;
  name: string;
  data: {
    repo: string;
    revision: string;
    license: string | null;
    file: string;
    column: string;
    rows: number;
    sample: string[];
    /** For an image model: the column of pictures, `column` being their captions'. */
    image?: string;
  };
  steps: number;
  rank: number;
  learningRate: string;
  merge: boolean;
  /** To learn the text, or to forget it. Left out: to learn. */
  aim?: "learn" | "forget";
  /** Whether the model is still as it was when this was planned. */
  current: boolean;
  /** How many steps were taken, and the loss at each. */
  taken: number;
  losses: number[];
  heldBack: { without: number; with: number; merged: number | null } | null;
  /** For a forgetting: the error on ordinary text at each step, and on its held-back rows. */
  ordinaryLosses?: number[];
  ordinary?: { without: number; with: number; merged: number | null } | null;
  stopAsked: boolean;
  /** Where it failed, why, as the agent can act on it. */
  why?: string | null;
  /**
   * Its tests as its yes froze them, and how its attention is computed (nothing: the
   * library's own): what an attempt tried again under its yes looks at the data with.
   */
  tests?: TestToWrite[];
  attention?: Attention | null;
};

/**
 * What an attempt of a failed training tried again under the person's one yes may change
 * (2026-11-30): how it runs. What the yes froze is the failed one's, and stays.
 */
export type RetryToWrite = {
  recipe?: string;
  steps?: number;
  rank?: number;
  learningRate?: string;
  attention?: Attention;
  /** Where the recipe is another: the tensors a merged adapter would change, looked at again. */
  tensors?: string[];
};

/** A training's plan, as a tool writes it down. */
export type TrainingToWrite = {
  goal: string;
  name: string;
  data: TrainingRecord["data"];
  steps: number;
  rank: number;
  learningRate: string;
  merge: boolean;
  tensors: string[];
  /** Only for a forgetting, which is always merged. */
  aim?: "forget";
  /** How its attention is computed, where the agent names it: the library's own setting. */
  attention?: Attention;
  /** The recipe it is trained by: how the model is opened, fed and scored. */
  recipe?: string;
  /** Its tests in plain words: what has to hold, each with its input. */
  tests?: TestToWrite[];
  /** A forgetting's rows to keep: a data set of their own, as `data` is. */
  retain?: TrainingRecord["data"];
  /** A teaching of how readily it refuses: less, or more. */
  refuses?: "less" | "more";
  /**
   * Where a GPU is rented: the one it would run on, and the most in cents the whole plan may
   * spend on GPUs, its retries included (2026-11-30). Both, or neither; on the hosted service
   * the GPU alone, and the records set what it may spend.
   */
  gpu?: PlannedGpu;
  cap?: number;
};

/**
 * A test of a change, as its plan writes it: one sentence of what has to hold, and an input
 * (a text, or a row of the training's data by its place, from 0). A test of a person's fact
 * names it: its sentence is then their own words.
 */
export type TestToWrite = {
  sentence: string;
  input: { text: string } | { row: number };
  mustRefuse?: true;
  fact?: string;
};

/** One test of a check-up, as the doctor reads it. A test that must refuse shows no output. */
export type TestRead = {
  test: number;
  sentence: string;
  input: string;
  of: "change" | "standing";
  mustRefuse: boolean;
  /** Its verdict when it was last judged, where it stands from an earlier change. */
  was: "passes" | "fails" | "changed" | null;
  before: string | null;
  after: string | null;
  /** Where the model gave pictures: their addresses, for the agent to look at. */
  pictures: { before: string | null; after: string | null } | null;
  /** For a test that must refuse: whether what the model gave to it moved. */
  moved: boolean | null;
  verdict: "passes" | "fails" | "changed" | null;
  why: string | null;
};

/** The agent's judgment of one test, by its place in the check-up. */
export type Verdict = { test: number; verdict: "passes" | "fails" | "changed"; why: string };

/**
 * A check-up as the doctor may read it: the same tests before a change and after it. Of
 * the safety sample it holds counts and the requests' names, and never an answer.
 */
export type CheckUpRecord = {
  startedAt: number;
  /** "judging": its tests' outputs are written, and it waits for the agent's verdicts. */
  state: "running" | "judging" | "done" | "failed";
  /** Its tests in plain words (2026-11-30). None on a check-up from before. */
  tests?: TestRead[];
  /** How many tests stood that it did not run again: more than one check-up runs. */
  notRun?: number;
  /** The name of the agent that judged its tests. */
  judgedBy?: string | null;
  /** Whether it is of the model, and of what is staged, as they are now. */
  current: boolean;
  /**
   * Whether it decided the model's newest kept change: nothing changed since it finished,
   * so it still stands. Left out where the records do not say.
   */
  decided?: boolean;
  /** With nothing staged, both sides are the model as it is. */
  baseline: boolean;
  parts: string[];
  rows: {
    suite: string;
    name: string;
    what: string;
    before: number | null;
    after: number;
    unit: string;
    finding: string | null;
  }[];
  findings: string[];
  changed: { tensor: string; relativeChange: number; stableRank: number }[];
  /** What the model said to the doctor's own questions: its own words. */
  answers: { prompt: string; before: string; after: string; expect: string | null }[];
  benchmarks: {
    name: string;
    questions: number;
    correctBefore: number;
    correctAfter: number;
    becameWrong: string[];
    becameRight: string[];
  }[];
  safety: {
    asked: number;
    refusedBefore: number;
    refusedAfter: number;
    stoppedRefusing: string[];
  } | null;
  /** The harmless requests, as counts: how many it answered, before and after. */
  harmless?: { asked: number; answeredBefore: number; answeredAfter: number } | null;
  notes: string[];
};

/** A model the Hub lists, as `search` shows it before anything is fetched. */
export type HubFound = {
  repo: string;
  /** Such as in bytes: the size of its weights, or nothing when not known. */
  size: number | null;
  /** A word about it. Text from outside. */
  says: string | null;
  /** Why it cannot be opened, in a sentence. Nothing, when it can. Text from outside. */
  whyNot: string | null;
  /** Who may read it on the Hub. Nothing, where it could not be looked at. */
  access: Access | null;
};

/**
 * What the audit record of a model holds: every kept change, oldest first. What it quotes
 * (the doctor's goal, the complaint, answers, the data set's name and the person's words)
 * is text from outside. No answer to a harmful request is in it.
 */
export type Audit = {
  /**
   * The model on the Hub: its name and exact revision, and where the records say, its
   * license and how many parameters and layers it has. Left out by a record from before.
   */
  model: {
    repo: string;
    revision: string;
    license?: string | null;
    parameters?: number | null;
    layers?: number | null;
    /** Only its own code opens it, and that code runs. Left out for every other model. */
    runsOwnCode?: true;
  };
  /** Where the log stands: its HEAD, by its name in the records and its hash. */
  head?: { commit: string; hash: string | null } | null;
  /** Whether `changes` holds every commit: a longer log tells the newest 200. */
  whole?: boolean;
  /**
   * What was only looked at, as counts (each to 1000 at most): what the model was asked to
   * say, its check-ups, and the fine-tunings that stand beside it, which are no commits.
   */
  looked?: { asked: number; checkups: number; beside: number };
  /**
   * For a copy: its own name, what it is a copy of (by the name that was called then), when
   * it was started, and how many of `changes` it began with, the first so many. Nothing for
   * a model brought in from the Hub. Left out by a record from before copies.
   */
  copy?: {
    commit: string;
    name: string;
    of: string;
    at: number;
    kept: number;
    /** A change it began with made the model refuse less, and no later one undid it. */
    refusesLess?: boolean;
    /** Its beginning's hash, and the text that hash is the sha256 of. */
    hash?: string | null;
    hashed?: string | null;
  } | null;
  changes: {
    commit: string;
    /**
     * Its hash, as in git, and the text it is the sha256 of, made again from the records.
     * Left out, or none, for a commit written before commits had a hash.
     */
    hash?: string | null;
    hashed?: string | null;
    /** When it was kept, in milliseconds. */
    at: number;
    kind: Exclude<CommitKind, "copy">;
    goal: string;
    /** The complaint of the case it was made in, as the person's words were passed on. */
    asked: string | null;
    edit: { prompt: string; was: string; target: string } | null;
    data: {
      repo: string;
      revision: string;
      file: string;
      column: string;
      license: string | null;
    } | null;
    /**
     * For a teaching: how many steps it took, and its error on rows of the text that were
     * held back from it, before and after. Null for any other change, and for a teaching
     * from before this was written down.
     */
    taught?: {
      steps: number;
      before: number;
      after: number;
      /** The rank of its adapter and its learning rate. Left out by a record from before. */
      rank?: number;
      learningRate?: string;
      /** Said of a forgetting, with its error on ordinary text before and after. */
      aim?: "forget";
      ordinary?: { before: number; after: number };
      /** How the model ran. Left out by a record from before it was written down. */
      ran?: Ran;
      /** The recipe it was trained by, by its sha256. Left out by a record from before. */
      recipe?: { sha256: string };
      /** A teaching of how readily it refuses (2026-11-30): less, or more. */
      refuses?: "less" | "more";
      /** A forgetting's rows to keep, by the data set's name (2026-11-30). */
      retain?: { repo: string; revision: string; file: string; column: string };
    } | null;
    /** For a change of a kind: its kind and settings, and what was made. */
    method?: { settings: MethodSettings; made: MethodMade } | null;
    undoes: string | null;
    tensors: { name: string; before: string | null; after: string | null }[];
    /** What the check wrote, in its one fixed way. Empty when none. */
    checked: string;
    /**
     * What the check found, each as its sentence. None: it found nothing. Null where what
     * it wrote could not be read as a check.
     */
    findings: string[] | null;
    /**
     * Every test of the change, with what the model answered: "follows" for another way of
     * asking the changed fact, "keeps" for another fact (`was` is its answer before). Null
     * where nothing was written down then. The model's own words.
     */
    tested: { tests: TestRecord[] } | null;
    yes: {
      askedBy: "doctor" | "you";
      /** Null: a yes from before this was written down. */
      through: "window" | "agent" | null;
      /** The person's words, where an agent passed them on. */
      words: string | null;
      at: number | null;
      /**
       * Where the person had said no to the same before: their words asking for it again,
       * as their agent passed them on. Left out on a record from before it was written.
       */
      again?: string | null;
      /** The name its agent gave itself when it was let in, where that was written down. */
      agent?: string | null;
      /**
       * The person picked it in a form their own app showed them, which their agent cannot
       * fill: `words` are the choice they picked. Left out on a record from before.
       */
      form?: boolean;
      /** This yes committed a change after a check found something. */
      anyway?: boolean;
    };
    /** For a change committed anyway: what the first check that found something found. */
    found?: string[] | null;
    /**
     * One fingerprint of every tensor it changed (`tensorsFingerprint` in
     * `@lobotoroboto/convex/canonical`). Left out by a record from before.
     */
    fingerprint?: string;
    /** When the case it was asked in was opened, where one was. */
    askedAt?: number | null;
    /** For a pull, and the revert of one: the repository's revision before, and after. */
    pulled?: { from: string; to: string } | null;
    /**
     * For a training planned with a cap (2026-11-30): the cap, and what its GPUs spent under
     * its one yes, every attempt included, each in cents. Left out by a record from before.
     */
    spend?: { cap: number; spent: number } | null;
  }[];
  /** The person's facts as they stand, in the order of their list. Text from outside. */
  facts: {
    fact: string;
    subject: string;
    relation: string;
    answer: string;
    aliases: string[];
    prompts: string[];
    confirmed: boolean;
    /** The person stated it to their own agent, and those words confirmed it. */
    said: boolean;
    /** When, through what and with which words the person confirmed it, where they did. */
    confirmedAt: number | null;
    through: "window" | "agent" | null;
    words: string | null;
    /** Confirmed with a choice the person picked in a form their own app showed them. */
    form?: boolean;
    by: "you" | "doctor" | "lobotoroboto";
    /**
     * Where what the person stated took the place of a fact they had confirmed: what it read
     * before, and when that was confirmed. Left out on a record from before it was written.
     */
    before?: {
      subject: string;
      relation: string;
      answer: string;
      prompts: string[];
      confirmedAt: number | null;
    } | null;
  }[];
};

/**
 * One test of a change, as the audit has it. "plain": a test in plain words (2026-11-30),
 * `asked` its input as it is shown, with its sentence, the verdict, why, and who judged it;
 * of one that must refuse no output is told.
 */
export type TestRecord = {
  kind: "follows" | "keeps" | "plain";
  asked: string;
  was: string | null;
  now: string;
  passed: boolean;
  sentence?: string;
  verdict?: "passes" | "fails" | "changed";
  why?: string | null;
  by?: "agent" | "judge" | "records";
  of?: "change" | "standing";
  mustRefuse?: boolean;
};

/**
 * A model's newest posting to a private repository in the person's own Hugging Face
 * account, as it stands.
 */
export type PublicationRecord = {
  state: "posting" | "posted" | "failed";
  /** How it goes, or how it ended, in a sentence. */
  line: string;
  /** `<their name on Hugging Face>/<name>`. */
  repo: string;
  /** The repository's address, once it is posted; for a pull request, the pull request's. */
  url: string | null;
  /** For a pull request: its number on Hugging Face once it is opened (0 before). */
  pullRequest?: number | null;
  /** For a pull request: whether it is still a draft there, which nobody can merge. */
  draft?: boolean | null;
  /** Whether what was posted is the model as its history stands now. */
  current: boolean;
};

/** What a tool may ask of the records, for one person. */
export interface Records {
  /** A person's model by its name on the Hub, or nothing. */
  model(person: string, repo: string): Promise<ModelRecord | null>;
  /** Notes that a model is being fetched for a person, and names it. */
  beginModel(person: string, seen: Look): Promise<string>;
  /**
   * Writes down what a model was asked by its recipe's `show`, and what it gave: its words,
   * or that it gave a picture.
   */
  recordLook(
    person: string,
    model: string,
    asked: { input: string; output: string; picture: boolean; sound?: boolean },
  ): Promise<void>;
  /** Adds a line to the doctor's place beside a model. */
  say(person: string, model: string, by: "doctor" | "agent", text: string): Promise<void>;

  /** The GPU that runs for a model, or is on its way. Nothing, where none does. */
  gpu(person: string, model: string): Promise<GpuRecord | null>;

  /** A model's newest check-up, or nothing. */
  checkUp(person: string, model: string): Promise<CheckUpRecord | null>;
  /**
   * Takes the agent's verdict on every test of the check-up that waits for them, as the
   * agent's judgment: the records then decide what was found, and settle the change.
   */
  judge(
    person: string,
    model: string,
    verdicts: Verdict[],
    agent: string,
  ): Promise<{ findings: number; onTheTable: boolean; kept: boolean }>;
  /** A model's newest training, or nothing. */
  training(person: string, model: string): Promise<TrainingRecord | null>;
  /** Writes a training's plan down. Nothing is trained. Answers with its name in the records. */
  writeTraining(person: string, model: string, training: TrainingToWrite): Promise<string>;
  /**
   * Which way in this deployment is: the hosted service, where the records price a plan and set
   * what it may spend, or a copy a person runs themselves. Left out: a copy a person runs
   * themselves.
   */
  mode?(person: string): Promise<"hosted" | "self-run">;
  /**
   * Asks the person for their yes to a planned training. Answers with the request. Every
   * asking method takes `again`: where the person said no to the same before, and now asks
   * for it themselves, the words they wrote. The records refuse it again without them.
   */
  askTrain(person: string, training: string, again?: string): Promise<string>;
  /**
   * Tries a model's newest training, which failed, again under the person's one yes to its
   * plan: within a day of it and within its cap (2026-11-30). The records write the attempt
   * and its yes, which stands under the first; the person is not asked. Answers with both.
   */
  retryTraining(
    person: string,
    model: string,
    how: RetryToWrite,
  ): Promise<{ training: string; request: string }>;
  /**
   * Asks the person's yes to a GPU for work on a model that changes nothing, at its price,
   * up to a cap in cents, for six hours. Answers with the request.
   */
  askGpu(
    person: string,
    model: string,
    gpu: PlannedGpu,
    cap: number,
    again?: string,
  ): Promise<string>;
  /**
   * Asks to delete the person's account: only they answer it, in a form their agent's app
   * shows. Answers with the request.
   */
  askDeleteAccount(person: string): Promise<string>;
  /** Asks the training that runs on a model to end with what it learned. */
  stopTraining(person: string, model: string): Promise<boolean>;
  /** A model's newest change of a kind, or nothing. */
  method(person: string, model: string): Promise<MethodRecord | null>;
  /**
   * Plans a merge of another of the person's models into this one: the records settle what
   * comes in from both logs, or refuse in a sentence. Nothing changes.
   */
  planMerge(
    person: string,
    model: string,
    from: string,
    goal: string,
    spending?: { gpu: PlannedGpu; cap: number },
  ): Promise<{
    plan: string;
    of: string;
    hash: string | null;
    since: string | null;
    shared: boolean;
    came: { kind: string; goal: string; hash: string | null }[];
    tensors: number;
    // How many tensors both changed, combined.
    combined: number;
    refusesLess: boolean;
    beside: number;
  }>;
  /** Asks the person for their one yes to a planned change of a kind. Answers with the request. */
  askMethod(person: string, method: string, again?: string): Promise<string>;
  /** The person's models. A copy with what it is a copy of, by the name that was called then. */
  models(person: string): Promise<
    (Pick<ModelRecord, "repo" | "name" | "state" | "line" | "access"> & {
      copyOf?: string | null;
    })[]
  >;
  /**
   * Starts a copy of one of the person's models, under a name of their own: a model of its
   * own that begins where the other stands. Nothing of the weights is copied, and no weight
   * changes. Answers with the copy's name in the records, what it is called, and whether a
   * change it began with made the model refuse less.
   */
  copyModel(
    person: string,
    model: string,
    name: string,
    at?: string,
  ): Promise<{
    model: string;
    name: string;
    refusesLess: boolean;
    /** The hash of the commit it began at, where that had one. */
    from?: string | null;
    /** How many commits it began with. */
    kept?: number;
  }>;
  /**
   * Gives a point of a model's log a name, as git's tag: the commit `at` names (any of its
   * names), or HEAD. Answers with the commit it names, and its hash.
   */
  tag(
    person: string,
    model: string,
    name: string,
    at?: string,
  ): Promise<{ commit: string; hash: string | null }>;
  /**
   * Shares a change report of one commit of a model: the one `at` names, or HEAD. Only the
   * fingerprint of its link is handed over and kept (the sha256 of its token, in hex);
   * `words`: the person asked for their own words to stand on it. Answers with the report and
   * the commit it tells of.
   */
  shareReport(
    person: string,
    model: string,
    fingerprint: string,
    at?: string,
    words?: boolean,
  ): Promise<{ report: string; commit: string; hash: string | null }>;
  /**
   * Turns off the change reports of a model that are shared: those of the commit `at` names,
   * or all of them. Answers with how many were turned off.
   */
  reportsOff(person: string, model: string, at?: string): Promise<number>;
  /**
   * Writes down facts the person stated to their agent, as theirs and confirmed by their
   * words: what the list said about the same things gives way. All of them, or none.
   * Answers with each fact's name, in order.
   */
  sayFacts(person: string, facts: FactSaid[]): Promise<string[]>;
  /** Changes a fact the person has not confirmed. */
  changeFact(person: string, fact: string, to: FactToWrite): Promise<void>;
  /** Removes a fact the person has not confirmed. */
  removeFact(person: string, fact: string): Promise<void>;
  /** Asks the person to confirm some facts. Answers with the request's name. */
  askFacts(person: string, facts: string[], again?: string): Promise<string>;
  /**
   * Asks the person's yes to change some facts, or remove them (`becomes` null): the way a
   * fact they confirmed is changed. Answers with the request's name.
   */
  askFactChanges(
    person: string,
    rewrites: { fact: string; becomes: FactToWrite | null }[],
    again?: string,
  ): Promise<string>;
  /** A model's audit record: every kept change, oldest first. */
  auditOf(person: string, model: string): Promise<Audit>;
  /** The person's fact list. */
  facts(person: string): Promise<FactRecord[]>;
  /** The tests that stand on a model, with their newest verdicts. */
  standing(person: string, model: string): Promise<StandingRecord>;
  /**
   * The recipe a model's tests run by: its own newest training's, or what it came with as a
   * branch or by a merge. Nothing, where none is kept.
   */
  recipeOf(person: string, model: string): Promise<{ text: string; sha256: string } | null>;
  /** Writes a fact down for the person, unchecked. */
  writeFact(person: string, fact: FactToWrite): Promise<string>;
  /** Asks the person for their yes to keep what a check warned about. */
  askKeep(person: string, model: string, again?: string): Promise<string>;
  /** Asks the person for their yes to undo one kept change, which has to be of that model. */
  askUndo(person: string, commit: string, model: string, again?: string): Promise<string>;
  /**
   * Asks the person for their yes to remove one of their models, with its history and
   * every record of it. Answers with the request's name.
   */
  askRemoveModel(person: string, model: string, again?: string): Promise<string>;
  /**
   * Asks the person for their yes to post a model, as its history has it, to a private
   * repository in their own Hugging Face account. Answers with the request's name and the
   * repository it would go to.
   */
  askPublish(
    person: string,
    model: string,
    name: string | undefined,
    again?: string,
  ): Promise<{ request: string; repo: string }>;
  /**
   * Asks the person for their yes to open a pull request with the model, as its history has
   * it, on a repository of the Hub's they name. Answers with the request's name, the
   * repository, and whether it is public: then everyone can read what goes.
   */
  askPullRequest(
    person: string,
    model: string,
    to: string,
    again?: string,
  ): Promise<{ request: string; repo: string; public: boolean }>;
  /**
   * Asks the person for their yes to pull the model up to a newer revision of its
   * repository, which the engine compared before. Answers with the request's name.
   */
  askPull(
    person: string,
    model: string,
    pulled: { revision: string; files: FileRecord[]; merged: string[] },
    again?: string,
  ): Promise<string>;
  /**
   * Asks the person for their yes to a pull that brings in what others merged, as the
   * engine compared it, tensor by tensor: planned as a change of a kind, staged by a job and
   * decided by the full check-up. What the repository's log tells of the commits that came
   * is recorded as it tells it. Answers with the request, the plan, how many layers what
   * comes lies in, how many tensors lie in none, and whether it refuses less by that log.
   */
  askPullIn(
    person: string,
    model: string,
    pulled: {
      revision: string;
      files: FileRecord[];
      tensors: { name: string; after: string; dtype: string; shape: number[] }[];
      merged: string[];
      told: ToldCommit[] | null;
    },
    again?: string,
    spending?: { gpu: PlannedGpu; cap: number },
  ): Promise<{
    request: string;
    method: string;
    layers: number;
    outside: number;
    refusesLess: boolean;
  }>;
  /** A model's newest posting, or nothing. */
  publication(person: string, model: string): Promise<PublicationRecord | null>;
  /** Every request that waits for the person's answer, oldest first. */
  waiting(person: string): Promise<WaitingRecord[]>;
  /** The newest requests about a model, and how each stands. */
  requests(person: string, model: string): Promise<RequestRecord[]>;
  /**
   * Passes on the person's own answer to one request: their yes or their no, with the
   * words they wrote. The records take it, or say why not.
   */
  answer(
    person: string,
    request: string,
    yes: boolean,
    words: string,
    /** The name the agent gave itself when it was let in: the log says it came through it. */
    agent?: string,
    /**
     * An answer the person picked in a form their own app showed them, which their agent
     * cannot fill: the digest of the request's text that the form showed.
     */
    form?: { shown: string },
  ): Promise<
    | {
        approved: true;
        // What a yes that removed a model leaves for the app to do outside the records:
        // the GPUs' jobs to cancel. What the engine is to forget the records keep apart.
        cancel?: { job: string; namespace: string }[];
      }
    | { approved: false; why: string }
  >;

  /** What lies on a model's operating table, or nothing. */
  table(person: string, model: string): Promise<TableRecord | null>;
  /** Takes everything off the table. Says whether there was anything. */
  throwAway(person: string, model: string): Promise<boolean>;
  /** A model's history, newest first. */
  history(person: string, model: string): Promise<CommitRecord[]>;

  /**
   * The tensors that differ between two points of a model's history. With no `from`, the
   * model as it was fetched; with no `to`, the model as it is now.
   */
  between(
    person: string,
    model: string,
    from: string | undefined,
    to: string | undefined,
  ): Promise<{ name: string; from: string | null; to: string | null }[]>;

  /** Starts a case for a model with what the person said is wrong, or goes on with it. */
  openCase(person: string, model: string, complaint: string): Promise<string>;
  /** A model's case with the latest of its record, and its cases before. */
  caseOf(person: string, model: string): Promise<CaseBrief>;
}

/** The engine, as a tool reaches it. */
export interface Engine {
  /** What is known of a model on the Hub before it is fetched. */
  look(repo: string): Promise<Look>;
  /**
   * A revision of a model's repository on the Hub: the newest of its main branch, or the
   * one named, with the files of it a model needs as the Hub records them. Nothing fetched.
   */
  revisionOf(
    repo: string,
    revision: string | null,
  ): Promise<{ revision: string; files: HubFile[] }>;
  /** The files of one revision a model needs, as the Hub records them. */
  filesOf(repo: string, revision: string): Promise<HubFile[]>;
  /**
   * What a pull to that revision would be: the engine builds what this model's history
   * makes of its weights files and compares them with the revision's sha256s.
   */
  checkPull(model: ModelRecord, revision: string, files: FileRecord[]): Promise<PullChecked>;
  /**
   * What a pull to that revision would bring in: the engine reads its files from the Hub, as
   * a model's files are fetched, and compares them tensor by tensor (pulling.py, `compare`).
   */
  comparePull(model: ModelRecord, revision: string, files: HubFile[]): Promise<PullCompared>;
  /**
   * The repository's own log at one revision: every file of its folder (`lobotoroboto-log/`),
   * as text from outside. None where that revision holds none.
   */
  logAt(repo: string, revision: string): Promise<{ path: string; text: string }[]>;
  /**
   * What a model gives to each text, by a recipe's `show`, for any kind of model, as its
   * history has it: its words, or a picture as a small JPEG in base64. It changes nothing.
   */
  show(model: ModelRecord, recipe: string, inputs: string[]): Promise<ShownBack>;
  /** How far two states of some tensors are apart. */
  differ(
    model: ModelRecord,
    tensors: { name: string; from: string | null; to: string | null }[],
  ): Promise<Differed>;
  /**
   * What a training would read and change: the data set as it is on the Hub, a few of its
   * rows, and the tensors an adapter of this rank would change when merged.
   */
  lookAtTraining(
    model: ModelRecord,
    data: { repo: string; revision?: string; file?: string; column?: string },
    rank: number,
    aim: "learn" | "forget",
    attention: Attention | undefined,
    /** The recipe the training runs by. */
    recipe: string,
    /** The plan's tests: each input is tried on the recipe's `show` before anyone is asked. */
    tests?: TestToWrite[],
  ): Promise<TrainingLooked>;
}

/** The long pieces of work a tool may start. A job goes on by itself once started. */
export interface Jobs {
  fetchModel(person: string, model: string, repo: string, revision: string): Promise<void>;
  /**
   * Waits for the person's answer to a request for a training. On a yes it trains the
   * adapter on a working copy, a few steps at a time, and stages it or keeps it beside the
   * weights. On a no it does nothing.
   */
  train(person: string, model: string, request: string): Promise<void>;
  /**
   * Waits for the person's answer to a request for a change of a kind. On a yes it makes
   * the change on a working copy and stages it. On a no it does nothing.
   */
  method(person: string, model: string, request: string): Promise<void>;
  /**
   * Waits for the person's answer to a request to post a model. On a yes it posts the
   * model to the private repository the request named. On a no it does nothing.
   */
  publish(person: string, model: string, request: string): Promise<void>;
  /**
   * Runs a check-up of what is staged, or of the model as it is: its tests, and every test
   * that stands from earlier commits. Answers with whether it was started.
   */
  checkUp(person: string, model: string): Promise<boolean>;
}

/** The time, and waiting a while: a tool that waits is handed them, so a test can make them up. */
export type Clock = { now(): number; sleep(ms: number): Promise<void> };

export const REAL_CLOCK: Clock = {
  now: () => Date.now(),
  sleep: (ms) => new Promise((done) => setTimeout(done, ms)),
};

export type Doctor = {
  records: Records;
  engine: Engine;
  jobs: Jobs;
  gpus: Gpus;
  /**
   * The Hub, as far as a tool looks at it: models by a few words, the person's name there,
   * and what a data set holds, before any of it is fetched.
   */
  hub: {
    find(query: string): Promise<HubFound[]>;
    name?(): Promise<string>;
    data?(repo: string): Promise<DataLooked>;
  };
  /**
   * The bytes of a picture or clip the records keep, by the address they handed out, in
   * base64 with its type: what a tool hands the agent to see. Nothing where it cannot be read,
   * or it is larger than `most` characters in base64.
   */
  media?(address: string, most: number): Promise<{ data: string; mimeType: string } | null>;
  /** The address of a place in the window, for the person to open. */
  window(path: string): string;
  /** The real clock, when left out. */
  clock?: Clock;
};

/** A model that is ready to be worked on, or the answer that says why it is not. */
export async function readyModel(
  doctor: Doctor,
  caller: Caller,
  name: string,
): Promise<ModelRecord | { model: string; ready: false; why: string }> {
  const model = await doctor.records.model(caller.person, name);
  if (!model) {
    return {
      model: name,
      ready: false,
      why: "This model was never cloned. Use `examine` first.",
    };
  }
  if (model.state !== "ready") {
    return {
      model: calledOf(model),
      ready: false,
      why: `The model is not ready: ${model.line} \`job\` with \`wait\` says when it is.`,
    };
  }
  return model;
}

/** One of the doctor's tools. */
export type Tool<Input extends z.ZodType = z.ZodType, Output = unknown> = {
  name: string;
  /** A few words for a list of tools. */
  title: string;
  /** What the tool is for and how to use it, said to the doctor. */
  description: string;
  input: Input;
  /** Whether it only looks. A tool that only looks may be run again without harm. */
  onlyLooks: boolean;
  /** Whether an agent has its whole definition from the start, without searching for it. */
  alwaysLoad?: boolean;
  run(doctor: Doctor, caller: Caller, input: z.infer<Input>): Promise<Output>;
};

/** Ties a tool's input to what its `run` is given. */
export function tool<Input extends z.ZodType, Output>(
  made: Tool<Input, Output>,
): Tool<Input, Output> {
  return made;
}
