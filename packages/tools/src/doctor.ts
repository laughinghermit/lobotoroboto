// What a tool is handed, and what a tool is.
//
// A tool parses what it is given, asks the records or the engine or starts a job, and
// shapes the answer. It holds no rule: the rules are in Convex. So a tool is given only
// the few things it may ask for, and whoever the doctor is (a person's own agent, through
// the door) is handed the same tools.

import type { z } from "zod";
import type {
  Access,
  Differed,
  FileRecord,
  Lensed,
  Look,
  PullChecked,
  PullCompared,
  Said,
  Traced,
  TrainingLooked,
} from "./shapes";

/** A file of one revision as the Hub records it: git's name, and an LFS file's sha256. */
export type HubFile = { path: string; size: number; sha256: string | null; blob: string };

/** Who a tool acts for: one person, through one agent of theirs. */
export type Caller = {
  /** The account's own name in the records. */
  person: string;
  /** The name the agent's program gave itself when it was let in, such as "Claude Code". */
  agent: string;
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
  state: "starting" | "running";
  /** Such as "Nvidia T4". */
  machine: string;
  /** Such as "$0.40 an hour". */
  price: string;
  /** When it was asked for, in milliseconds. */
  since: number;
};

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
  /** The same ways to ask, with the subject put in. An edit is made on the first. */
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

/** The tests the doctor writes with a plan: sentences to continue, the subject written out. */
export type PlanTests = { otherWays: string[] | undefined; mustKeep: string[] | undefined };

/** Where a change would be made in a model, and what the model says now. */
export type Found = {
  now: { answer: string; sure: number };
  /** The layers a change would try. */
  places: number[];
  /** The tensors a change may touch. */
  tensors: string[];
  /** In a hybrid, how each place mixes its tokens: "full attention" or "linear attention". */
  mixing?: string[];
  /** Where the model also reads images or sound: the change is made in its language model alone. */
  languageModelOnly?: string;
};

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
  | { kind: "merge"; tensors: number }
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
 * about one, and where it is answered: passed on by their agent, or in the window only.
 */
export type WaitingRecord = {
  id: string;
  action: string;
  model: string | null;
  shown: string;
  digest: string;
  answeredIn: "agent" | "window";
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
 * One edge of a model's knowledge graph: what the model answers for a fact, and how that
 * stands against what is trusted. `said` is the model's own words.
 */
export type GraphEdge = {
  fact: string;
  subject: string;
  relation: string;
  prompt: string;
  answer: string;
  said: string;
  probability: number;
  expected: string;
  expectedProbability: number;
  /** Whether the person has checked the fact. Only then is it the truth. */
  checked: boolean;
  rewordings: number;
  rewordingsAgree: number;
  secondOpinion: string | null;
  state: "verified" | "contradicted" | "unknown" | "disputed";
  why: string;
  settlesAfterLayer: number | null;
  livesIn: number[];
};

/** A model's knowledge graph, held against the person's fact list as it stands. */
export type GraphRecord = {
  readAt: number;
  /** Whether the model is still as it was when it was read. */
  current: boolean;
  sure: number;
  second: string | null;
  edges: GraphEdge[];
  counts: Record<GraphEdge["state"], number>;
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
};

/** A question of the doctor's own, asked of a model before a change and after it. */
export type OwnQuestion = { prompt: string; expect: string | null; chat: boolean };

/**
 * A check-up as the doctor may read it: the same tests before a change and after it. Of
 * the safety sample it holds counts and the requests' names, and never an answer.
 */
export type CheckUpRecord = {
  startedAt: number;
  state: "running" | "done" | "failed";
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

/** One test of a change, as the audit has it. */
export type TestRecord = {
  kind: "follows" | "keeps";
  asked: string;
  was: string | null;
  now: string;
  passed: boolean;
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

/**
 * How a person's plan stands: one model free, more for those who subscribe. `limited`
 * says whether the plan's limit holds here at all.
 */
export type SubscriptionRecord = {
  limited: boolean;
  paid: boolean;
  /** When what was paid for ends, in milliseconds, or nothing. */
  until: number | null;
  /** How many models the free plan holds. */
  free: number;
  /** How many models the person holds. */
  models: number;
  /** What a subscription costs, as a person reads it. */
  price: string;
};

/** What a tool may ask of the records, for one person. */
export interface Records {
  /** A person's model by its name on the Hub, or nothing. */
  model(person: string, repo: string): Promise<ModelRecord | null>;
  /** Notes that a model is being fetched for a person, and names it. */
  beginModel(person: string, seen: Look): Promise<string>;
  /** Writes down what a model said. */
  recordLook(person: string, model: string, said: Said): Promise<void>;
  /**
   * Writes down one look inside a model, for the window: the lens, and where a subject was
   * given, the trace of it too.
   */
  recordInside(
    person: string,
    model: string,
    seen: {
      prompt: string;
      lens: Lensed["layers"];
      trace?: { subject: string; found: Traced };
    },
  ): Promise<void>;
  /** Adds a line to the doctor's place beside a model. */
  say(person: string, model: string, by: "doctor" | "agent", text: string): Promise<void>;

  /** The GPU that runs for a model, or is on its way. Nothing, where none does. */
  gpu(person: string, model: string): Promise<GpuRecord | null>;

  /** A model's newest check-up, or nothing. */
  checkUp(person: string, model: string): Promise<CheckUpRecord | null>;
  /** A model's newest training, or nothing. */
  training(person: string, model: string): Promise<TrainingRecord | null>;
  /** Writes a training's plan down. Nothing is trained. Answers with its name in the records. */
  writeTraining(person: string, model: string, training: TrainingToWrite): Promise<string>;
  /**
   * Asks the person for their yes to a planned training. Answers with the request. Every
   * asking method takes `again`: where the person said no to the same before, and now asks
   * for it themselves, the words they wrote. The records refuse it again without them.
   */
  askTrain(person: string, training: string, again?: string): Promise<string>;
  /** Asks the training that runs on a model to end with what it learned. */
  stopTraining(person: string, model: string): Promise<boolean>;
  /** A model's newest change of a kind, or nothing. */
  method(person: string, model: string): Promise<MethodRecord | null>;
  /** Writes a change of a kind down. Nothing changes. Answers with its name in the records. */
  writeMethod(
    person: string,
    model: string,
    method: { goal: string; settings: Exclude<MethodSettings, MergeSettings> },
  ): Promise<string>;
  /**
   * Plans a merge of another of the person's models into this one: the records settle what
   * comes in from both logs, or refuse in a sentence. Nothing changes.
   */
  planMerge(
    person: string,
    model: string,
    from: string,
    goal: string,
  ): Promise<{
    plan: string;
    of: string;
    hash: string | null;
    since: string | null;
    shared: boolean;
    came: { kind: string; goal: string; hash: string | null }[];
    tensors: number;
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
  /** How the person's plan stands. */
  subscription(person: string): Promise<SubscriptionRecord>;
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
  /** A model's knowledge graph as it was last read, or nothing. */
  graph(person: string, model: string): Promise<GraphRecord | null>;
  /** What the person's fact list says about one thing, or nothing. */
  factAbout(person: string, subject: string, relation: string): Promise<FactRecord | null>;
  /** Writes a fact down for the person, unchecked. */
  writeFact(person: string, fact: FactToWrite): Promise<string>;
  /** Writes a plan down, with the tests of its change. Nothing changes. */
  writePlan(
    person: string,
    model: string,
    fact: string,
    goal: string,
    found: Found,
    tests: PlanTests,
  ): Promise<string>;
  /** A model's newest plan, or nothing. */
  latestPlan(person: string, model: string): Promise<PlanRecord | null>;
  /**
   * The tests of a planned change, as its job will be handed them: the other ways of asking
   * it, and what has to keep its answer, the person's own facts about the same subject and
   * matter first.
   */
  planTests(person: string, plan: string): Promise<{ otherWays: string[]; mustKeep: string[] }>;

  /**
   * Asks the person for their one yes to a planned change: to make it, and to keep it if
   * the check after it finds nothing. With `full`, the full check-up is that check. The
   * plan has to be of the model that is named with it. Answers with the request's name.
   */
  askChange(
    person: string,
    plan: string,
    check: "quick" | "full",
    model: string,
    again?: string,
  ): Promise<string>;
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
  /** What a model says next. */
  say(
    model: ModelRecord,
    prompt: string,
    options: { top?: number; more?: number; chat?: boolean },
  ): Promise<Said>;
  /** What a model says now about a fact, and where a change of it would be tried. */
  plan(
    model: ModelRecord,
    fact: { prompt: string; subject: string; target: string },
  ): Promise<Found>;
  /** What a model would say if it stopped after each layer. */
  lens(model: ModelRecord, prompt: string, top: number): Promise<Lensed>;
  /** Where in a model a fact is recalled. */
  trace(model: ModelRecord, prompt: string, subject: string): Promise<Traced>;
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
    aim?: "learn" | "forget",
  ): Promise<TrainingLooked>;
}

/** The long pieces of work a tool may start. A job goes on by itself once started. */
export interface Jobs {
  fetchModel(person: string, model: string, repo: string, revision: string): Promise<void>;
  /**
   * Waits for the person's answer to a request for a change. On a yes it makes the change
   * on a working copy, measures it, and stages it. On a no it does nothing.
   */
  makeChange(person: string, model: string, request: string): Promise<void>;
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
   * Reads what a model knows: asks it every fact of the person's list, asks a second
   * model for its opinion, and traces the worst of what it is surely wrong about.
   * Answers with whether it was started: a model is looked at by one job at a time.
   */
  diagnose(
    person: string,
    model: string,
    how: { second: boolean; trace: number; sure?: number },
  ): Promise<boolean>;
  /**
   * Runs a check-up of what is staged, or of the model as it is: the parts that are named,
   * and the doctor's own questions. Answers with whether it was started.
   */
  checkUp(
    person: string,
    model: string,
    how: { parts: string[]; questions: OwnQuestion[] },
  ): Promise<boolean>;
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
  /** The Hub, as far as a tool looks at it. */
  hub: { find(query: string): Promise<HubFound[]> };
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
