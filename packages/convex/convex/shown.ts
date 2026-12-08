// Reading a request: what the window does with the exact text a person says yes to.
//
// The window draws a request from this text and from nothing else, and it makes the digest
// itself. If the digest it is handed is not the digest of the text, it offers no yes:
// what is shown has to be what the yes is for (docs/spec.md, "Consent").
//
// The text is written in yes.ts. This file is the other end, and it runs in the browser.

import { digestOf } from "./canonical";

// One yes for one change (docs/spec.md, "Consent"). The yes to a change, or to a training,
// says when what it allows is kept under it. These are its words, and they are part of
// what the yes is for. yes.ts writes them, and the window knows no others: a request
// that says anything else here is not shown as a question at all.
export const KEPT_IF_QUICK = "if the check after it finds nothing";
export const KEPT_IF_FULL = "if the full check-up after it finds nothing";
export const KEPT_BESIDE = "beside the model, which stays as it is";
/**
 * What the full check-up of a merged training asks besides: the edits kept before it. Part
 * of what the yes is for: yes.ts writes it, and a request that says anything else there is
 * not shown as a question.
 */
export const EARLIER_ASKED =
  "The edits of facts committed in this model before it are asked again with what it learned laid over: one that no longer holds is a finding, and then it is not committed by itself.";
// A change made to refuse less is never kept by itself, whatever the check after it finds:
// only the person keeps it, by their own answer in the form their agent's app shows, after
// reading in the window what it gave to its tests that must refuse (yes.ts, `verdictOf`;
// the owner's word, 2026-11-30).
export const KEPT_BY_THE_PERSON =
  "never by itself: after the check, only you commit it, in a form your agent's app shows";

/** A GPU up to this price starts by itself, in cents an hour. Above it, only under a cap. */
export const BY_ITSELF_UP_TO = 100;

/** A price an hour as a person reads it, from cents: "$0.40 an hour". */
export function priceOf(cents: number): string {
  return `$${(cents / 100).toFixed(2)} an hour`;
}

/** An amount as a person reads it, from cents: "$5.00". */
export function dollarsOf(cents: number): string {
  return `$${(cents / 100).toFixed(2)}`;
}

/**
 * What the one yes to a plan with a cap allows (2026-11-30): part of what the yes is for, in
 * the same way. yes.ts writes it beside the GPU and the cap, and a request that says
 * anything else there is not shown as a question.
 */
export const WITHIN_THE_CAP =
  "This one yes allows that GPU, at whatever price Hugging Face asks for it then, and every retry of this training under it, within the cap. Nothing more is started under it once the cap is spent.";

/**
 * What a training's cap keeps for the check-up after it (2026-11-30), in cents: a fifth of the
 * cap, and at least ten minutes of its GPU. The training stops taking steps before it spends
 * this, so that its tests can still run under the same yes.
 */
export function reserveOf(cap: number, cents: number): number {
  return Math.max(Math.ceil(cap / 5), Math.ceil((cents * 10) / 60));
}

/** The least of a cap that leaves five minutes of training beside its reserve, in cents. */
export function leastCapOf(cents: number): number {
  const training = Math.ceil((cents * 5) / 60);
  let cap = training;
  while (cap - reserveOf(cap, cents) < training) cap++;
  return cap;
}

/**
 * What the one yes to a plan on the hosted service is (docs/spec.md, sections 6 and 10): the
 * payment of its price, beside which it is said. Part of what the yes is for, in the same way:
 * yes.ts writes it beside the price, and a request that says anything else there is not shown
 * as a question. The person sets no cap and sees no GPU there.
 */
export const PAID_WITH_THE_YES =
  "Your yes is paying this price, in full. It is given back in full if the change fails the tests in this plan, or its work reaches the most it may cost us. Once a change that passed is delivered, it is not given back.";

/** The same, for a merge or a pull, which is made once: there is no retry of it. */
export const WITHIN_THE_CAP_OF_A_KIND =
  "This one yes allows that GPU, at whatever price Hugging Face asks for it then, within the cap. Nothing more is started under it once the cap is spent.";

/**
 * What a yes to a GPU for work on a model that changes nothing allows (2026-11-30): part of
 * what the yes is for, in the same way.
 */
export const GPU_FOR_LOOKING =
  "It starts that GPU, at whatever price Hugging Face asks for it then, whenever work on this model that changes nothing needs one, within six hours of your yes, until the cap is spent. Hugging Face bills you for it by the minute.";

// What goes when a model is removed, and when an account is deleted. These are part of
// what the yes is for, in the same way: yes.ts writes them, and a request that says
// anything else there is not shown as a question at all.
export const REMOVED =
  "The model goes, with its log, its working copies and every record of it. It cannot be brought back.";
export const DELETED =
  "Every model goes, with its history and its working copies, and every fact, every agent you let in, and the account itself. It cannot be brought back.";
/**
 * Said only where the engine runs in the person's own Hugging Face account, where a bucket
 * named lobotoroboto holds their working copies: deleting it is tried for some minutes.
 */
export const BUCKET_MAY_STAY =
  "LobotoRoboto deletes its storage in your Hugging Face account. If Hugging Face does not answer in time, a bucket named lobotoroboto may stay there: you can delete it in your Hugging Face settings.";

// Where a posted model goes, and what its card is. These are part of what the yes is for in
// the same way: yes.ts writes them, and a request that says anything else there is not
// shown as a question at all. A repository is created private, always: no request has a
// field that could say anything else.
export const POSTED_PRIVATE =
  "It goes to a new repository in your own Hugging Face account, created private: nobody else can see it. LobotoRoboto never makes it public. Only you can, on Hugging Face.";
/**
 * What a pull request is, said in words the window knows, as `POSTED_PRIVATE` is for a push
 * to the person's own repository: where it goes, what goes, and who can read it.
 */
export const PULL_REQUEST =
  "It goes as a pull request to that repository on Hugging Face, opened in your name: only the weight files this model's commits changed, and nothing else of the model. Its description is this model's log: every commit with what was asked, the yes in the words you typed, and its tests with the model's answers to them. Your list of facts is not in it. It also adds to lobotoroboto-log/, that repository's own log of commits, one file for each of this model's commits it does not hold yet, by your Hugging Face name and as a card tells it; nothing there is changed. Whoever can see that repository can read both. Its own card there is left as it is. Review and merge happen on Hugging Face.";
/**
 * What a pull is, in words the window knows: part of what the yes is for. yes.ts writes it,
 * and a request that says anything else there is not shown as a question.
 */
export const PULLED =
  "The model's own files become that revision's. The engine compared them: each holds, byte for byte, what this model's history made of it, or what it held before. Nothing of the weights changes: a change the revision holds as its own no longer lies over it. It is one commit, and can be reverted.";
/**
 * What a pull that brings in others' changes does, in words the window knows: part of what
 * the yes is for. yes.ts writes it, and a request that says anything else there is not shown
 * as a question.
 */
export const PULLED_IN =
  "The model's own files become that revision's: every tensor it changed comes in whole, as it holds it, and no numbers are mixed. This model's own commits stay laid over it. What the repository's log says of the commits that came is told as it says it, text from outside, checked only where a hash can be computed again. The full check-up decides, with the tests of this model's own commits asked again. It is one commit, and can be reverted.";
export const CARD_RECORD =
  "Its card is the log of its commits: every commit, with the question, the answer before and the answer after, each test as its sentence with whether it passed, what the check found, and through what each yes came. It holds none of the model's answers to the tests, none of your facts and none of the words you typed.";

// What a yes to change facts does. Part of what the yes is for in the same way: yes.ts
// writes it, and a request that says anything else there is not shown as a question.
export const FACTS_REWRITTEN =
  "Each fact reads as it would read from then on, and counts as confirmed by this yes. A fact that becomes nothing is taken off the list.";

/** A model by its name on the Hub and its revision, and a copy by its own name too. */
export type ShownModel = { repo: string; revision: string; name?: string };

/** What a model is called, as a person reads it: a copy's own name, or its name on the Hub. */
export function calledIn(model: ShownModel): string {
  return model.name ?? model.repo;
}

/** A fact as a person reads it. Every word of it is text from outside. */
export type ShownFact = {
  id: string;
  subject: string;
  relation: string;
  answer: string;
  aliases: string[];
  prompts: string[];
};

type Numbered = { v: 1; request: string; nonce: string; expires: number; person: string };

export type ShownChange = Numbered & {
  action: "change";
  model: ShownModel;
  head: string | null;
  plan: {
    id: string;
    // The goal is the doctor's words: shown quoted, and never as the question itself.
    goal: string;
    prompt: string;
    subject: string;
    target: string;
    now: { answer: string; sure: string };
    places: number[];
    tensors: string[];
  };
  // A yes to the change also says that this fact is true.
  fact: ShownFact;
  // Every test the change is tested with, frozen when it was asked: other ways of asking
  // the same, which have to give the new answer, and things near it that have to keep their
  // own, of which `held` are held still while it is made. The plan's own and the person's
  // facts near it. Each is a sentence to continue: text from outside. A change planned
  // before 2026-11-26 has none here, and one asked before the review of `a98ade4` no `held`.
  tests?: { other_ways: string[]; must_keep: string[]; held?: string[] };
  // When the change is kept under this yes: after the job's own check, or after the full
  // check-up, and only if it finds nothing.
  kept: typeof KEPT_IF_QUICK | typeof KEPT_IF_FULL;
};

export type ShownKeep = Numbered & {
  action: "keep";
  model: ShownModel;
  head: string | null;
  // What a tensor was may be nothing, which says: as it is in the model's own files.
  staged: { name: string; before: string | null; after: string; dtype: string; shape: number[] }[];
  // What made the change: the plan of an edit, or a training. One of the two.
  // `was` is what the model answered before the change: the model's own words.
  plan?: { id: string; goal: string; prompt: string; subject: string; target: string; was: string };
  training?: {
    id: string;
    goal: string;
    name: string;
    data: { repo: string; revision: string; license: string | null; file: string; column: string };
    steps_taken: number;
    rank: number;
    learning_rate: string;
    // Said only of a forgetting.
    aim?: "forget";
  };
  method?: { id: string; goal: string; settings: ShownSettings };
  measures: unknown;
  checked: unknown;
  // The first check that found something, where a later one was written over it.
  found?: unknown;
};

export type ShownTrain = Numbered & {
  action: "train";
  model: ShownModel;
  head: string | null;
  training: {
    id: string;
    // The goal is the doctor's words: shown quoted, and never as the question itself.
    goal: string;
    name: string;
    // The text it would read. The sample is rows of the data: text from outside.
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
    learning_rate: string;
    merge: boolean;
    tensors: string[];
    // Said only of a forgetting, which is always merged: the model is to do worse on the
    // text, while it holds ordinary text still.
    aim?: "forget";
    // The recipe it is trained by: its sha256, and its size in bytes.
    recipe?: { sha256: string; size: number };
    // Its tests in plain words (2026-11-30): each sentence, its input, and whether the
    // model must refuse it. Text from outside.
    tests?: { sentence: string; input: string; must_refuse?: true }[];
    // A forgetting's rows to keep, shown as its data is.
    retain?: {
      repo: string;
      revision: string;
      license: string | null;
      file: string;
      column: string;
      rows: number;
      sample: string[];
    };
    // A teaching of how readily it refuses: less, or more.
    refuses?: "less" | "more";
  };
  // Merged, it is kept under this yes if the full check-up finds nothing. Otherwise it
  // stays beside the model. One that makes it refuse less is kept by the person alone.
  kept: typeof KEPT_IF_FULL | typeof KEPT_BESIDE | typeof KEPT_BY_THE_PERSON;
  // Merged, what the full check-up asks besides. Left out by a request from before
  // 2026-11-27, and of a training kept beside the model.
  earlier?: typeof EARLIER_ASKED;
  // Where a GPU is rented for it (2026-11-30): the machine its plan would run on, its price
  // an hour, the most the whole plan may spend ("$5.00"), and what the one yes allows within
  // it. All three, or none.
  gpu?: { machine: string; price: string };
  cap?: string;
  spends?: typeof WITHIN_THE_CAP;
  // On the hosted service (2026-12-07), in their place: the price of the change ("$149.00"),
  // and that the yes is its payment. Both, or neither.
  price?: string;
  paid?: typeof PAID_WITH_THE_YES;
};

/** A yes to a GPU for work on a model that changes nothing, up to a cap (2026-11-30). */
export type ShownGpu = Numbered & {
  action: "gpu";
  model: ShownModel;
  head: string | null;
  gpu: { machine: string; price: string };
  cap: string;
  for: typeof GPU_FOR_LOOKING;
};

/** A change of a kind's settings, as its yes reads them. The data set's rows are text from outside. */
export type ShownSettings =
  | { kind: "refuse_less" }
  | { kind: "refuse_more"; strength: string }
  | {
      kind: "shrink";
      data: {
        repo: string;
        revision: string;
        license: string | null;
        file: string;
        column: string;
        rows: number;
        sample: string[];
      };
      // How many layers are silenced, of how many the model has.
      layers: number;
      of: number;
    }
  | {
      kind: "merge";
      // The other model, as it was called; its HEAD then and that commit's hash; the hash
      // of the point the two last shared (none: the model on the Hub, or a commit made before
      // hashes); each commit that comes, by its kind, its goal (the doctor's words, quoted)
      // and its hash; and every tensor laid over, whole.
      from: string;
      head: string;
      hash: string | null;
      base: string | null;
      came: { kind: string; goal: string; hash: string | null }[];
      tensors: { name: string; after: string }[];
      refuses_less: boolean;
      // Each tensor both changed, combined, by its three states (none: its own file). Left
      // out where none is.
      combined?: {
        name: string;
        shared: string | null;
        ours: string | null;
        theirs: string | null;
        scales?: {
          name: string;
          shared: string | null;
          ours: string | null;
          theirs: string | null;
        };
      }[];
    }
  | {
      kind: "pull";
      // The repository, the revision the model stands on and the newer one it goes to.
      repository: string;
      from: string;
      to: string;
      // Every tensor that comes in whole, by its name and fingerprint; the layers they lie
      // in, counted from 1, and how many lie in none.
      tensors: { name: string; after: string }[];
      layers: number[];
      outside: number;
      // How many of this model's changes that revision holds as its own, and how many stay
      // laid over it.
      merged: number;
      kept: number;
      // What the repository's log tells of the commits that came, as it tells it: each by
      // its hash, kind, whose it is (a Hugging Face name, or none) and whether its hash could
      // be computed again. None: the repository has no log of them.
      told: { hash: string; kind: string; whose: string | null; checks: boolean }[] | null;
      refuses_less: boolean;
      pulled: typeof PULLED_IN;
    };

/** Whether a change of a kind, as its yes reads it, makes the model refuse less. */
export function refusesLessShown(settings: ShownSettings): boolean {
  return (
    settings.kind === "refuse_less" ||
    ((settings.kind === "merge" || settings.kind === "pull") && settings.refuses_less)
  );
}

export type ShownMethod = Numbered & {
  action: "method";
  model: ShownModel;
  head: string | null;
  method: {
    id: string;
    // The goal is the doctor's words: shown quoted, and never as the question itself.
    goal: string;
    settings: ShownSettings;
  };
  // A change made to refuse less is never kept by itself. Any other is kept under this yes
  // if the full check-up finds nothing.
  kept: typeof KEPT_BY_THE_PERSON | typeof KEPT_IF_FULL;
  // Where a GPU is rented for it (2026-11-30): as a training's. All three, or none.
  gpu?: { machine: string; price: string };
  cap?: string;
  spends?: typeof WITHIN_THE_CAP_OF_A_KIND;
};

export type ShownUndo = Numbered & {
  action: "undo";
  model: ShownModel;
  head: string | null;
  commit: {
    id: string;
    goal: string;
    kind: "edit_fact" | "train" | "undo" | "refuse_less" | "refuse_more" | "shrink" | "merge";
    // Where a tensor goes back to may be nothing: to what the model's own files hold.
    changes: { name: string; from: string | null; to: string | null }[];
  };
};

export type ShownFacts = Numbered & { action: "check_facts"; facts: ShownFact[] };

/** A fact's words as it would read, without its name: it keeps the one it has. */
export type ShownFactWords = Omit<ShownFact, "id">;

export type ShownFactChanges = Numbered & {
  action: "change_facts";
  // Each fact as it reads now, and as it would read: nothing, where it is taken away.
  facts: { now: ShownFact; becomes: ShownFactWords | null }[];
  done: typeof FACTS_REWRITTEN;
};

export type ShownRemoveModel = Numbered & {
  action: "remove_model";
  model: ShownModel;
  head: string | null;
  // How many kept changes its history holds. Where it holds more than can be counted
  // here, `more` says so, and the number is how many were counted.
  kept_changes: number;
  more: boolean;
  goes: typeof REMOVED;
};

export type ShownDeleteAccount = Numbered & {
  action: "delete_account";
  // Every model of the person's, by its name on the Hub and its revision.
  models: ShownModel[];
  // How many facts their list holds, and how many agents they let in still open the door.
  facts: number;
  agents: number;
  goes: typeof DELETED;
  // Where the engine runs in the person's own account: what may stay there.
  storage?: typeof BUCKET_MAY_STAY;
};

export type ShownPublish = Numbered & {
  action: "publish";
  model: ShownModel;
  // Where the model's history stands: what is posted.
  head: string;
  // How many kept changes its history holds, as for a removal.
  kept_changes: number;
  more: boolean;
} & (
    | {
        // The repository it goes to: `<their name on Hugging Face>/<name>`.
        repository: string;
        posted: typeof POSTED_PRIVATE;
        card: typeof CARD_RECORD;
      }
    | {
        // The repository on the Hub a pull request is opened on: anyone's.
        repository: string;
        pull_request: typeof PULL_REQUEST;
        // Whether everyone could read that repository when it was asked.
        read_by_all: boolean;
      }
  );

export type ShownPull = Numbered & {
  action: "pull";
  model: ShownModel;
  head: string | null;
  // The newer revision of the repository the model is brought up to.
  to: string;
  // How many of its changed tensors that revision holds as its own, and how many stay.
  merged: number;
  kept: number;
  pulled: typeof PULLED;
};

export type Shown =
  | ShownPull
  | ShownPublish
  | ShownChange
  | ShownTrain
  | ShownMethod
  | ShownKeep
  | ShownUndo
  | ShownFacts
  | ShownFactChanges
  | ShownRemoveModel
  | ShownDeleteAccount
  | ShownGpu;

/** The kinds of change that are neither an answer nor a teaching, which this window knows. */
const KINDS: readonly unknown[] = ["refuse_less", "refuse_more", "shrink", "merge", "pull"];

/** A request cannot be shown as what it is. It is not to be approved. */
export class NotAsShown extends Error {}

/**
 * Reads a request's text, after checking that the digest it is handed is the digest of
 * this very text, and that the text is about this very request.
 */
export async function read(request: {
  id: string;
  action: string;
  shown: string;
  digest: string;
}): Promise<Shown> {
  if (request.shown === "" || (await digestOf(request.shown)) !== request.digest) {
    throw new NotAsShown("This request's text is not what its digest is of. Do not approve it.");
  }
  let shown: Shown;
  try {
    shown = JSON.parse(request.shown) as Shown;
  } catch {
    throw new NotAsShown("This request's text cannot be read. Do not approve it.");
  }
  if (shown?.v !== 1 || shown.request !== request.id || shown.action !== request.action) {
    throw new NotAsShown("This request's text is about something else. Do not approve it.");
  }
  // A yes to a change is also the yes to keeping it. What it says about that has to be
  // words this window knows, or the person would agree to a promise they were not shown.
  const unsaid = "This request does not say when the change is kept. Do not approve it.";
  if (shown.action === "change" && shown.kept !== KEPT_IF_QUICK && shown.kept !== KEPT_IF_FULL) {
    throw new NotAsShown(unsaid);
  }
  // The tests of a change are part of what the yes is for: each is a sentence, or the
  // person would agree to tests they were not shown.
  const sentences = (list: unknown) =>
    Array.isArray(list) && list.every((each) => typeof each === "string" && each !== "");
  // What is held still is some of what has to keep its answer, and nothing else.
  const heldOf = (tests: NonNullable<ShownChange["tests"]>) =>
    tests.held === undefined ||
    (sentences(tests.held) && tests.held.every((each) => tests.must_keep.includes(each)));
  if (
    shown.action === "change" &&
    shown.tests !== undefined &&
    (!sentences(shown.tests?.other_ways) ||
      !sentences(shown.tests?.must_keep) ||
      shown.tests.other_ways.length === 0 ||
      shown.tests.must_keep.length === 0 ||
      !heldOf(shown.tests))
  ) {
    throw new NotAsShown(
      "This request does not say what the change is tested against. Do not approve it.",
    );
  }
  if (
    shown.action === "train" &&
    shown.kept !==
      (shown.training?.refuses === "less"
        ? KEPT_BY_THE_PERSON
        : shown.training?.merge
          ? KEPT_IF_FULL
          : KEPT_BESIDE)
  ) {
    throw new NotAsShown(unsaid);
  }
  // What else a merged training is checked against has to be said in words this window
  // knows, and only of a merged one.
  if (
    shown.action === "train" &&
    shown.earlier !== undefined &&
    (shown.earlier !== EARLIER_ASKED || !shown.training.merge)
  ) {
    throw new NotAsShown(unsaid);
  }
  // A forgetting is always merged, and says that it is one.
  if (
    shown.action === "train" &&
    shown.training.aim !== undefined &&
    (shown.training.aim !== "forget" || !shown.training.merge)
  ) {
    throw new NotAsShown(unsaid);
  }
  // What a yes may spend on GPUs is said whole, in words this window knows: the machine, its
  // price, the cap, and what the yes allows within it. All of them, or none.
  const unspent = "This request does not say what it may spend. Do not approve it.";
  const amount = (text: unknown) => typeof text === "string" && /^\$\d+\.\d\d$/.test(text);
  const machine = (gpu: unknown) =>
    typeof gpu === "object" &&
    gpu !== null &&
    typeof (gpu as { machine?: unknown }).machine === "string" &&
    typeof (gpu as { price?: unknown }).price === "string";
  if (
    shown.action === "train" &&
    (shown.cap !== undefined || shown.spends !== undefined || shown.gpu !== undefined) &&
    (!amount(shown.cap) || shown.spends !== WITHIN_THE_CAP || !machine(shown.gpu))
  ) {
    throw new NotAsShown(unspent);
  }
  // On the hosted service the price and that the yes pays it, both and in these words, and
  // never beside a cap or a GPU, which the person does not set there.
  if (
    shown.action === "train" &&
    (shown.price !== undefined || shown.paid !== undefined) &&
    (!amount(shown.price) || shown.paid !== PAID_WITH_THE_YES || shown.cap !== undefined)
  ) {
    throw new NotAsShown(unspent);
  }
  if (
    shown.action === "method" &&
    (shown.cap !== undefined || shown.spends !== undefined || shown.gpu !== undefined) &&
    (!amount(shown.cap) || shown.spends !== WITHIN_THE_CAP_OF_A_KIND || !machine(shown.gpu))
  ) {
    throw new NotAsShown(unspent);
  }
  if (
    shown.action === "gpu" &&
    (!amount(shown.cap) || shown.for !== GPU_FOR_LOOKING || !machine(shown.gpu))
  ) {
    throw new NotAsShown(unspent);
  }
  // A change made to refuse less is never kept by itself, and says so in the words this
  // window knows. Any other kind is kept only if the full check-up finds nothing.
  if (
    shown.action === "method" &&
    (!KINDS.includes(shown.method?.settings?.kind) ||
      shown.kept !== (refusesLessShown(shown.method.settings) ? KEPT_BY_THE_PERSON : KEPT_IF_FULL))
  ) {
    throw new NotAsShown(unsaid);
  }
  // What goes, and that it cannot be brought back, has to be said in words this window
  // knows, or the person would agree to more than they were shown.
  const untold = "This request does not say what goes. Do not approve it.";
  if (shown.action === "remove_model" && shown.goes !== REMOVED) throw new NotAsShown(untold);
  if (shown.action === "delete_account" && shown.goes !== DELETED) throw new NotAsShown(untold);
  // What may stay in the person's own Hugging Face account is said in words this window
  // knows, or not said at all (yes.ts says it only where the engine runs in that account).
  if (
    shown.action === "delete_account" &&
    shown.storage !== undefined &&
    shown.storage !== BUCKET_MAY_STAY
  ) {
    throw new NotAsShown(untold);
  }
  // Where the model goes, that it is private, and what its card is, has to be said in
  // words this window knows.
  if (
    shown.action === "publish" &&
    ("pull_request" in shown
      ? shown.pull_request !== PULL_REQUEST ||
        typeof shown.read_by_all !== "boolean" ||
        "posted" in shown
      : shown.posted !== POSTED_PRIVATE || shown.card !== CARD_RECORD)
  ) {
    throw new NotAsShown("This request does not say where the model goes. Do not approve it.");
  }
  if (shown.action === "pull" && shown.pulled !== PULLED) {
    throw new NotAsShown("This request does not say what a pull does. Do not approve it.");
  }
  if (
    shown.action === "method" &&
    shown.method.settings.kind === "pull" &&
    shown.method.settings.pulled !== PULLED_IN
  ) {
    throw new NotAsShown("This request does not say what a pull does. Do not approve it.");
  }
  if (shown.action === "change_facts" && shown.done !== FACTS_REWRITTEN) {
    throw new NotAsShown("This request does not say what becomes of the facts. Do not approve it.");
  }
  return shown;
}

/**
 * A commit's hash, or a revision of a repository, as git shows it short: its first seven
 * letters. Nothing for one without.
 */
export function shortHash(hash: string): string;
export function shortHash(hash: string | null | undefined): string | null;
export function shortHash(hash: string | null | undefined): string | null {
  return typeof hash === "string" ? hash.slice(0, 7) : null;
}
