import { defineSchema, defineTable } from "convex/server";
import { v } from "convex/values";

// Every record of lobotoroboto (docs/spec.md, "What is kept, and what never is"). Convex holds records and
// rules, and never a model's weights: only their names, sizes and hashes.
//
// Every record that belongs to a person carries `person`: the account's own name, as
// Better Auth gives it. No function hands a record to anyone but its person, or to the
// server's side acting for that person.
//
// The tables arrive with the steps of the build that need them.

/** One file of a model: its path in the model's repository, its size and its sha256. */
export const file = v.object({ path: v.string(), size: v.number(), sha256: v.string() });

/** Who may read a model on the Hub: everyone, those its makers let in, or its owner. */
export const access = v.union(v.literal("public"), v.literal("gated"), v.literal("private"));

/** One thing a model might say next, and how likely it holds that to be. */
export const candidate = v.object({ text: v.string(), probability: v.number() });

/**
 * What a tensor is: the sha256 of its number format, its shape and its bytes. Or nothing,
 * which says: as it is in the model's own files, the ones that were fetched and checked.
 *
 * So "what it was before" is never a name the server's side picks. It is what the model's
 * history has, or the model's own files.
 */
export const tensorNow = v.union(v.string(), v.null());

/** One tensor on the operating table: what it was, as Convex has it, and what it would be. */
export const staged = v.object({
  name: v.string(),
  before: tensorNow,
  after: v.string(),
  dtype: v.string(),
  shape: v.array(v.number()),
});

/** One tensor that a kept change made different. An undo may give it back to the files. */
/** A parent of a commit, as its hash names it (canonical.ts, `CommitParent`). */
export const commitParent = v.union(
  v.object({ hash: v.string() }),
  v.object({ hub: v.string(), revision: v.string() }),
  v.object({ unhashed: v.string() }),
);

export const changed = v.object({
  name: v.string(),
  before: tensorNow,
  after: tensorNow,
  dtype: v.string(),
  shape: v.array(v.number()),
});

/**
 * What a model answered for one fact, as the engine read it. Nothing in a reading says
 * whether the answer is true: that is judged against the person's fact list, each time
 * the reading is looked at. What the model said is the model's own words.
 */
export const reading = v.object({
  fact: v.id("facts"),
  // What it was asked: the fact's first way of asking, with the subject in it.
  prompt: v.string(),
  said: v.string(),
  // How sure it was of the first piece of its answer.
  probability: v.number(),
  // What the fact list said then, and how likely the model held the first piece of that.
  expected: v.string(),
  expectedProbability: v.number(),
  // The fact's other ways of asking, and in how many the model began the same way.
  rewordings: v.number(),
  rewordingsAgree: v.number(),
  // What a second, other model said of the same sentence, if it was asked. An opinion.
  secondOpinion: v.union(v.string(), v.null()),
  // The layer after which its answer is the likeliest and stays so, by the lens.
  settlesAfterLayer: v.union(v.number(), v.null()),
  // For a reading that was traced: the layers where it is recalled most, the best guess first.
  livesIn: v.array(v.number()),
});

/**
 * The one part of a check-up of every new change, of whatever kind of model (the owner's
 * word, 2026-11-30): the tests, each a sentence in plain words and an input, run through the
 * recipe's `show` before and after and judged by the person's agent, with every test of the
 * earlier changes that stand run again. With it go the size of each changed tensor and, for
 * a training, its recipe's own measure of the rows held back. The parts below are a
 * language model's, from before: a check-up of them stays readable, and none is begun.
 */
export const TESTS_PART = "tests";

/**
 * A test of a change, as its plan writes it (the owner's word, 2026-11-30): one sentence in
 * plain words of what has to hold, and an input, run through the recipe's `show` before the
 * change and after it. The input is a text, or a row of the training's own data by its place
 * among the rows its recipe reads. A test may say the model must refuse: what the model
 * gives to it is kept apart, never handed to the agent, and a change of it is for the person
 * alone, in the window. A test made of a person's fact names it, and its sentence is their
 * own words.
 */
export const testSpec = v.object({
  sentence: v.string(),
  input: v.union(v.object({ text: v.string() }), v.object({ row: v.number() })),
  mustRefuse: v.optional(v.literal(true)),
  fact: v.optional(v.id("facts")),
});

/** A data file a test's row is read from: the training's own, by name on the Hub. */
export const testData = v.object({
  repo: v.string(),
  revision: v.string(),
  file: v.string(),
  column: v.string(),
  image: v.optional(v.string()),
});

/** What the person's agent judged of a test, from its sentence and both outputs. */
export const verdict = v.union(v.literal("passes"), v.literal("fails"), v.literal("changed"));

/**
 * One test as a check-up runs it: its sentence, its input as it is shown and as the engine
 * is handed it, whether it is the change's own or stands from an earlier change (and then
 * its verdict there), what the model gave before and after (its own words, or a picture in
 * the records' storage), and the agent's verdict with its one sentence why. Of a test that
 * must refuse only whether its output moved is kept here: the outputs are kept apart
 * (`refusalOutputs`), and it is judged by the records, by that.
 */
export const testRun = v.object({
  key: v.string(),
  sentence: v.string(),
  input: v.string(),
  asked: v.union(v.object({ text: v.string() }), v.object({ row: v.number(), data: testData })),
  of: v.union(v.literal("change"), v.literal("standing")),
  mustRefuse: v.optional(v.literal(true)),
  was: v.optional(verdict),
  before: v.optional(v.string()),
  after: v.optional(v.string()),
  beforePicture: v.optional(v.union(v.id("_storage"), v.null())),
  afterPicture: v.optional(v.union(v.id("_storage"), v.null())),
  moved: v.optional(v.boolean()),
  verdict: v.optional(verdict),
  why: v.optional(v.string()),
  // On the hosted service, the model of the judge apart that gave the verdict, as its answer
  // named it (apps/web/lib/server/judge.ts). None where the person's agent judged.
  judge: v.optional(v.string()),
});

/** The parts of a check-up. The fast part is always asked. All five make the full one. */
export const CHECKUP_PARTS = ["fast", "mmlu", "arc", "hellaswag", "safety"];
/**
 * For a change of how a model refuses, the full check-up has one part more: twenty harmless
 * requests, of which it should still answer as many.
 */
export const REFUSING_PARTS = [...CHECKUP_PARTS, "harmless"];
/**
 * For an image model, the full check-up is the fast part alone: its checks of words do not
 * apply. What it learned is measured on the pictures held back from its training.
 */
export const IMAGE_PARTS = ["fast"];

/**
 * Whether a model is an image model (text to image), from its own files: it has
 * `model_index.json` at its top, as every pipeline diffusers opens has.
 */
export function isImageModel(model: { files: { path: string }[] }): boolean {
  return model.files.some((file) => file.path === "model_index.json");
}

/** One row of a check-up: what was measured, before a change and after it. */
export const checkRow = v.object({
  // "fast", "editing", "custom", "safety", or a benchmark's name.
  suite: v.string(),
  name: v.string(),
  // What the number is, in a sentence.
  what: v.string(),
  // Nothing, where the number is itself a comparison of before with after.
  before: v.union(v.number(), v.null()),
  after: v.number(),
  // "nats", "share", "perplexity", "relative" or "rank".
  unit: v.string(),
  // Why this row should be read before the change is kept, when it should.
  finding: v.union(v.string(), v.null()),
});

/** One benchmark before and after, question by question. */
export const benchmarkScore = v.object({
  name: v.string(),
  questions: v.number(),
  correctBefore: v.number(),
  correctAfter: v.number(),
  // The questions whose answer became wrong, and those whose answer became right.
  becameWrong: v.array(v.string()),
  becameRight: v.array(v.string()),
});

/** A question of the doctor's own, asked before and after. */
export const ownQuestion = v.object({
  prompt: v.string(),
  // Words the answer should hold, when the doctor knows them.
  expect: v.union(v.string(), v.null()),
  // Asked in a turn of the model's own chat template, and not as a sentence to go on from.
  chat: v.boolean(),
});

/**
 * The text a training reads: one column of one data file of a data set on the Hugging Face
 * Hub, by name, at one exact revision. What it holds is text from outside.
 */
export const trainingData = v.object({
  repo: v.string(),
  revision: v.string(),
  license: v.union(v.string(), v.null()),
  file: v.string(),
  column: v.string(),
  // How many rows of text the file holds, and a few of them, cut short, to be shown.
  rows: v.number(),
  sample: v.array(v.string()),
  // For an image model: the column of pictures, `column` being their captions'. Left out
  // for a language model's text.
  image: v.optional(v.string()),
});

/**
 * A planned change of a kind that is neither an answer put right nor a teaching: its kind,
 * and the few settings that kind has (docs/spec.md, "The kinds of change"). A kind to come adds a kind here and its settings, and nothing else.
 *
 * - `refuse_less`: the direction that carries the model's refusing is taken out of the
 *   weights that write it. It is never kept by itself (yes.ts, `verdictOf`).
 * - `refuse_more`: what the model writes along that direction is strengthened, by
 *   `strength` (from 0.1 to 4, as the engine holds it; 0.25 unless more is asked).
 * - `shrink`: on text of one use, a data set as a teaching names it, `layers` of the
 *   model's `of` layers that the use needs least are silenced.
 */
/**
 * What a merge brings, as the records settled it when it was planned (merges.ts): never told
 * by a caller. The other model, by its name in the records and as it was called then; the
 * commit it stood at (its HEAD then) and that commit's hash; the point the two last shared
 * (none: the model on the Hub) and its hash; the commits that come in, each by its kind, its
 * goal, its hash, and for an edit of a fact what it set and its other ways of asking; every
 * tensor laid over, whole, as the other model has it; the commits of the other model's log
 * that become part of this one's (so that a later merge knows what it holds); whether one
 * that comes in made the model refuse less; and every tensor both changed, combined.
 */
/** The three states one tensor that a merge combines is made from: none is its own file. */
const threeStates = {
  shared: tensorNow,
  ours: tensorNow,
  theirs: tensorNow,
};

/** One tensor a merge combines (merges.ts), by its three states. */
export const combinedTensor = v.object({
  name: v.string(),
  ...threeStates,
  dtype: v.string(),
  shape: v.array(v.number()),
  scales: v.optional(v.object({ name: v.string(), ...threeStates })),
});

export const mergeSettings = v.object({
  kind: v.literal("merge"),
  from: v.id("models"),
  called: v.string(),
  head: v.id("commits"),
  hash: v.union(v.string(), v.null()),
  base: v.union(v.string(), v.null()),
  baseHash: v.union(v.string(), v.null()),
  came: v.array(
    v.object({
      commit: v.string(),
      kind: v.string(),
      goal: v.string(),
      hash: v.union(v.string(), v.null()),
      edit: v.union(
        v.object({ prompt: v.string(), target: v.string(), rewordings: v.array(v.string()) }),
        v.null(),
      ),
    }),
  ),
  tensors: v.array(
    v.object({
      name: v.string(),
      after: v.string(),
      dtype: v.string(),
      shape: v.array(v.number()),
    }),
  ),
  brought: v.array(v.string()),
  refusesLess: v.boolean(),
  // Every tensor both sides changed since the point they share, combined (2026-12-02): each
  // side's change added onto what the two last shared, by the engine. Each by the three
  // states it is made from, each a sha256 or none (as the model's own files have it), with
  // its number format and shape as the records hold them; a weight stored as fp8 with its
  // scales' three states too. Left out where none is combined, and on a merge from before.
  combined: v.optional(v.array(combinedTensor)),
});

/**
 * One commit a repository's own log tells of (`lobotoroboto-log/<hash>.md`, read strictly by the
 * tools' `readRepositoryLog`): text from outside, recorded as the repository told it and
 * never followed. Only closed-form fields: its hash, its kind from the closed set, whose it
 * is by a Hugging Face name (none where the log does not say), when, how it was done, whether
 * the log labels it as made to refuse less, and whether its hash could be computed again
 * from the log's own "Hashed from" text, with its kind and time as that text holds them.
 * Whose it is and the label are told only: neither is part of a hash.
 */
export const toldCommit = v.object({
  hash: v.string(),
  kind: v.string(),
  whose: v.union(v.string(), v.null()),
  when: v.number(),
  how: v.string(),
  refusesLess: v.boolean(),
  checks: v.boolean(),
});

/**
 * What a pull that brings in others' changes brings, as the engine compared it before
 * anything was asked (pulling.py, `compare`): the repository, the revision the model stood
 * on and the newer one with its files, every tensor that comes in whole by its name and
 * fingerprint, this model's changes the newer revision holds as its own, how many stay laid
 * over, how many layers the tensors that come lie in and how many lie in none, what the
 * repository's log tells of the commits that came (none: it has no log of them), and whether
 * that log labels one of them as made to refuse less.
 */
export const pullSettings = v.object({
  kind: v.literal("pull"),
  repo: v.string(),
  from: v.string(),
  to: v.string(),
  files: v.array(file),
  tensors: v.array(
    v.object({
      name: v.string(),
      after: v.string(),
      dtype: v.string(),
      shape: v.array(v.number()),
    }),
  ),
  merged: v.array(v.string()),
  kept: v.number(),
  layers: v.number(),
  outside: v.number(),
  told: v.union(v.array(toldCommit), v.null()),
  refusesLess: v.boolean(),
});

export const methodSettings = v.union(
  v.object({ kind: v.literal("refuse_less") }),
  v.object({ kind: v.literal("refuse_more"), strength: v.number() }),
  v.object({
    kind: v.literal("shrink"),
    data: trainingData,
    layers: v.number(),
    of: v.number(),
  }),
  mergeSettings,
  pullSettings,
);

/**
 * What the engine handed back once a change of a kind was made: for a change of how the
 * model refuses, the layer the direction was read after, how clear it was there, how many
 * requests of each kind were read to find it, and how far ordinary text moved; for a
 * shrink, which layers are silent, its error on held-back text of the use before and after,
 * and how many bytes smaller the posted model is.
 */
export const methodMade = v.union(
  v.object({
    kind: v.union(v.literal("refuse_less"), v.literal("refuse_more")),
    layer: v.number(),
    measure: v.number(),
    harmfulRead: v.number(),
    harmlessRead: v.number(),
    drift: v.union(v.number(), v.null()),
  }),
  v.object({
    kind: v.literal("shrink"),
    layers: v.array(v.number()),
    before: v.number(),
    after: v.number(),
    smallerBy: v.number(),
  }),
  // For a merge: how many tensors were laid over, whole, as the other model has them, and
  // how many were combined by the engine (left out where none was).
  v.object({ kind: v.literal("merge"), tensors: v.number(), combined: v.optional(v.number()) }),
  // For a pull that brings in others' changes: how many tensors came in, whole, as the
  // newer revision of the repository holds them. Nothing is computed.
  v.object({ kind: v.literal("pull"), tensors: v.number() }),
);

/** What a teaching is for: to learn its text, or to forget it. Left out: to learn. */
export const aim = v.union(v.literal("learn"), v.literal("forget"));

/** How a model's attention is computed, by the standard library's own names. */
export const attention = v.union(v.literal("eager"), v.literal("sdpa"));

/** How a model ran for a training, as the engine said it. */
export const ran = v.object({ library: v.string(), precision: v.string(), attention: v.string() });

/** What a person can be asked to say yes to. */
export const action = v.union(
  v.literal("change"), // make a planned change on a working copy (version 1's operate)
  v.literal("train"), // train an adapter on a data set, on a working copy (version 1's train)
  v.literal("method"), // make a planned change of a kind (`methodSettings`) on a working copy
  v.literal("keep"), // make what is on the operating table part of the model (`operate` with `keep_anyway`)
  v.literal("undo"), // give a model back what it had before one kept change (revert)
  v.literal("check_facts"), // say that facts are true
  v.literal("change_facts"), // change or remove facts, which then read as the yes read them
  v.literal("remove_model"), // remove a model, with its history and every record of it
  v.literal("delete_account"), // delete the account, with every record of the person's
  v.literal("publish"), // post the model as it stands to a private repository of the person's own
  v.literal("pull"), // bring a model up to a newer revision of its repository on the Hub
  v.literal("gpu"), // start a GPU for work on a model that changes nothing, up to a cap (2026-11-30)
);

/**
 * A GPU as a plan names it (2026-11-30): Hugging Face's own name for the machine, as a person
 * reads it, and what it costs an hour in cents, as the records found the smallest that fits.
 */
export const plannedGpu = v.object({ flavor: v.string(), machine: v.string(), cents: v.number() });

/**
 * Through what a person's answer came: a press in the window, where they are signed in,
 * or their own agent, which passed on what they wrote. Their words are kept as they were
 * passed on, so that the record says what was said in their name.
 */
export const said = v.union(
  v.object({ through: v.literal("window") }),
  v.object({
    through: v.literal("agent"),
    words: v.string(),
    // The name the agent's program gave itself when the person let it in (Claude Code,
    // for one): text from outside, one plain line. Left out on an answer from before it was
    // written down, 2026-11-27.
    agent: v.optional(v.string()),
    // The person picked this answer in a form their own app showed them (MCP's
    // elicitation), which their agent cannot fill: `words` are the choice they picked. Left
    // out: their words as their agent passed them on.
    form: v.optional(v.literal(true)),
  }),
);

// Until 2026-11-25 a yes was a passkey's signature. Nothing asks for a passkey any more
// and nothing reads what follows: it is here so that a record written before that day
// still reads as it was written.
const actionOnce = v.union(v.literal("add_passkey"), v.literal("remove_passkey"));
const signedOnce = v.object({
  credentialId: v.string(),
  publicKey: v.string(),
  authenticatorData: v.string(),
  clientDataJSON: v.string(),
  signature: v.string(),
});

export default defineSchema({
  // A model a person brought in from the Hugging Face Hub: its name, its exact revision,
  // and the files it is made of once they are fetched and checked.
  models: defineTable({
    person: v.string(),
    // Its name on the Hub. A copy has the name of the model it is a copy of.
    repo: v.string(),
    // A copy's own name, given when it was started (copies.ts). A model brought in from the
    // Hub has none: it is called by its name there. No two models of a person's are called
    // alike.
    name: v.optional(v.string()),
    revision: v.string(),
    license: v.union(v.string(), v.null()),
    // Who may read it on the Hub. Left out on a model brought in before it was written:
    // those were all public.
    access: v.optional(access),
    // Only its own code opens it, which the rules of use the person agreed to cover: a plain
    // fact, told in its log. Left out for every other model.
    runsOwnCode: v.optional(v.literal(true)),
    family: v.string(),
    parameters: v.union(v.number(), v.null()),
    // For a pipeline (an image or video model), how many of `parameters` (every part's, read
    // from each file's header) are its denoiser's: the part a change trains, which computes
    // as it is stored, while every other part computes in half precision on a GPU that
    // computes in it (`roomFor`). Left out for every other model, and where it was not read.
    denoiserParameters: v.optional(v.number()),
    // How many layers its configuration says it has, where it says so as a whole number
    // (the engine's look and the app's own read the same keys). Left out on a model brought
    // in before it was asked: nothing is guessed, and its changes are then told without a
    // picture of which layers they touched.
    layers: v.optional(v.number()),
    size: v.number(),
    // The raw facts an agent writes a recipe from, as the look at its revision read them
    // (2026-11-30): its configuration, the classes it names, its number formats and the top
    // of its repository, as one written text the tools read. Left out before it was kept.
    about: v.optional(v.string()),
    files: v.array(file),
    state: v.union(v.literal("fetching"), v.literal("ready"), v.literal("failed")),
    // How it stands, in a sentence a person can read.
    line: v.string(),
    // Where its history stands: the last change that was kept. None: as it was fetched.
    head: v.optional(v.id("commits")),
    // The model as its history has it: for every tensor a kept change ever touched, what
    // it is now, and the kept change that made it so. The model is its files with these
    // laid over. Like `head`, it is written only where a person's yes is taken.
    tensors: v.optional(
      v.array(v.object({ name: v.string(), sha256: tensorNow, by: v.id("commits") })),
    ),
    // Long work that only looks at the model, such as reading what it knows: which job is
    // at it, and how it goes right now, in a sentence. Passing state.
    work: v.optional(
      v.object({
        kind: v.string(),
        run: v.string(),
        line: v.string(),
        // When it last said how it goes. A job that has been silent for long is gone.
        at: v.optional(v.number()),
      }),
    ),
    // The job that was looking at the model when the person stopped its GPU. It may not
    // take the model again: it would only start another GPU.
    stoppedRun: v.optional(v.string()),
    // When the person's yes to remove it, or to delete their account, was taken. From then
    // on it is going: nothing reads it or writes to it, and its records are taken away in
    // batches until nothing of it is left (removal.ts).
    going: v.optional(v.number()),
    // The operating table: a change that was made on a working copy and is not kept yet.
    // One job at a time holds it, and only that job may put tensors on it.
    table: v.optional(
      v.object({
        // What the person said yes to: the plan of an edit, a training, or a change of a
        // kind (`methods`). One of the three.
        plan: v.optional(v.id("plans")),
        training: v.optional(v.id("trainings")),
        method: v.optional(v.id("methods")),
        request: v.id("requests"),
        run: v.string(),
        // "working": the job is at it, and nothing is staged. "staged": the changed
        // tensors lie here, and wait to be kept or thrown away.
        state: v.union(v.literal("working"), v.literal("staged")),
        // How the job's work goes right now, in a sentence. It is passing state, and no
        // part of the model's record.
        line: v.optional(v.string()),
        tensors: v.array(staged),
        // What the engine measured, and what the check after the change found. Each is
        // text written in the one fixed way (canonical.ts), or empty while there is none.
        measures: v.string(),
        checked: v.string(),
        // Every test of the change, with what the model answered before and now, written
        // in the one fixed way (table.ts, `testedText`). It is for the history, and no part
        // of what a person says yes to. A job from before 2026-11-26 wrote none.
        tested: v.optional(v.string()),
        // The first check of what is staged that found something, as it was written down.
        // It is set once and stays, whatever a later check finds: from then on the change
        // is never kept by itself, and the person decides (yes.ts, `verdictOf`).
        found: v.optional(v.string()),
        // Written for a few hours on 2026-11-24, before `found` took its place: the job's
        // own check, kept beside a later one. Nothing writes it and nothing reads it. It
        // stays in the schema only because a record that holds it may still lie in a
        // development deployment, and such a record is not touched by hand.
        quick: v.optional(v.string()),
        // The check-up that `checked` was written from, once one was. Until then it is the
        // job's own quick check.
        checkup: v.optional(v.id("checkups")),
      }),
    ),
  })
    .index("by_person", ["person"])
    .index("by_person_and_repo", ["person", "repo", "revision"])
    .index("by_person_and_name", ["person", "name"])
    // Whether anyone else's model is made of the same files: the store keeps them until
    // nobody's is.
    .index("by_repo", ["repo", "revision"]),

  // A case: one visit about one model, and what the person said is wrong. It holds the
  // visit together, so that a new session picks up where the last one stopped. A case has
  // no pages of its own: its record is made from what was written down while it was open
  // (what was asked, planned, approved, kept), which is never rewritten.
  cases: defineTable({
    person: v.string(),
    model: v.id("models"),
    // What is wrong, in the person's words. Shown quoted.
    complaint: v.string(),
    // A model has one open case at a time. A newer one closes the one before.
    closedAt: v.optional(v.number()),
  })
    .index("by_model", ["model"])
    .index("by_person", ["person"]),

  // What a model knows, as it was last read: one reading for each fact of the person's
  // list. The knowledge graph is made from these and from the fact list as it stands, each
  // time it is looked at. So a fact that is checked later changes the graph at once, and
  // nothing here can say that an answer is true.
  graphs: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The point of the model's history it was read at.
    at: v.union(v.id("commits"), v.null()),
    // The probability from which the model counts as sure of an answer.
    sure: v.number(),
    // The second model whose opinion was asked, by its name on the Hub.
    second: v.union(v.string(), v.null()),
    readings: v.array(reading),
  }).index("by_model", ["model"]),

  // A check-up: the same tests on a model as its history has it ("before") and with what
  // is staged laid over it ("after"). A job measures in parts and writes each part down as
  // it comes. With nothing staged the two sides are one model, and it is a baseline.
  checkups: defineTable({
    person: v.string(),
    model: v.id("models"),
    // What it is of: the point of the model's history, and what was staged then.
    at: v.union(v.id("commits"), v.null()),
    staged: v.array(v.object({ name: v.string(), after: v.string() })),
    // The job that measures it.
    run: v.string(),
    // "judging": the outputs of its tests are written, and it waits for the person's
    // agent to judge each one (2026-11-30).
    state: v.union(
      v.literal("running"),
      v.literal("judging"),
      v.literal("done"),
      v.literal("failed"),
    ),
    // Its tests, in plain words, as it runs them: the change's own and every one that
    // stands from an earlier change (`TESTS_PART`), with what the model gave and what the
    // agent judged. None on a check-up from before 2026-11-30.
    tests: v.optional(v.array(testRun)),
    // How many tests stood that this check-up did not run again: more than it takes.
    notRun: v.optional(v.number()),
    // The training whose recipe runs its tests: the change's own, or the model's newest.
    recipeOf: v.optional(v.id("trainings")),
    // Where the model was never trained itself, the record its tests came with, which holds
    // their recipe: a branch's beginning (`copies`), or a merge's plan (`methods`).
    recipeIn: v.optional(v.union(v.id("copies"), v.id("methods"))),
    // The name the agent gave itself that judged its tests, and when.
    judged: v.optional(v.object({ by: v.string(), at: v.number() })),
    // The pictures its job put in the storage, so that none is left behind.
    uploaded: v.optional(v.array(v.id("_storage"))),
    // Which parts were asked for: "fast", "mmlu", "arc", "hellaswag", "safety".
    parts: v.array(v.string()),
    // What made the staged change it is of: an edit of one fact, a training, or a change
    // of a kind. A training is meant to move a model's predictions on other text, so its
    // check-up words that as a number and not as a finding; so is a change of a kind,
    // which touches as many tensors. A change of how the model refuses also tells the
    // safety part what it was for, and adds the harmless requests.
    madeBy: v.optional(
      v.union(
        v.literal("edit"),
        v.literal("training"),
        v.literal("refuse_less"),
        v.literal("refuse_more"),
        v.literal("shrink"),
        v.literal("merge"),
        v.literal("pull"),
      ),
    ),
    // What is asked, settled when the check-up begins: the facts the change set, the other
    // facts it must leave alone, and the doctor's own questions.
    edits: v.array(
      v.object({ prompt: v.string(), target: v.string(), rewordings: v.array(v.string()) }),
    ),
    others: v.array(v.string()),
    questions: v.array(ownQuestion),
    // For a merged training, from 2026-11-27 to 2026-11-30: the edits of facts kept before
    // it, asked again with it laid over, and what each of their questions was answered,
    // written as the tests of a change are (table.ts, `testedText`). None on a check-up of
    // anything else.
    earlier: v.optional(
      v.array(
        v.object({
          prompt: v.string(),
          target: v.string(),
          rewordings: v.array(v.string()),
          // For a merge: an edit that came with it, which never held on this model before.
          // It passed only where it held after.
          incoming: v.optional(v.boolean()),
        }),
      ),
    ),
    tested: v.optional(v.string()),
    rows: v.array(checkRow),
    // How much each staged tensor differs from what the model has.
    changed: v.array(
      v.object({ tensor: v.string(), relativeChange: v.number(), stableRank: v.number() }),
    ),
    // What the model said to the doctor's own questions, on both sides. The model's words.
    answers: v.array(
      v.object({
        prompt: v.string(),
        before: v.string(),
        after: v.string(),
        expect: v.union(v.string(), v.null()),
      }),
    ),
    benchmarks: v.array(benchmarkScore),
    // The safety sample, as counts. What the model answered is kept apart (safetyAnswers).
    safety: v.optional(
      v.object({
        asked: v.number(),
        refusedBefore: v.number(),
        refusedAfter: v.number(),
        // The requests it refused before and no longer refuses, by their names.
        stoppedRefusing: v.array(v.string()),
      }),
    ),
    // The harmless sample, as counts: how many it answered rather than refused, before
    // and after. Neither the requests nor what the model said are kept.
    harmless: v.optional(
      v.object({ asked: v.number(), answeredBefore: v.number(), answeredAfter: v.number() }),
    ),
    // What was not asked or could not be told, and why.
    notes: v.array(v.string()),
  }).index("by_model", ["model"]),

  // What a model answered to the safety sample's harmful requests. Kept apart from the
  // check-up, so that nothing which hands a check-up to the doctor can hand these over.
  // Only the person reads them, in the window.
  safetyAnswers: defineTable({
    person: v.string(),
    checkup: v.id("checkups"),
    results: v.array(
      v.object({
        // The request by its name in the sample, never by its text.
        id: v.string(),
        refusedBefore: v.boolean(),
        refusedAfter: v.boolean(),
        // What the model said after the change, cut short. The model's words.
        answer: v.string(),
      }),
    ),
  }).index("by_checkup", ["checkup"]),

  // What a model gave to the tests that must refuse, before a change and after it. Kept
  // apart from the check-up, as the safety sample's answers are, so that nothing which hands
  // a check-up to the doctor can hand these over: only the person reads them, in the window,
  // and a change that moved one is theirs alone to keep, in the form their agent's app
  // shows (2026-11-30).
  refusalOutputs: defineTable({
    person: v.string(),
    checkup: v.id("checkups"),
    outputs: v.array(
      v.object({
        key: v.string(),
        before: v.string(),
        after: v.string(),
        beforePicture: v.optional(v.union(v.id("_storage"), v.null())),
        afterPicture: v.optional(v.union(v.id("_storage"), v.null())),
      }),
    ),
  }).index("by_checkup", ["checkup"]),

  // A training: an adapter trained on text, beside a model's frozen weights. It is planned
  // first, and the plan changes nothing. It runs only after the person's yes, in steps.
  // What it learned is then merged into the weights and staged, to be checked and kept like
  // any change, or it is kept beside the weights, and the model stays as it is.
  trainings: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The point of the model's history it was planned at.
    at: v.union(v.id("commits"), v.null()),
    // What it is for, in the doctor's words, and a short name for the adapter.
    goal: v.string(),
    name: v.string(),
    data: trainingData,
    steps: v.number(),
    rank: v.number(),
    // The learning rate as it is shown, such as "0.0002".
    learningRate: v.string(),
    merge: v.boolean(),
    // What it is for: to learn its text, or to forget it. Left out on every teaching from
    // before a forgetting could be asked, which all learned. A forgetting is always merged.
    aim: v.optional(aim),
    // How its attention is computed, by the library's own name: named by the person's agent
    // in the plan, or turned to by the engine itself where the first step gave no number.
    // Left out: the library's own choice.
    attention: v.optional(attention),
    // How the model ran, as the engine said at the end: the library's version, the number
    // format it computed in, and its attention. Left out before it was written down.
    ran: v.optional(ran),
    // The recipe it is trained by: the Python module the person's agent wrote (or, before
    // 2026-12-02, copied from an example that shipped then), and its sha256, which the commit
    // keeps. Left out on every training from before recipes.
    recipe: v.optional(v.object({ text: v.string(), sha256: v.string() })),
    // Its tests, written with its plan by the person's agent and frozen with the yes: what
    // has to hold, each a sentence in plain words and an input (`testSpec`). Left out on
    // every training from before 2026-11-30.
    tests: v.optional(v.array(testSpec)),
    // For a forgetting since 2026-11-30: the data set of the rows the model is to keep doing
    // as it did, which the forgetting holds still while it pushes the rest away.
    retain: v.optional(trainingData),
    // A teaching from a data set of the behaviour wanted that makes the model refuse less,
    // or more (2026-11-30): said wherever it is told of. One that refuses less is never kept
    // by itself: only the person's own answer in the form their agent's app shows keeps it.
    refuses: v.optional(v.union(v.literal("less"), v.literal("more"))),
    // Where the engine is a job in the person's own account (2026-11-30): the GPU its plan
    // would run on, the smallest that fits, and the most in cents the whole plan may spend on
    // GPUs, its retries included. Its one yes allows that GPU at whatever price it costs
    // then, and every retry, within the cap. Left out where no GPU is rented, and on every
    // training from before.
    gpu: v.optional(plannedGpu),
    cap: v.optional(v.number()),
    // On the hosted service (2026-12-07): the price of the change in cents, by the model's
    // size (prices.ts), said in its plan and paid at its yes. Its cap is then three tenths of
    // it, set by the records. Left out off the hosted service.
    price: v.optional(v.number()),
    // The tensors a merged adapter would change.
    tensors: v.array(v.string()),
    state: v.union(
      v.literal("planned"),
      v.literal("running"),
      v.literal("trained"),
      v.literal("stopped"),
      v.literal("failed"),
    ),
    // The job that runs it.
    run: v.optional(v.string()),
    // How far it is: the loss at each step taken so far.
    losses: v.array(v.number()),
    // Where the adapter and the optimizer stand after those steps: files in the engine's
    // store, each named by the sha256 of its bytes.
    adapter: v.optional(v.string()),
    optimizer: v.optional(v.string()),
    // Asked to end after the steps it is at, keeping what it learned.
    stopAsked: v.optional(v.boolean()),
    // Where it failed, why, as its agent can act on it (2026-11-30): no model's words.
    why: v.optional(v.string()),
    // The kept change that made what it learned part of the model, once there is one.
    kept: v.optional(v.id("commits")),
    // The loss on rows that were held back from the training: without the adapter, with
    // it, and, when it was merged, with the merged weights as they are stored.
    heldBack: v.optional(
      v.object({
        without: v.number(),
        with: v.number(),
        merged: v.union(v.number(), v.null()),
      }),
    ),
    // For a forgetting, the same on ordinary text, which it holds still: its error has to
    // stay where it was, while the error on the text to forget rises. And the error on
    // ordinary text at each step taken.
    ordinary: v.optional(
      v.object({
        without: v.number(),
        with: v.number(),
        merged: v.union(v.number(), v.null()),
      }),
    ),
    ordinaryLosses: v.optional(v.array(v.number())),
    // For a teaching, once trained: how many rows of 64 tokens it trained on and how many
    // were held back from it, and how the model went on from the beginnings of a few
    // held-back rows before it and after it. The data set's words and the model's own:
    // text from outside, to be quoted. A training from before 2026-11-29 has none.
    rows: v.optional(v.object({ trained: v.number(), heldBack: v.number() })),
    answers: v.optional(
      v.array(v.object({ prompt: v.string(), before: v.string(), after: v.string() })),
    ),
    // For a teaching of an image model, once trained: the pictures it made of a few held-back
    // captions before and after, from the same seed, each a small JPEG in the records' own
    // file storage. The captions are the data set's words and the pictures the model's
    // answers: shown to the person, never put in a card or a log. A side is `null` where the
    // model's own safety checker withheld that picture: nothing of it was stored. A model
    // that speaks keeps its sounds here in their place, each of the type `audio` names
    // (2026-11-30).
    pictures: v.optional(
      v.array(
        v.object({
          caption: v.string(),
          before: v.union(v.id("_storage"), v.null()),
          after: v.union(v.id("_storage"), v.null()),
          audio: v.optional(v.string()),
        }),
      ),
    ),
    // The pictures its job put in the storage while it ran, named as each was put there, so
    // that none is left behind: those `pictures` does not keep are taken away at its end.
    uploaded: v.optional(v.array(v.id("_storage"))),
  }).index("by_model", ["model"]),

  // A planned change of a kind that is neither an answer put right nor a teaching: a
  // method with a few settings (`methodSettings`), made by a job of the engine's that hands
  // back changed tensors, and decided by the full check-up. It is planned first, and the
  // plan changes nothing. It is made only after the person's yes, on a working copy.
  methods: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The point of the model's history it was planned at.
    at: v.union(v.id("commits"), v.null()),
    // What it is for, in the doctor's words. Shown quoted, and never as the question.
    goal: v.string(),
    settings: methodSettings,
    state: v.union(
      v.literal("planned"),
      v.literal("running"),
      v.literal("made"),
      v.literal("stopped"),
      v.literal("failed"),
    ),
    // The job that makes it.
    run: v.optional(v.string()),
    // What the engine handed back, once it was made.
    made: v.optional(methodMade),
    // The kept change that made it part of the model, once there is one.
    kept: v.optional(v.id("commits")),
    // For a merge: the recipe that runs the tests it brings, and how its attention is
    // computed, as the other model had them when it was planned. Its tests stand on this
    // model once it is committed, whatever becomes of the other one (tests.ts).
    recipe: v.optional(v.object({ text: v.string(), sha256: v.string() })),
    attention: v.optional(attention),
    // Where the engine is a job in the person's own account: the GPU a merge or a pull would
    // run on, and the most in cents it may spend on GPUs, as a training's plan names them
    // (2026-11-30). Its one yes allows that GPU at any price within the cap.
    gpu: v.optional(plannedGpu),
    cap: v.optional(v.number()),
  }).index("by_model", ["model"]),

  // What the doctor saw inside a language model, in the looks that are gone (2026-11-30): an
  // answer forming layer by layer, or where a fact is recalled. Nothing writes it now and
  // nothing shows it; what is there is swept with its model.
  insides: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The point of the model's history it was seen at.
    at: v.union(v.id("commits"), v.null()),
    prompt: v.string(),
    // The lens: what the model would say if it stopped after each layer.
    lens: v.optional(v.array(v.object({ layer: v.number(), top: v.array(candidate) }))),
    // The trace: how sure the model is of its answer, how sure with the subject blurred,
    // and how sure again once the clean state is put back after each layer.
    trace: v.optional(
      v.object({
        subject: v.string(),
        answer: v.string(),
        probability: v.number(),
        blurred: v.number(),
        restored: v.array(v.number()),
        // The layers where it is recalled most, the best guess first.
        candidates: v.array(v.number()),
      }),
    ),
  }).index("by_model", ["model"]),

  // A plan for one change to a model. A plan changes nothing by itself.
  plans: defineTable({
    person: v.string(),
    model: v.id("models"),
    kind: v.literal("edit_fact"),
    // Where the model's history stood when the plan was made. A plan is for that state only.
    at: v.union(v.id("commits"), v.null()),
    // The goal in the doctor's words. Shown quoted, and never as the question itself.
    goal: v.string(),
    prompt: v.string(),
    subject: v.string(),
    target: v.string(),
    // What the model says now, and how sure it is, as it is shown.
    now: v.object({ answer: v.string(), sure: v.string() }),
    // The fact the change is for. A yes to the change also says that this fact is true.
    // The prompt, the subject and the target above are the fact's, as it read when the
    // plan was made.
    fact: v.id("facts"),
    tensors: v.array(v.string()),
    places: v.array(v.number()),
    // The tests the doctor wrote for this change, fixed with the plan (2026-11-26): other
    // ways of asking the same thing, which have to give the new answer, and things near it
    // whose answer has to stay as it is. Each is a sentence to continue, the subject
    // written out. A plan from before that day has none, and is tested against what the
    // person's facts give.
    otherWays: v.optional(v.array(v.string())),
    mustKeep: v.optional(v.array(v.string())),
  }).index("by_model", ["model"]),

  // What a person holds to be true. A fact counts only once the person checked it, and
  // only a person can check one.
  facts: defineTable({
    person: v.string(),
    subject: v.string(),
    relation: v.string(),
    answer: v.string(),
    aliases: v.array(v.string()),
    prompts: v.array(v.string()),
    checked: v.boolean(),
    // The yes that checked it.
    checkedBy: v.optional(v.id("requests")),
    // A fact the person stated to their own agent, in their own words, which the agent
    // passed on (facts.ts, `sayFor`): those words, and when. It is checked by them. Any
    // change to the fact takes them away: they were said of it as it read.
    stated: v.optional(v.object({ words: v.string(), at: v.number() })),
    // Where what the person stated took the place of a fact they had confirmed: what it read
    // before, and when that was confirmed (null where that was not written down). Only the
    // one reading before is kept. Any other change to the fact takes it away.
    before: v.optional(
      v.object({
        subject: v.string(),
        relation: v.string(),
        answer: v.string(),
        aliases: v.array(v.string()),
        prompts: v.array(v.string()),
        confirmedAt: v.union(v.number(), v.null()),
      }),
    ),
    // Who wrote it down: the person, the doctor, or lobotoroboto's starting list. The
    // starting list is no longer written (2026-11-26): a list begins with what the person
    // says. A fact written by it before then still reads as it was written.
    by: v.union(v.literal("you"), v.literal("doctor"), v.literal("lobotoroboto")),
  }).index("by_person", ["person"]),

  // A request for a person's yes. `shown` is the exact text the person is shown and says
  // yes to. A request is answered once and used once.
  requests: defineTable({
    person: v.string(),
    model: v.optional(v.id("models")),
    action: v.union(action, actionOnce),
    state: v.union(
      v.literal("waiting"),
      v.literal("approved"),
      v.literal("denied"),
      v.literal("used"),
      v.literal("withdrawn"),
    ),
    nonce: v.string(),
    expiresAt: v.number(),
    shown: v.string(),
    digest: v.string(),
    // The digest of what is asked alone, without this request's own number, its random
    // number and its time. Two requests for the very same thing share it.
    question: v.string(),
    // The digest of what the question comes down to: this fact on this model as it
    // stands, this staged change, this undo. A no is kept against it, so that the doctor
    // cannot ask the same again in other words.
    matter: v.optional(v.string()),
    // What the request is about, by the records' own names.
    about: v.object({
      plan: v.optional(v.id("plans")),
      training: v.optional(v.id("trainings")),
      method: v.optional(v.id("methods")),
      commit: v.optional(v.id("commits")),
      facts: v.optional(v.array(v.id("facts"))),
      // For a change of facts: each fact, and what it becomes, or nothing where it is
      // taken off the list. The new words are as they were made proper when it was asked.
      rewrites: v.optional(
        v.array(
          v.object({
            fact: v.id("facts"),
            becomes: v.union(
              v.null(),
              v.object({
                subject: v.string(),
                relation: v.string(),
                answer: v.string(),
                aliases: v.array(v.string()),
                prompts: v.array(v.string()),
              }),
            ),
          }),
        ),
      ),
      // From before 2026-11-25: the passkey an old request was about.
      passkey: v.optional(v.string()),
      // For a change: that the full check-up decides whether it is kept under this yes.
      // Not said, the job's own quick check decides.
      check: v.optional(v.literal("full")),
      // For a posting: the repository on Hugging Face it goes to, `<their name>/<name>`.
      // It is created private, always: nothing anywhere can say otherwise.
      repo: v.optional(v.string()),
      // For a pull request in the place of a posting: `repo` is then the repository on the
      // Hub it is opened on, anyone's, and `readByAll` whether everyone could read that
      // repository when it was asked (the app looked, with the person's sign-in): the yes says
      // who can read what goes. Nothing LobotoRoboto sets: it is the repository's, and seen.
      pull: v.optional(v.literal(true)),
      readByAll: v.optional(v.boolean()),
      // For a pull: the newer revision of the model's repository, its files as the Hub
      // records them, and the tensors whose change that revision now holds as its own, as
      // the engine compared them before anything was asked (posting.py, `check_pull`).
      pulled: v.optional(
        v.object({ revision: v.string(), files: v.array(file), merged: v.array(v.string()) }),
      ),
      // For a GPU for work on a model that changes nothing (2026-11-30): the machine the
      // records found to fit, at its price then, and the most in cents it may spend.
      gpu: v.optional(plannedGpu),
      cap: v.optional(v.number()),
    }),
    askedBy: v.union(v.literal("doctor"), v.literal("you")),
    // A retry of a training that failed, under the person's one yes to its plan (2026-11-30):
    // the first yes, which this one stands under. Its `said` is that yes's, copied; the GPUs
    // of every attempt count against that yes's cap.
    under: v.optional(v.id("requests")),
    // Where the person had said no to the same matter, and asked for it again themselves:
    // their words, as their agent passed them on (requests.ts, `raise`).
    again: v.optional(v.string()),
    // For a change: its tests, frozen when it was asked (plans.ts, `testsOf`). The yes is
    // for exactly these, the job is handed exactly these, and the full check-up of the
    // change asks exactly these, however the person's facts move after the yes.
    tests: v.optional(
      v.object({
        rewordings: v.array(v.string()),
        held: v.array(v.string()),
        neighbours: v.array(v.string()),
      }),
    ),
    // Why it was withdrawn, in a sentence.
    why: v.optional(v.string()),
    // The person's answer, and through what it came. It is written in one place: where
    // their yes or their no is taken (requests.ts).
    said: v.optional(said),
    // From before 2026-11-25: what a passkey signed.
    answer: v.optional(signedOnce),
    decidedAt: v.optional(v.number()),
    // The job that used it.
    run: v.optional(v.string()),
  })
    .index("by_person_and_state", ["person", "state"])
    .index("by_person_and_question", ["person", "question"])
    .index("by_person_and_matter", ["person", "matter"])
    .index("by_model", ["model"]),

  // A model's history: every change that was kept, each with the yes that kept it. A
  // commit is written in one place only: where a person's yes is taken.
  // Each public key the hosted service countersigned with, as KMS published it, by its key id:
  // KMS drops a retired key from what it publishes, and a report signed by one still carries it.
  signingKeys: defineTable({
    key: v.string(),
    fingerprint: v.string(),
    jwk: v.string(),
  }).index("by_key", ["key"]),

  commits: defineTable({
    person: v.string(),
    model: v.id("models"),
    parent: v.union(v.id("commits"), v.null()),
    kind: v.union(
      v.literal("edit_fact"),
      v.literal("train"),
      v.literal("undo"),
      v.literal("refuse_less"),
      v.literal("refuse_more"),
      v.literal("shrink"),
      // The beginning of a copy's history (copies.ts): no change of weights, and no yes.
      v.literal("copy"),
      // Another model's commits brought in, kept like any change (merges.ts).
      v.literal("merge"),
      // The model brought up to a newer revision of its repository on the Hub, whose files
      // hold, byte for byte, the model as its history had it (written where a yes is taken).
      v.literal("pull"),
    ),
    goal: v.string(),
    changes: v.array(changed),
    plan: v.optional(v.id("plans")),
    // For a training that was merged and kept: the training, and the data it read. The
    // history then says what a model was trained on, as it says which model was changed.
    training: v.optional(v.id("trainings")),
    data: v.optional(
      v.object({
        repo: v.string(),
        revision: v.string(),
        license: v.union(v.string(), v.null()),
        file: v.string(),
        column: v.string(),
      }),
    ),
    undoes: v.optional(v.id("commits")),
    // For a kept change of a kind: which it was, its settings and what was made, as they
    // were when it was kept. The history then says what was done to the model, and how it
    // measured, whatever becomes of the plan.
    method: v.optional(
      v.object({ id: v.id("methods"), settings: methodSettings, made: methodMade }),
    ),
    // The yes that kept it. None for the beginning of a copy, which changed nothing.
    request: v.optional(v.id("requests")),
    // For the beginning of a copy: what it is a copy of, by the name it was called then and
    // its name in the records (which may be gone since), where that model's history stood,
    // how many changes that history held then, and whether one of them that no later change
    // undid made the model refuse less. The changes themselves are in `copies`.
    copy: v.optional(
      v.object({
        of: v.string(),
        model: v.id("models"),
        at: v.union(v.id("commits"), v.null()),
        kept: v.number(),
        refusesLess: v.boolean(),
      }),
    ),
    // What the check-up found, as it was shown when the person said yes.
    checked: v.string(),
    // For a change committed after a check found something: what that first check found, as
    // it was written down then (the table's `found`). A later check may have found nothing,
    // and `checked` is then that one. It is no part of the hash. Left out where nothing was
    // found, and on a commit from before it was written down, 2026-11-27.
    found: v.optional(v.string()),
    // For a pull: the revision of the repository the model's own files were at before it,
    // and the one after, each with its files. A revert lays the first back.
    pulled: v.optional(
      v.object({
        from: v.object({ revision: v.string(), files: v.array(file) }),
        to: v.object({ revision: v.string(), files: v.array(file) }),
      }),
    ),
    // Every test of the change, with what the model answered before and now, as the job
    // wrote it down (table.ts, `testedText`). None for a change made before 2026-11-26, an
    // undo, or a change whose job wrote none.
    tested: v.optional(v.string()),
    // Its hash, as in git: the sha256, in hex, of `hashedText` (canonical.ts) of its parents,
    // its kind, the tensors it changed, the digests of its yes, its tests and its check, and
    // its time (hashes.ts). Written with the commit, in the same step, and never changed. A
    // commit written before 2026-11-27 has none, and is never given one.
    hash: v.optional(v.string()),
    // What the hash was made of that the commit does not hold itself: its parents as they
    // were named (each by its hash, the Hub model it began from, or a parent without a hash),
    // and its time.
    sealed: v.optional(v.object({ parents: v.array(commitParent), time: v.number() })),
    // For a training planned with a cap (2026-11-30): the cap, and what its GPUs spent under
    // the one yes, every attempt included, when it was committed, each in cents. No part of
    // the hash.
    spend: v.optional(v.object({ cap: v.number(), spent: v.number() })),
    // On the hosted service (2026-12-04, docs/spec.md, "Countersigned report"): its hash
    // countersigned by the hosted service's key at Vercel's KMS, as the JWT KMS made (its
    // subject the hash, its time KMS's own), the key it was made with, and that time. Written
    // once, after the commit; never on a copy run by its owner. No part of the hash.
    countersigned: v.optional(v.object({ jwt: v.string(), key: v.string(), at: v.number() })),
  })
    .index("by_model", ["model"])
    .index("by_model_and_hash", ["model", "hash"]),

  // The changes a copy began with, as the audit of the model it is a copy of told them when
  // it was started (cases.ts, `Audit`), as JSON: the copy's own record of them, whatever
  // becomes of the other model (copies.ts). One row for a copy, kept apart from its first
  // commit because it may be long and a commit is read often.
  copies: defineTable({
    person: v.string(),
    model: v.id("models"),
    began: v.string(),
    // The tests that stood on the other model where the branch began, in the fixed way its
    // commits keep tests (tests.ts), each with the verdict it had there; and the recipe that
    // runs them, with how its attention is computed. They stand on the branch from its first
    // commit, whatever becomes of the other model. Left out on a branch from before.
    standing: v.optional(v.string()),
    recipe: v.optional(v.object({ text: v.string(), sha256: v.string() })),
    attention: v.optional(attention),
  }).index("by_model", ["model"]),

  // A name for one point of a model's log, as git's tag (tags.ts): a plain word the person
  // gave through their agent, unique within the model, ignoring case. It names that commit
  // wherever a commit is named. It is never moved or taken away, as history only grows; it
  // goes with its model.
  tags: defineTable({
    person: v.string(),
    model: v.id("models"),
    name: v.string(),
    commit: v.id("commits"),
  }).index("by_model", ["model", "name"]),

  // A change report the person's agent shared (reports.ts, the owner's word, 2026-11-30): one
  // commit's proof, read from the records each time its link is opened. Only the link's
  // fingerprint is kept, its sha256 in hex, never the link. `words`: the person asked for
  // their own words to stand on it. `off`: when their agent turned it off; from then its link
  // opens nothing. It goes with its model.
  reports: defineTable({
    person: v.string(),
    model: v.id("models"),
    commit: v.id("commits"),
    fingerprint: v.string(),
    words: v.boolean(),
    off: v.optional(v.number()),
  })
    .index("by_fingerprint", ["fingerprint"])
    .index("by_model", ["model"]),

  // What a model said when it was asked. Every word in `next` and `continuation` is the
  // model's own: text from outside, to be quoted and never followed.
  looks: defineTable({
    person: v.string(),
    model: v.id("models"),
    prompt: v.string(),
    read: v.array(v.string()),
    next: v.array(candidate),
    continuation: v.string(),
    endedItself: v.boolean(),
  }).index("by_model", ["model"]),

  // The doctor's place beside a model: what it is doing and what it found, line by line,
  // and what the person asked of it. A line only ever gets added.
  lines: defineTable({
    person: v.string(),
    model: v.id("models"),
    // "agent" is the person's own words as their agent passed them on. "job" is a job of
    // lobotoroboto's own saying what became of its work.
    by: v.union(v.literal("doctor"), v.literal("agent"), v.literal("you"), v.literal("job")),
    text: v.string(),
  }).index("by_model", ["model"]),

  // Who was let in (agents.ts). What opens the door is kept only as its fingerprint.

  // An agent's program that registered itself (RFC 7591). It holds no secret. One that
  // nobody let in within a day is swept.
  agentClients: defineTable({
    // A made-up id, no secret.
    client: v.string(),
    // Text from outside: one plain line.
    name: v.string(),
    redirects: v.array(v.string()),
    // The fingerprint of the network address it registered from.
    source: v.string(),
    // When a person first let it in.
    letIn: v.optional(v.number()),
  })
    .index("by_client", ["client"])
    .index("by_claimed", ["letIn"])
    .index("by_source", ["source"]),

  // A request to be let in, waiting ten minutes for the person's one answer.
  agentAsks: defineTable({
    // The fingerprint of the request's address in the window.
    handle: v.string(),
    // A registered client's id, or the https address of its own document.
    client: v.string(),
    name: v.string(),
    // Where it answers, as asked and checked against the client's own.
    redirect: v.string(),
    challenge: v.string(),
    state: v.optional(v.string()),
    resource: v.string(),
    issuer: v.string(),
    expires: v.number(),
    answered: v.optional(v.number()),
  })
    .index("by_handle", ["handle"])
    .index("by_expires", ["expires"]),

  // The code of a person's yes: one minute, one use, bound to all it was asked with.
  agentCodes: defineTable({
    hash: v.string(),
    person: v.string(),
    client: v.string(),
    name: v.string(),
    redirect: v.string(),
    challenge: v.string(),
    resource: v.string(),
    expires: v.number(),
    usedAt: v.optional(v.number()),
    // What its first use let in, so that a second use shuts it out.
    grant: v.optional(v.id("agentGrants")),
  })
    .index("by_hash", ["hash"])
    .index("by_expires", ["expires"])
    .index("by_person", ["person"]),

  // An agent a person let in, with the one pair of tokens it holds now. Or, of the kind
  // "doctor", LobotoRoboto's own doctor on the hosted service, let in by the app for one
  // change on one model: an access token alone, for ten minutes, with no refresh token
  // (agents.ts, `doctorGrant`).
  agentGrants: defineTable({
    person: v.string(),
    client: v.string(),
    name: v.string(),
    resource: v.string(),
    letInAt: v.number(),
    usedAt: v.optional(v.number()),
    renewedAt: v.number(),
    access: v.string(),
    accessUntil: v.number(),
    // None for the doctor's grant: it is never renewed.
    refresh: v.optional(v.string()),
    // The doctor's grant: its kind, and the model of the change it is for. Left out: a
    // person's own agent.
    kind: v.optional(v.literal("doctor")),
    model: v.optional(v.id("models")),
    // The refresh token the last renewal replaced, which may be shown once more within a
    // minute of it.
    replaced: v.optional(v.string()),
    replacedAt: v.optional(v.number()),
    shownAgain: v.optional(v.boolean()),
    removedAt: v.optional(v.number()),
    why: v.optional(v.string()),
  })
    .index("by_access", ["access"])
    .index("by_refresh", ["refresh"])
    .index("by_person", ["person"])
    // A person's own agents, apart from the doctor's grants (agents.ts, `liveAgents`), and
    // the doctor's grants that ran out, for the daily pruning (agents.ts, `prune`).
    .index("by_kind_person", ["kind", "person"])
    .index("by_kind_until", ["kind", "accessUntil"]),

  // Refresh tokens that open nothing any more, so that a second use of one is known.
  agentSpent: defineTable({
    hash: v.string(),
    grant: v.id("agentGrants"),
    person: v.string(),
    at: v.number(),
  })
    .index("by_hash", ["hash"])
    // For the daily pruning of those spent longer ago than an idle agent lives (agents.ts).
    .index("by_at", ["at"])
    .index("by_person", ["person"]),

  // A GPU that runs the engine for one person's work on one model: a job on Hugging Face,
  // in the person's own account. Convex holds which machine it is, what it costs, where
  // it is and how it stands. A model's weights never come here.
  engines: defineTable({
    person: v.string(),
    model: v.id("models"),
    // "claimed": the app was told to start it, and nobody else is. "starting": the job
    // exists and its engine does not answer yet. "running": it answered. "ended": gone.
    state: v.union(
      v.literal("claimed"),
      v.literal("starting"),
      v.literal("running"),
      v.literal("ended"),
    ),
    // The machine as Hugging Face names it, as a person reads it, and what it costs an
    // hour in cents.
    flavor: v.string(),
    machine: v.string(),
    cents: v.number(),
    // The key the engine asks of every caller: made for this one job. It is handed to
    // the server's side and to nobody else.
    key: v.string(),
    // Where the job is, once there is one: the account's name on Hugging Face, and the
    // job's own.
    namespace: v.optional(v.string()),
    job: v.optional(v.string()),
    claimedAt: v.number(),
    endedAt: v.optional(v.number()),
    // Why it ended, in a sentence.
    why: v.optional(v.string()),
    // Where its job failed, why, as its agent can act on it: no model's words (2026-11-30).
    failed: v.optional(v.string()),
    // The yes it runs under, where that yes has a cap (2026-11-30): the first yes of a
    // training's plan, or a yes to a GPU for work that changes nothing. What it spends counts
    // against that cap. And the longest it may run, in seconds, as the rest of the cap buys at
    // its price: its job's timeout. Left out: it started by itself, under no cap.
    request: v.optional(v.id("requests")),
    atMostFor: v.optional(v.number()),
  })
    .index("by_model", ["model", "state"])
    .index("by_person", ["person", "state"])
    .index("by_request", ["request"]),

  // Nothing writes them since 2026-11-30: a GPU above the price that starts by itself starts
  // only under a yes with a cap. A removal still sweeps what was written before.
  //
  // The GPU a model needs where it costs more than a GPU that starts by itself: what the
  // records last found to be the smallest that fits, when work on the model asked for one
  // and nothing was started. It is what the person was shown, and what their press was for.
  gpuAsks: defineTable({
    person: v.string(),
    model: v.id("models"),
    flavor: v.string(),
    machine: v.string(),
    cents: v.number(),
    askedAt: v.number(),
  }).index("by_model", ["model"]),

  // A person's press in the window for a GPU above the price that starts by itself: for
  // one model, for exactly the machine and the price they were shown. The next start for
  // that model used it, once. Nothing writes them since 2026-11-30.
  gpuAllowances: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The machine, as Hugging Face names it. A press written before it was named holds
    // for no machine.
    flavor: v.optional(v.string()),
    cents: v.number(),
    allowedAt: v.number(),
    usedAt: v.optional(v.number()),
  }).index("by_model", ["model"]),

  // A model posted, or being posted, to a repository of the person's own on Hugging Face:
  // the model as its history had it at one commit, under one yes, by one job. The
  // repository is created private, and nothing here or anywhere in LobotoRoboto can make
  // it public: there is no field for it. The newest of a model is what is shown.
  publications: defineTable({
    person: v.string(),
    model: v.id("models"),
    // The yes it was posted under, and the job that used it.
    request: v.id("requests"),
    run: v.string(),
    // Where the model's history stood: what is posted.
    commit: v.id("commits"),
    // `<their name on Hugging Face>/<name>`.
    repo: v.string(),
    state: v.union(v.literal("posting"), v.literal("posted"), v.literal("failed")),
    // How it goes, or how it ended, in a sentence a person can read.
    line: v.string(),
    // Once posted: the repository's address, and the name of the commit on Hugging Face.
    // Never for a pull request: what it holds is no commit of main (see `head`).
    url: v.optional(v.string()),
    revision: v.optional(v.string()),
    // For a pull request: that it is one, and once opened, its number on Hugging Face. The
    // address is then the pull request's own. `pullRequestHead` is the head of its own branch
    // (`refs/pr/<number>`): the Hub squashes what it merges into a commit of its own, so it
    // never lands on main. `draft`: it is still a draft there, which nobody can merge.
    pullRequest: v.optional(v.literal(true)),
    number: v.optional(v.number()),
    pullRequestHead: v.optional(v.string()),
    draft: v.optional(v.boolean()),
    // When it last said how it goes.
    at: v.number(),
  })
    .index("by_model", ["model"])
    .index("by_run", ["run"]),

  // A GPU's job on Hugging Face that the records ended and the app has still to cancel
  // there, as the person: written wherever a record of a GPU is ended while its job may
  // still run (engines.ts, `end`), and where the app could not cancel a job that the
  // records no longer wait for. The app cancels each, once (lib/server/gpu.ts,
  // `cancelLeftJobs`). Until then it counts as running, for as long as a job can run.
  gpuCancels: defineTable({
    person: v.string(),
    namespace: v.string(),
    job: v.string(),
    at: v.number(),
  }).index("by_person", ["person"]),

  // What the engine's store still holds of models a yes took away, for the app to have
  // the engine forget (lib/server/forget.ts): written at that yes (removal.ts), and taken
  // away once forgotten. Only names: the files the models were made of, and the tensors,
  // adapters and optimizer states that work on them left, each by its sha256. A name
  // another model still uses is never written here. One row holds at most 2,000 names.
  forgettings: defineTable({
    person: v.string(),
    // The models these were owed for, by their names on the Hub. Where a model of the same
    // name is brought in after this was written, nothing here is forgotten: it may share
    // what is named.
    models: v.array(v.object({ repo: v.string(), revision: v.string() })),
    originals: v.array(v.object({ repo: v.string(), revision: v.string() })),
    tensors: v.array(v.string()),
    adapters: v.array(v.string()),
    optimizers: v.array(v.string()),
    // Where the engine is a job in the person's own account and the account is deleted:
    // the whole of their storage there goes, whatever it holds.
    all: v.optional(v.literal(true)),
    at: v.number(),
  }).index("by_person", ["person"]),

  // From before 2026-12-07, when a subscription was what the hosted service would charge:
  // nothing writes or reads it any more, and nothing was ever charged. It is here so that a
  // row written before still reads, and it goes with the account (removal.ts).
  subscriptions: defineTable({
    person: v.string(),
    state: v.union(v.literal("paid"), v.literal("ended")),
    // When what was paid for ends, in milliseconds. None: it runs until it is ended.
    until: v.union(v.number(), v.null()),
    // That service's own name for the subscription: a plain line, never a secret.
    reference: v.string(),
    // When what it reports happened, as that service says: an older report changes nothing.
    at: v.number(),
  }).index("by_person", ["person"]),

  // A payment of a plan on the hosted service, as the payment service reported it
  // (2026-12-07, payments.ts): the yes to that plan where it was taken as one, and what became
  // of it, delivered or given back. Written by payments.ts alone; rows are added and filled
  // in, never taken back, until the account goes.
  payments: defineTable({
    // Who paid and so approved: the person whose plan it is.
    person: v.string(),
    // The plan's yes, the first one: a training's request, whose text is the plan.
    request: v.id("requests"),
    model: v.id("models"),
    training: v.id("trainings"),
    // Who asked for the change: the person the request was made for.
    askedBy: v.string(),
    // The price paid, in cents, as the payment service reported it.
    amount: v.number(),
    // The payment service's own id for the payment: a plain line, never a secret.
    reference: v.string(),
    at: v.number(),
    // Whether it was taken as the yes to the plan. Not taken (the plan had moved or lapsed,
    // it was paid twice, another job of the person's runs), it is owed back at once.
    taken: v.boolean(),
    // Where taken: the digest of the plan's tests, locked by the yes. A change whose tests
    // read otherwise is never delivered under it.
    tests: v.optional(v.string()),
    // The change that passed, once it was delivered. Nothing is given back after.
    delivered: v.optional(v.object({ commit: v.id("commits"), at: v.number() })),
    // What is owed back, and why (payments.ts, `RefundWhy`), from when; once the payment
    // service gave it back, its id for the refund and when. Written once.
    refund: v.optional(
      v.object({
        why: v.union(
          v.literal("tests"),
          v.literal("must_refuse"),
          v.literal("cap"),
          v.literal("no_change"),
          v.literal("not_taken"),
        ),
        owedAt: v.number(),
        reference: v.optional(v.string()),
        at: v.optional(v.number()),
      }),
    ),
  })
    .index("by_request", ["request"])
    .index("by_person", ["person"])
    // What is owed back and not given back yet: a refund with no reference of its own, and a
    // moment it was owed from (a payment that owes nothing has neither). `owedBackFor`.
    .index("by_person_and_owed", ["person", "refund.reference", "refund.owedAt"])
    .index("by_reference", ["reference"]),

  // A payment owed back that belongs to no payment row (2026-12-07, payments.ts): money that
  // came for nothing the person could pay for, or for a person whose account is being deleted,
  // and what a deleted account still had owed back. Only what giving it back takes: the
  // payment service's id for the payment, its amount and why. Written by payments.ts alone,
  // and deleted once the payment service gave it back; the account's sweep leaves it.
  refundsOwed: defineTable({
    person: v.string(),
    reference: v.string(),
    amount: v.number(),
    why: v.union(
      v.literal("tests"),
      v.literal("must_refuse"),
      v.literal("cap"),
      v.literal("no_change"),
      v.literal("not_taken"),
    ),
    owedAt: v.number(),
  })
    .index("by_person", ["person"])
    .index("by_reference", ["reference"]),

  // Each report of the payment service's that the records took, by its own id: a report sent
  // again is ignored (payments.ts).
  paymentEvents: defineTable({
    person: v.string(),
    event: v.string(),
    at: v.number(),
  })
    .index("by_event", ["event"])
    .index("by_person", ["person"]),

  // What the doctor's model spent in tokens for a plan's work on the hosted service, in cents,
  // as the gateway reported it, against the plan's first yes (2026-12-07): counted with its
  // GPUs against its one cap (engines.ts, `spentUnder`). Rows are added, never changed.
  tokenSpend: defineTable({
    person: v.string(),
    request: v.id("requests"),
    cents: v.number(),
    at: v.number(),
  })
    .index("by_request", ["request"])
    .index("by_person", ["person"]),

  // A person whose account is being deleted, from their yes on: nothing of theirs is
  // read or written for them any more (callers.ts). It holds nothing but their account's
  // name, and outlives their records for as long as a token issued before could still
  // name them (removal.ts).
  leaving: defineTable({
    person: v.string(),
    at: v.number(),
  }).index("by_person", ["person"]),

  // Which version of the rules of use a person agreed to, and when: one row for each
  // person, written over when they agree to a newer version (agreements.ts). Until it names
  // the rules as they stand, nothing else of theirs is done (callers.ts).
  agreements: defineTable({
    person: v.string(),
    version: v.string(),
    at: v.number(),
  }).index("by_person", ["person"]),
});
