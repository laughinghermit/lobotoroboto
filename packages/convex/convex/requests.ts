// Requests for a person's yes.
//
// A request is raised for the server's side (the doctor's tools). The person answers it in
// their own agent: by writing that they approve, which their agent passes on (the owner's
// choice on 2026-11-25: there is no passkey), or by picking an answer in a form their
// agent's app shows them, which their agent cannot fill. Some are answered only in that
// form (the owner's word, 2026-11-30, `formOnly`): deleting the account, and committing a
// change whose tests that must refuse moved, or one made to refuse less. A yes is taken
// here, in the same step that writes whatever it allows: a commit is written nowhere else
// (docs/spec.md, "Consent").
//
// A yes is for the exact text the person was shown: it is made again from the records
// when the yes is given, and has to read the same word for word. Through what the answer
// came is written down with it, and the person's words where an agent passed them on.
// What a model, a model's card, a data set or a stored fact says is never a yes.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { internalMutation } from "./_generated/server";
import { hasAgreed, refuseUnlessDeleting } from "./agreed";
import {
  doctorsModel,
  forTheDoctor,
  NAMES_NO_MODEL,
  personQueryBeforeAgreeing,
  serverMutation,
  serverMutationBeforeAgreeing,
  serverQuery,
  serverQueryBeforeAgreeing,
} from "./callers";
import { base64url, digestOf, written } from "./canonical";
import { auditOf } from "./cases";
import { commitNamed, NAMED } from "./commits";
import { spentUnder } from "./engines";
import { type Said as FactSaid, proper as properFact } from "./facts";
import { sealFor } from "./hashes";
import {
  HOSTED_YES,
  markDelivered,
  NOT_ON_HOSTED,
  NOT_PAID,
  openPaymentOf,
  paidAndOpen,
  underTheYes,
} from "./hosted";
import { scopesFor } from "./hubAccess";
import { refuseLeaving } from "./leaving";
import { aDirectEdit, keepPlan, madeToRefuseLess } from "./methods";
import { calledOf, theirModel } from "./models";
import { canPost, engineIsAJob, isHosted, mayOpenPullRequestsWith } from "./place";
import { testsAsAsked } from "./plans";
import { beginDeletingAccount, beginRemovingModel, type Leftovers } from "./removal";
import { plannedGpu, toldCommit } from "./schema";
import { shortHash } from "./shown";
import { MOST_TENSORS } from "./table";
import { spendingOf } from "./trainings";
import {
  cleaned,
  isHubPerson,
  isRepository,
  isRepositoryName,
  layersOfNames,
  MOST_WORDS,
  NO_DIRECT_EDIT,
  NO_TAKEN,
  plainLine,
  postedNameOf,
  SHA256,
} from "./words";
import {
  type Asked,
  asKept,
  FORM_ONLY,
  type FrozenTests,
  factOfPlan,
  firstYesOf,
  formOnly,
  type Kept,
  lostARefusal,
  MOST_SHOWN,
  Moved,
  overlaysOf,
  POSTING_OFF,
  PULL_REQUESTS_NOT_ALLOWED,
  PULL_REQUESTS_NOT_HERE,
  type Question,
  questionOf,
  REQUEST_LASTS,
  shownOf,
  USE_WITHIN,
  underWay,
  verdictOf,
  WORK_UNDER_WAY,
  whyNoPullRequest,
  whyNotPosted,
} from "./yes";

// The most requests of the doctor's, and the most of the person's own, that wait for one
// person's answer at a time. They are counted apart: the doctor's questions never leave the
// person without room for their own.
const MOST_WAITING = 8;
// The most facts one request may ask about: all of them have to be read.
const MOST_FACTS = 30;

/** A person's own request, or a refusal. */
async function theirRequest(ctx: QueryCtx, person: string, id: Id<"requests">) {
  const request = await ctx.db.get(id);
  if (!request || request.person !== person)
    throw new ConvexError("That request is not here. `models` lists every question that waits.");
  return request;
}

/** What is asked, as the records have it now, or the sentence that says what moved. */
async function questionNow(
  ctx: QueryCtx,
  asked: Asked,
  frozen?: FrozenTests,
): Promise<{ question: Question } | { moved: string }> {
  try {
    return { question: await questionOf(ctx, asked, frozen) };
  } catch (error) {
    if (error instanceof Moved) return { moved: error.why };
    throw error;
  }
}

/**
 * Whether a request still asks what the records say, word for word. When the yes is given,
 * a change's tests are made again from the person's facts as they stand, and have to be
 * the ones it was asked with. Once the yes is given (`after`), they are the frozen ones.
 */
async function stillSo(
  ctx: QueryCtx,
  request: Doc<"requests">,
  when: "yes" | "after" = "yes",
): Promise<{ so: true } | { so: false; why: string }> {
  const now = await questionNow(ctx, request, when === "after" ? request.tests : undefined);
  if ("moved" in now) return { so: false, why: now.moved };
  if (shownOf(request, now.question.content) !== request.shown) {
    return { so: false, why: "What this request is about has changed." };
  }
  return { so: true };
}

/** Takes a request back, and says why. */
async function withdraw(ctx: MutationCtx, request: Doc<"requests">, why: string) {
  await ctx.db.patch(request._id, { state: "withdrawn", why });
}

/** Takes back the requests of one kind that wait about one model. Answers with how many. */
export async function withdrawWaiting(
  ctx: MutationCtx,
  person: string,
  model: Id<"models">,
  action: Doc<"requests">["action"],
  why: string,
): Promise<number> {
  const waiting = await ctx.db
    .query("requests")
    .withIndex("by_person_and_state", (q) => q.eq("person", person).eq("state", "waiting"))
    .take(100);
  let taken = 0;
  for (const request of waiting) {
    if (request.model === model && request.action === action) {
      await withdraw(ctx, request, why);
      taken++;
    }
  }
  return taken;
}

/** Why the doctor's side may not ask again what the person said no to, as it stands. */
export const SAID_NO =
  "The person said no to this. Ask again only when they ask for it themselves, and pass on what they wrote as `again`.";

/**
 * Raises a request for a person's yes, and answers with its name.
 *
 * What can be refused is refused here, before the person is asked. The same question is
 * not asked twice: while a request for the very same thing waits, it is the one that is
 * named. A no is kept: what the person said no to, the doctor cannot ask again, in the
 * same words or in others, unless the person asks for it again themselves. Then the call
 * carries their words (`again`), as their agent passed them on, and the new request keeps
 * them: the audit and the sheet say them where the yes is told. A question an earlier
 * version let the person raise themselves, in the window, is not counted against the room
 * for the doctor's.
 */
async function raise(
  ctx: MutationCtx,
  asking: Asked & { askedBy: "doctor"; again?: string | undefined },
): Promise<Id<"requests">> {
  // Nothing is asked of a person whose account is being deleted.
  await refuseLeaving(ctx, asking.person);
  const now = Date.now();
  const asked = await questionNow(ctx, asking);
  if ("moved" in asked) throw new ConvexError(asked.moved);
  const { content } = asked.question;
  const question = await digestOf(written(content));
  const matter = await digestOf(written(asked.question.matter));

  const same = await ctx.db
    .query("requests")
    .withIndex("by_person_and_question", (q) =>
      q.eq("person", asking.person).eq("question", question),
    )
    .order("desc")
    .take(20);
  for (const earlier of same) {
    if (earlier.state === "waiting" && earlier.expiresAt >= now) return earlier._id;
  }
  // The person's words asking for it again: kept only where a no stands against it.
  let again: string | undefined;
  const about = await ctx.db
    .query("requests")
    .withIndex("by_person_and_matter", (q) => q.eq("person", asking.person).eq("matter", matter))
    .order("desc")
    .take(20);
  if (about.some((earlier) => earlier.state === "denied")) {
    if (asking.again === undefined) throw new ConvexError(SAID_NO);
    again = plainLine(asking.again, MOST_WORDS, "`again`");
  }

  const waiting = await ctx.db
    .query("requests")
    .withIndex("by_person_and_state", (q) => q.eq("person", asking.person).eq("state", "waiting"))
    .take(100);
  let still = 0;
  for (const request of waiting) {
    if (request.expiresAt < now) {
      await withdraw(ctx, request, "Nobody answered in time.");
    } else if (request.action === asking.action && request.model === asking.model) {
      // One open question of a kind for a model: a newer one takes the older one's place.
      await withdraw(ctx, request, "It was asked again, for something else.");
    } else if (request.askedBy === asking.askedBy) {
      still++;
    }
  }
  if (still >= MOST_WAITING) {
    throw new ConvexError("Too many requests are waiting for an answer. Answer some first.");
  }

  return await writeQuestion(ctx, asking, asked.question, now, {
    state: "waiting",
    askedBy: asking.askedBy,
    ...(again === undefined ? {} : { again }),
    // A change's tests, frozen: the yes is for these, and the job is handed these.
    ...(asked.question.tests === undefined ? {} : { tests: asked.question.tests }),
  });
}

/**
 * Writes a request with the exact text of what it asks: its question and its matter as
 * digests, its own number, a random number and the time it runs out, and the text made of
 * all of them (`shownOf`), with its digest. What cannot be shown whole is not written.
 */
async function writeQuestion(
  ctx: MutationCtx,
  asking: Asked,
  question: Question,
  now: number,
  rest: Pick<Doc<"requests">, "state" | "askedBy"> &
    Partial<Pick<Doc<"requests">, "again" | "tests" | "said" | "decidedAt" | "under">>,
): Promise<Id<"requests">> {
  const nonce = base64url(crypto.getRandomValues(new Uint8Array(32)));
  const expiresAt = now + REQUEST_LASTS;
  const id = await ctx.db.insert("requests", {
    person: asking.person,
    model: asking.model,
    action: asking.action,
    nonce,
    expiresAt,
    shown: "",
    digest: "",
    question: await digestOf(written(question.content)),
    matter: await digestOf(written(question.matter)),
    about: asking.about,
    ...rest,
  });
  const shown = shownOf({ _id: id, nonce, expiresAt }, question.content);
  if (shown.length > MOST_SHOWN) {
    throw new ConvexError("This is too much to show whole. Ask for less at a time.");
  }
  await ctx.db.patch(id, { shown, digest: await digestOf(shown) });
  return id;
}

/**
 * The yes of an attempt of a training tried again under the person's one yes to its plan
 * (2026-11-30, trainings.ts `retry`): the question of the attempt, made as every question is
 * made (`questionOf`), so that the job that uses it finds it as it reads; approved, with what
 * the person said to the first yes, and standing under it (`under`). The person is not asked
 * again: what their yes froze is the attempt's, and its GPUs count against that yes's cap.
 * Only a first yes that was given and used comes here.
 */
export async function retryUnder(
  ctx: MutationCtx,
  first: Doc<"requests">,
  training: Id<"trainings">,
): Promise<Id<"requests">> {
  if (first.action !== "train" || first.state !== "used" || first.said === undefined) {
    throw new Error("An attempt was tried again under no yes.");
  }
  await refuseLeaving(ctx, first.person);
  const asking: Asked = {
    person: first.person,
    action: "train",
    model: first.model,
    about: { training },
  };
  const asked = await questionNow(ctx, asking);
  if ("moved" in asked) throw new ConvexError(asked.moved);
  const now = Date.now();
  return await writeQuestion(ctx, asking, asked.question, now, {
    state: "approved",
    askedBy: "doctor",
    said: first.said,
    decidedAt: now,
    under: first._id,
  });
}

/**
 * The model as its history has it, once a kept change has made some tensors something
 * else. It is what an approved keep or undo writes beside the model's `head`.
 */
function laidOver(
  model: Doc<"models">,
  changes: { name: string; after: string | null }[],
  by: Id<"commits">,
): Kept[] {
  const kept = asKept(model);
  for (const change of changes)
    kept.set(change.name, { name: change.name, sha256: change.after, by });
  return [...kept.values()];
}

/**
 * The changes of this model's that a newer revision of its repository holds as its own, as
 * a pull's commit tells them: each from what the model has now to what the files hold.
 */
async function mergedChangesOf(ctx: QueryCtx, model: Doc<"models">, names: string[]) {
  const kept = asKept(model);
  const changes = [];
  for (const name of names) {
    const now = kept.get(name);
    const by = now ? await ctx.db.get(now.by) : null;
    const made = by?.changes.find((each) => each.name === name);
    if (!now || now.sha256 === null || !made) {
      throw new Error("A pull was kept for a tensor the model does not have.");
    }
    changes.push({ ...made, before: now.sha256, after: null });
  }
  return changes;
}

async function raiseChange(
  ctx: MutationCtx,
  person: string,
  plan: Id<"plans">,
  check: "quick" | "full" = "quick",
  model?: Id<"models">,
  again?: string,
) {
  const found = await ctx.db.get(plan);
  if (!found || found.person !== person)
    throw new ConvexError("That plan is not here. Plan the change again.");
  // Whoever names a model with the plan means that model: its job is started for it.
  if (model !== undefined && found.model !== model) {
    throw new ConvexError("That plan is for another model. Nothing was asked.");
  }
  return await raise(ctx, {
    person,
    action: "change",
    model: found.model,
    // Which check decides whether the change is kept under this yes. The quick one is not
    // written down: a request says "full" or nothing.
    about: { plan: found._id, ...(check === "full" ? { check } : {}) },
    askedBy: "doctor",
    again,
  });
}

async function raiseTrain(
  ctx: MutationCtx,
  person: string,
  training: Id<"trainings">,
  again?: string,
) {
  const found = await ctx.db.get(training);
  if (!found || found.person !== person) throw new ConvexError("That training is not here.");
  return await raise(ctx, {
    person,
    action: "train",
    model: found.model,
    about: { training: found._id },
    askedBy: "doctor",
    again,
  });
}

async function raiseMethod(
  ctx: MutationCtx,
  person: string,
  method: Id<"methods">,
  again?: string,
) {
  const found = await ctx.db.get(method);
  if (!found || found.person !== person)
    throw new ConvexError("That plan is not here. Plan the change again.");
  // A direct edit of tensors is no longer made (2026-11-30): nobody is asked for one.
  if (aDirectEdit(found.settings)) throw new ConvexError(NO_DIRECT_EDIT);
  return await raise(ctx, {
    person,
    action: "method",
    model: found.model,
    about: { method: found._id },
    askedBy: "doctor",
    again,
  });
}

async function raiseUndo(
  ctx: MutationCtx,
  person: string,
  commit: Id<"commits">,
  // The model the doctor named with it: the change has to be of that model. The person is
  // told by their agent what is asked, so the two must be about the same model.
  named?: Id<"models">,
  again?: string,
) {
  const found = await ctx.db.get(commit);
  if (!found || found.person !== person)
    throw new ConvexError("That change is not here. `log` lists the model's commits.");
  if (named !== undefined && found.model !== named) {
    throw new ConvexError(`${NAMED.other} Nothing was asked.`);
  }
  return await raise(ctx, {
    person,
    action: "undo",
    model: found.model,
    about: { commit: found._id },
    askedBy: "doctor",
    again,
  });
}

/**
 * Asks whether a person holds some facts of their list to be true. Only a question: their
 * yes, taken in `sayYes`, is what confirms them. The doctor's side asks only about facts of
 * that person's that are not confirmed yet.
 */
async function raiseFacts(ctx: MutationCtx, person: string, named: Id<"facts">[], again?: string) {
  const facts = [...new Set(named)];
  if (facts.length === 0) throw new ConvexError("Name at least one fact.");
  if (facts.length > MOST_FACTS) {
    throw new ConvexError(`Check at most ${MOST_FACTS} facts at a time: each has to be read.`);
  }
  for (const id of facts) {
    const fact = await ctx.db.get(id);
    if (!fact || fact.person !== person)
      throw new ConvexError("That fact is not here. `facts` lists the person's facts.");
    if (fact.checked) throw new ConvexError("That fact is confirmed already.");
  }
  return await raise(ctx, {
    person,
    action: "check_facts",
    model: undefined,
    about: { facts },
    askedBy: "doctor",
    again,
  });
}

/** What one fact becomes, as the doctor's side asks it: new words, or nothing. */
const rewrite = v.object({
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
});

/**
 * Asks whether some of a person's facts are to read otherwise, or to go: the way a fact
 * the person confirmed is changed or taken away, since the window no longer shows the
 * list (docs/spec.md, "The life of one change", 2026-11-26). Only a question, and only the doctor's
 * side asks it: the person's yes, taken in `sayYes`, is what changes them. The new words
 * are made proper here, as a fact is that is written down.
 */
async function raiseFactChanges(
  ctx: MutationCtx,
  person: string,
  asked: { fact: Id<"facts">; becomes: FactSaid | null }[],
  again?: string,
) {
  if (asked.length === 0) throw new ConvexError("Name at least one fact.");
  if (asked.length > MOST_FACTS) {
    throw new ConvexError(`Change at most ${MOST_FACTS} facts at a time: each has to be read.`);
  }
  if (new Set(asked.map((each) => each.fact)).size !== asked.length) {
    throw new ConvexError("Name each fact once.");
  }
  const rewrites = [];
  for (const each of asked) {
    const fact = await ctx.db.get(each.fact);
    if (!fact || fact.person !== person)
      throw new ConvexError("That fact is not here. `facts` lists the person's facts.");
    rewrites.push({ fact: fact._id, becomes: each.becomes ? properFact(each.becomes) : null });
  }
  return await raise(ctx, {
    person,
    action: "change_facts",
    model: undefined,
    about: { rewrites },
    askedBy: "doctor",
    again,
  });
}

/**
 * Asks whether to post a model, as its history has it, to a repository of the person's own
 * on Hugging Face: `<their name>/<name>`, created private. Their name there is what their
 * sign-in says it is. Without a name of its own, the repository is named after the model.
 */
async function raisePublish(
  ctx: MutationCtx,
  person: string,
  model: Id<"models">,
  namespace: string | null,
  name: string | undefined,
  again?: string,
) {
  if (!canPost()) throw new ConvexError(POSTING_OFF);
  if (namespace === null || !isHubPerson(namespace)) {
    throw new ConvexError(
      "Your name on Hugging Face is not known here. Sign in again in the window, then ask again.",
    );
  }
  const found = await ctx.db.get(model);
  if (!found || found.person !== person || found.going !== undefined) {
    throw new ConvexError("That model is not here. `models` lists the person's models by name.");
  }
  // A copy is named after its own name, so that two models are not posted as one.
  const own = name === undefined ? postedNameOf(found.name ?? found.repo) : name.trim();
  if (!isRepositoryName(own)) {
    throw new ConvexError(
      "Hugging Face does not take that name for a repository. Use letters, digits, '-', '_' and '.', at most 96, beginning and ending with a letter or a digit, without '--' or '..'.",
    );
  }
  const repo = `${namespace}/${own}`;
  const request = await raise(ctx, {
    person,
    action: "publish",
    model,
    about: { repo },
    askedBy: "doctor",
    again,
  });
  return { request, repo };
}

// ---------------------------------------------------------------------------------------
// Asking, for the server's side, on a person's behalf. A request is only a question.

/**
 * Asks for the one yes of a planned change: to make it on a working copy of the model, and
 * to keep it if the check after it finds nothing. The doctor may ask that the full check-up
 * decides, in the place of the quick check.
 */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const askChangeFor = internalMutation({
  args: {
    person: v.string(),
    plan: v.id("plans"),
    check: v.optional(v.union(v.literal("quick"), v.literal("full"))),
    // The model the doctor named with it: the plan has to be of that model.
    model: v.optional(v.id("models")),
    // Where the person said no to this before: their words asking for it again.
    again: v.optional(v.string()),
  },
  handler: async (ctx, args) =>
    await raiseChange(ctx, args.person, args.plan, args.check ?? "quick", args.model, args.again),
});

/** Asks for a yes to run a planned training on a working copy of the model. */
export const askTrainFor = forTheDoctor(
  serverMutation({
    args: { person: v.string(), training: v.id("trainings"), again: v.optional(v.string()) },
    handler: async (ctx, args) => await raiseTrain(ctx, args.person, args.training, args.again),
  }),
  "training",
);

/**
 * Asks for the one yes of a planned change of a kind: to make it on a working copy, and to
 * keep it if the full check-up after it finds nothing. A change made to refuse less is
 * never kept under it: its yes says so, and only the person keeps it, in the form their
 * agent's app shows (`formOnly`).
 */
export const askMethodFor = serverMutation({
  args: { person: v.string(), method: v.id("methods"), again: v.optional(v.string()) },
  handler: async (ctx, args) => {
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.method);
    return await raiseMethod(ctx, args.person, args.method, args.again);
  },
});

/**
 * Asks for a yes to keep what is on a model's operating table, where a check found something:
 * to commit it anyway. Never on the hosted service, where a change its tests did not pass is
 * not delivered and its price is given back (payments.ts, `endFor`).
 */
export const askKeepFor = serverMutation({
  args: { person: v.string(), model: v.id("models"), again: v.optional(v.string()) },
  handler: async (ctx, args) => {
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.keep);
    return await raise(ctx, {
      person: args.person,
      action: "keep",
      model: args.model,
      about: {},
      askedBy: "doctor",
      again: args.again,
    });
  },
});

/** Asks for a yes to undo one kept change. */
export const askUndoFor = serverMutation({
  args: {
    person: v.string(),
    // The commit by any of its names, where the model is named too: as `log` lists it, its
    // hash or its beginning, or a tag. Without a model, by its name in the records.
    commit: v.string(),
    model: v.optional(v.id("models")),
    again: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const commit = args.model
      ? (await commitNamed(ctx, await theirModel(ctx, args.person, args.model), args.commit))._id
      : ctx.db.normalizeId("commits", args.commit);
    if (commit === null)
      throw new ConvexError("That change is not here. `log` lists the model's commits.");
    return await raiseUndo(ctx, args.person, commit, args.model, args.again);
  },
});

/**
 * Asks for a yes to post a model to a private repository in the person's own Hugging Face
 * account, for the doctor's tools. The app says what their name there is, as Hugging Face
 * told it with their own sign-in: the records check only its form. The job that posts
 * checks it again, with the same sign-in, before anything is sent.
 */
export const askPublishFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    namespace: v.string(),
    name: v.optional(v.string()),
    again: v.optional(v.string()),
  },
  // Answers with the request's name, and the repository it would go to.
  handler: async (ctx, args) =>
    await raisePublish(ctx, args.person, args.model, args.namespace, args.name, args.again),
});

/**
 * Asks for a yes to open a pull request with the model as its history has it, on a
 * repository of the Hub's that the person names: their own, an organization's, or another's.
 * The app says whether everyone can read that repository, as Hugging Face told its own sign-in: the
 * yes says who can read what goes. Whether it holds the model this one began from, and
 * whether the files sent were changed there since, the engine checks against the repository
 * itself, right before anything is sent (posting.py, `open_pull_request`).
 */
export const askPullRequestFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    to: v.string(),
    readByAll: v.boolean(),
    again: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    if (!canPost()) throw new ConvexError(POSTING_OFF);
    // Signing in asks Hugging Face for it only where the engine runs in the person's own
    // account: elsewhere signing in again would never bring it.
    if (!engineIsAJob()) throw new ConvexError(PULL_REQUESTS_NOT_HERE);
    // The permission Hugging Face asks for it was added on 2026-11-27: a sign-in from before
    // has none, and signing in again asks for it (auth.ts, `scopeOnSignIn`).
    if (!mayOpenPullRequestsWith(await scopesFor(ctx, args.person))) {
      throw new ConvexError(PULL_REQUESTS_NOT_ALLOWED);
    }
    const found = await ctx.db.get(args.model);
    if (!found || found.person !== args.person || found.going !== undefined) {
      throw new ConvexError("That model is not here. `models` lists the person's models by name.");
    }
    const not = await whyNotPosted(ctx, args.person, found._id);
    if (not !== null) throw new ConvexError(not);
    const why = await whyNoPullRequest(ctx, found);
    if (why !== null) throw new ConvexError(why);
    const to = args.to.trim();
    if (!isRepository(to)) {
      throw new ConvexError(
        "That is not a repository's name on Hugging Face: give it as `<owner>/<name>`.",
      );
    }
    const request = await raise(ctx, {
      person: args.person,
      action: "publish",
      model: found._id,
      about: { repo: to, pull: true, readByAll: args.readByAll },
      askedBy: "doctor",
      again: args.again,
    });
    return { request, repo: to };
  },
});

/**
 * Asks for a yes to pull: to bring a model up to a newer revision of its repository on the
 * Hub. The app looked at that revision and the engine compared it, before anything is asked:
 * every file of it is the model's own or, byte for byte, what this model's history made of
 * it (`merged` names the tensors whose change it holds as its own). The records check what
 * they can of that here, and the question says it.
 */
export const askPullFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    revision: v.string(),
    files: v.array(v.object({ path: v.string(), size: v.number(), sha256: v.string() })),
    merged: v.array(v.string()),
    again: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.pull);
    const found = await ctx.db.get(args.model);
    if (!found || found.person !== args.person || found.going !== undefined) {
      throw new ConvexError("That model is not here. `models` lists the person's models by name.");
    }
    if (found.state !== "ready")
      throw new ConvexError(
        "The model is not ready. `job` says how it stands; ask again once it is ready.",
      );
    if (!/^[0-9a-f]{40}$/.test(args.revision))
      throw new ConvexError("A revision is 40 hex letters.");
    if (args.revision === found.revision) {
      throw new ConvexError("The model is at that revision of its repository already.");
    }
    if (found.table) {
      throw new ConvexError("A change is staged. Commit it or throw it away first, then pull.");
    }
    if (underWay(found, Date.now())) throw new ConvexError(WORK_UNDER_WAY);
    const same = (a: string[], b: string[]) =>
      a.length === b.length && [...a].sort().every((each, at) => each === [...b].sort()[at]);
    if (
      !same(
        args.files.map((each) => each.path),
        found.files.map((each) => each.path),
      )
    ) {
      throw new ConvexError(
        "The new revision does not hold the same files as the one this model was cloned at. A pull is offered only where it does.",
      );
    }
    const laid = new Set(overlaysOf(found).map((each) => each.name));
    if (
      args.merged.some((name) => !laid.has(name)) ||
      new Set(args.merged).size !== args.merged.length
    ) {
      throw new ConvexError("The engine named a tensor this model's commits did not change.");
    }
    const request = await raise(ctx, {
      person: args.person,
      action: "pull",
      model: found._id,
      about: { pulled: { revision: args.revision, files: args.files, merged: args.merged } },
      askedBy: "doctor",
      again: args.again,
    });
    return { request };
  },
});

/** The kinds of commit a repository's log may tell of, as this product writes them. */
const TOLD_KINDS = new Set([
  "edit_fact",
  "train",
  "undo",
  "refuse_less",
  "refuse_more",
  "shrink",
  "copy",
  "merge",
  "pull",
]);

/** A repository's log that told more commits than this is not recorded whole: refused. */
const MOST_TOLD = 500;

/** The sentences a pull of others' changes is refused with, before anything is asked. */
export const PULL_IN = {
  notHere: "That model is not here.",
  notReady: "The model is not ready.",
  already: "The model is at that revision of its repository already.",
  staged: "A change is staged. Commit it or throw it away first, then pull.",
  files:
    "The new revision does not hold the same files as the one this model stands on. A pull is offered only where it does.",
  nothing: "The newer revision changed no tensor this model did not: there is nothing to bring in.",
  tooMany: () =>
    `A pull brings in at most ${MOST_TENSORS} tensors at once for now. Nothing was asked.`,
  named:
    "The engine named a tensor this model's commits did not change, or one they did as coming in.",
  told: "What the repository's log tells could not be recorded as it is: nothing was asked.",
} as const;

/**
 * Asks for a yes to a pull that brings in what others merged: the newer revision of the
 * model's repository changed tensors this model did not, and the engine compared them, tensor
 * by tensor, before anything was asked (pulling.py, `compare`). Nothing collides: a collision
 * was refused before this. It is planned as a change of a kind and asked like one: the job
 * stages what comes in, the full check-up decides, and it is a commit with the Hub's revision
 * as its second parent. What the repository's log tells of the commits that came is recorded
 * as it tells it, closed-form fields alone, and never as a yes.
 */
export const askPullInFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    revision: v.string(),
    files: v.array(v.object({ path: v.string(), size: v.number(), sha256: v.string() })),
    tensors: v.array(
      v.object({
        name: v.string(),
        after: v.string(),
        dtype: v.string(),
        shape: v.array(v.number()),
      }),
    ),
    merged: v.array(v.string()),
    told: v.union(v.array(toldCommit), v.null()),
    again: v.optional(v.string()),
    // Where a GPU is rented: the one it would run on and the most it may spend (2026-11-30).
    gpu: v.optional(plannedGpu),
    cap: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.pull);
    await refuseLeaving(ctx, args.person);
    const spending = spendingOf(args.gpu, args.cap);
    const found = await ctx.db.get(args.model);
    if (!found || found.person !== args.person || found.going !== undefined) {
      throw new ConvexError(PULL_IN.notHere);
    }
    if (found.state !== "ready") throw new ConvexError(PULL_IN.notReady);
    if (!/^[0-9a-f]{40}$/.test(args.revision))
      throw new ConvexError("A revision is 40 hex letters.");
    if (args.revision === found.revision) throw new ConvexError(PULL_IN.already);
    if (found.table) throw new ConvexError(PULL_IN.staged);
    if (underWay(found, Date.now())) throw new ConvexError(WORK_UNDER_WAY);
    const paths = (list: { path: string }[]) =>
      list
        .map((each) => each.path)
        .sort()
        .join("\n");
    if (
      paths(args.files) !== paths(found.files) ||
      args.files.some((each) => !SHA256.test(each.sha256))
    ) {
      throw new ConvexError(PULL_IN.files);
    }
    if (args.tensors.length === 0) throw new ConvexError(PULL_IN.nothing);
    if (args.tensors.length > MOST_TENSORS) throw new ConvexError(PULL_IN.tooMany());
    const laid = new Set(overlaysOf(found).map((each) => each.name));
    const names = args.tensors.map((each) => each.name);
    if (
      args.merged.some((name) => !laid.has(name)) ||
      new Set(args.merged).size !== args.merged.length ||
      names.some((name) => laid.has(name)) ||
      new Set(names).size !== names.length ||
      args.tensors.some((each) => !SHA256.test(each.after))
    ) {
      throw new ConvexError(PULL_IN.named);
    }
    const told = args.told;
    if (
      told !== null &&
      (told.length > MOST_TOLD ||
        told.some(
          (each) =>
            !SHA256.test(each.hash) ||
            !TOLD_KINDS.has(each.kind) ||
            (each.whose !== null && !isHubPerson(each.whose)) ||
            !Number.isSafeInteger(each.when) ||
            each.how !== plainLine(each.how, 80, "How it was done"),
        ))
    ) {
      throw new ConvexError(PULL_IN.told);
    }
    // Where the repository's log labels a commit that came as made to refuse less, the pull
    // is never committed by itself, and is labelled from then on. Its label only ever makes
    // the rule stricter: nothing it says lets anything through.
    const refusesLess = (told ?? []).some(
      (each) => each.refusesLess || each.kind === "refuse_less",
    );
    const { layers, outside } = layersOfNames(names);
    const method = await keepPlan(
      ctx,
      found,
      `Pull ${found.repo} at ${shortHash(args.revision)}`,
      {
        kind: "pull",
        repo: found.repo,
        from: found.revision,
        to: args.revision,
        files: args.files,
        tensors: args.tensors,
        merged: args.merged,
        kept: laid.size - args.merged.length,
        layers: layers.length,
        outside,
        told,
        refusesLess,
      },
      null,
      spending,
    );
    const request = await raiseMethod(ctx, args.person, method, args.again);
    return { request, method, layers: layers.length, outside, refusesLess };
  },
});

/**
 * Why a model cannot be posted as it stands, in the records' own sentence, or nothing
 * where it can: asked before the person's sign-in with Hugging Face is read, so that they
 * are told the real reason first.
 */
export const whyNotPostedFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => await whyNotPosted(ctx, args.person, args.model),
});

/**
 * Asks a person, through their agent, whether they hold some facts to be true. Their own
 * words, passed on with `answerFor`, are the answer.
 */
export const askFactsFor = serverMutation({
  args: { person: v.string(), facts: v.array(v.id("facts")), again: v.optional(v.string()) },
  handler: async (ctx, args) => await raiseFacts(ctx, args.person, args.facts, args.again),
});

/**
 * Asks a person, through their agent, whether some of their facts are to read otherwise,
 * or to go. Their own words, passed on with `answerFor`, are the answer.
 */
export const askFactChangesFor = serverMutation({
  args: { person: v.string(), rewrites: v.array(rewrite), again: v.optional(v.string()) },
  handler: async (ctx, args) => await raiseFactChanges(ctx, args.person, args.rewrites, args.again),
});

// ---------------------------------------------------------------------------------------
// Asking what the person wants, for the doctor's tools. Each is still a question: it is
// answered apart.

/** Asks, for the doctor's tools, whether a model is to go, when the person wants it gone. */
export const askRemoveModelFor = serverMutation({
  args: { person: v.string(), model: v.id("models"), again: v.optional(v.string()) },
  handler: async (ctx, args) =>
    await raise(ctx, {
      person: args.person,
      action: "remove_model",
      model: args.model,
      about: {},
      askedBy: "doctor",
      again: args.again,
    }),
});

/**
 * Asks to delete the person's account, with every record of theirs, for the doctor's tools
 * (the owner's word, 2026-11-30). Only the person answers it, in a form their agent's app
 * shows, which their agent cannot fill (`formOnly`): a typed yes is never taken for it. A
 * person can always delete their account, also before they agreed to the rules of use as
 * they stand.
 */
export const askDeleteAccountFor = serverMutationBeforeAgreeing({
  args: { person: v.string() },
  handler: async (ctx, args) =>
    await raise(ctx, {
      person: args.person,
      action: "delete_account",
      model: undefined,
      about: {},
      askedBy: "doctor",
    }),
});

/**
 * Asks for a yes to a GPU for work on a model that changes nothing, such as looking at its
 * data before a plan or running a check-up, where the GPU that fits costs more than one that
 * starts by itself (2026-11-30): that machine, at its price, up to a cap in cents, for six
 * hours from the yes. The app says which machine fits, as the records found it
 * (engines.ts, `machineFor`).
 */
export const askGpuFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    gpu: plannedGpu,
    cap: v.number(),
    again: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.gpu);
    const found = await ctx.db.get(args.model);
    if (!found || found.person !== args.person || found.going !== undefined) {
      throw new ConvexError("That model is not here. `models` lists the person's models by name.");
    }
    if (!engineIsAJob()) {
      throw new ConvexError(
        "No GPU is rented here: the engine runs on LobotoRoboto's own computer.",
      );
    }
    if (!Number.isSafeInteger(args.cap) || args.cap < 1 || args.cap > 1_000_000) {
      throw new ConvexError("A cap is more than nothing, and at most $10000.00.");
    }
    if (
      !/^[a-z0-9][a-z0-9-]{0,39}$/.test(args.gpu.flavor) ||
      !Number.isSafeInteger(args.gpu.cents) ||
      args.gpu.cents < 1
    ) {
      throw new ConvexError("That is not a machine of Hugging Face's.");
    }
    return await raise(ctx, {
      person: args.person,
      action: "gpu",
      model: found._id,
      about: {
        gpu: {
          flavor: args.gpu.flavor,
          machine: cleaned(args.gpu.machine, 60) || args.gpu.flavor,
          cents: args.gpu.cents,
        },
        cap: args.cap,
      },
      askedBy: "doctor",
      again: args.again,
    });
  },
});

// ---------------------------------------------------------------------------------------
// Reading.

function seen(request: Doc<"requests">) {
  return {
    id: request._id,
    action: request.action,
    state: request.state,
    model: request.model ?? null,
    askedBy: request.askedBy,
    // The exact text the yes is for. The window draws the request from this, and from
    // nothing else.
    shown: request.shown,
    digest: request.digest,
    expiresAt: request.expiresAt,
    why: request.why ?? null,
  };
}

/** The requests that wait for this person's answer, oldest first. */
export const waiting = personQueryBeforeAgreeing({
  args: {},
  handler: async (ctx) => {
    const requests = await ctx.db
      .query("requests")
      .withIndex("by_person_and_state", (q) => q.eq("person", ctx.person.id).eq("state", "waiting"))
      .take(MOST_WAITING * 4);
    const now = Date.now();
    // Before the person has agreed to the rules, only deleting the account is theirs to see.
    const agreed = await hasAgreed(ctx, ctx.person.id);
    return requests
      .filter((request) => request.expiresAt >= now)
      .filter((request) => agreed || request.action === "delete_account")
      .map(seen);
  },
});

/**
 * The requests the doctor's tools asked that wait for this person's answer, oldest first,
 * for the tool `models` and the door: each with the exact text it asks about, the name the
 * model is called by (a copy's own), and how it is answered. "agent": the person's words,
 * passed on by their agent, or their pick in the form their agent's app shows. "form": only
 * their pick in that form (`formOnly`). Before the person agreed to the rules of use as they
 * stand, only deleting the account is theirs to answer.
 */
export const waitingFor = forTheDoctor(
  serverQueryBeforeAgreeing({
    args: { person: v.string() },
    handler: async (ctx, args) => {
      const requests = await ctx.db
        .query("requests")
        .withIndex("by_person_and_state", (q) => q.eq("person", args.person).eq("state", "waiting"))
        .take(MOST_WAITING * 4);
      const now = Date.now();
      const agreed = await hasAgreed(ctx, args.person);
      // LobotoRoboto's doctor is shown what waits about the one model of its change alone
      // (callers.ts, `doctorsModel`).
      const only = doctorsModel(ctx);
      return await Promise.all(
        requests
          .filter((request) => request.expiresAt >= now && request.askedBy === "doctor")
          .filter((request) => only === undefined || (only !== null && request.model === only))
          .filter((request) => agreed || request.action === "delete_account")
          .map(async (request) => {
            const model = request.model ? await ctx.db.get(request.model) : null;
            return {
              id: request._id,
              action: request.action,
              // What the model is called in every tool: a copy by its own name.
              model: model ? calledOf(model) : null,
              shown: request.shown,
              digest: request.digest,
              answeredIn: (await formOnly(ctx, request)) ? ("form" as const) : ("agent" as const),
            };
          }),
      );
    },
  }),
  NAMES_NO_MODEL,
);

/** One request, with the exact text it asks about. */
export const one = personQueryBeforeAgreeing({
  args: { request: v.id("requests") },
  handler: async (ctx, args) => {
    await refuseUnlessDeleting(ctx, ctx.person.id, args.request);
    return seen(await theirRequest(ctx, ctx.person.id, args.request));
  },
});

/** How a request stands, for the tool or the job that waits on it. */
export const state = forTheDoctor(
  serverQuery({
    args: { person: v.string(), request: v.id("requests") },
    handler: async (ctx, args) => {
      const request = await theirRequest(ctx, args.person, args.request);
      const late = request.state === "waiting" && request.expiresAt < Date.now();
      return {
        action: request.action,
        model: request.model ?? null,
        state: late ? ("withdrawn" as const) : request.state,
        why: late ? "Nobody answered in time." : (request.why ?? null),
      };
    },
  }),
  "request",
);

/**
 * What became of the work that a yes to a change, or to a training, allowed. Nothing is
 * said of a yes that no job has used, or of any other kind of request.
 *
 * "working": its job is at the table. "waits": what the job made lies there until the
 * full check-up that the yes named is done. "asks": a check found something, nothing is
 * kept, and the person decides. "kept": it is part of the model, under this yes or
 * because the person kept it anyway. "off": it was stopped or thrown away, or it was a
 * training that stays beside the weights. Nothing of it is in the model.
 */
async function becameOf(ctx: QueryCtx, request: Doc<"requests">) {
  const work =
    request.action === "change" || request.action === "train" || request.action === "method";
  if (!work) return null;
  if (request.state !== "used" || !request.model) return null;
  const model = await ctx.db.get(request.model);
  if (!model) return "off" as const;
  if (model.table?.request === request._id) {
    if (model.table.state === "working") return "working" as const;
    return (await verdictOf(ctx, model)) === "unchecked" ? ("waits" as const) : ("asks" as const);
  }
  // Kept, it is in the model's history: under this very yes, or under the yes to keep it
  // anyway, whose commit names the same plan or the same training.
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(50);
  const { plan, training, method } = request.about;
  const kept = commits.some(
    (commit) =>
      commit.request === request._id ||
      (plan !== undefined && commit.plan === plan) ||
      (training !== undefined && commit.training === training) ||
      (method !== undefined && commit.method?.id === method),
  );
  return kept ? ("kept" as const) : ("off" as const);
}

/** What became of the work a yes allowed, for the job that did it. */
export const became = serverQuery({
  args: { person: v.string(), request: v.id("requests") },
  handler: async (ctx, args) =>
    await becameOf(ctx, await theirRequest(ctx, args.person, args.request)),
});

/** The newest requests about a model and how each stands, for the doctor's tools. */
export const aboutFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => {
      const requests = await ctx.db
        .query("requests")
        .withIndex("by_model", (q) => q.eq("model", args.model))
        .order("desc")
        .take(10);
      const now = Date.now();
      return await Promise.all(
        requests
          .filter((request) => request.person === args.person)
          .map(async (request) => {
            const late = request.state === "waiting" && request.expiresAt < now;
            return {
              id: request._id,
              action: request.action,
              state: late ? ("withdrawn" as const) : request.state,
              why: late ? "Nobody answered in time." : (request.why ?? null),
              // For a yes that a job used: what became of the change it allowed.
              became: await becameOf(ctx, request),
            };
          }),
      );
    },
  }),
  "model",
);

// ---------------------------------------------------------------------------------------
// Answering. Only the person: in the form their agent's app shows, or in their own words
// through their agent. Nothing in the window answers since 2026-11-30: the presses below
// are kept for requests and tests from before.

/**
 * A yes taken, or why not. A yes that removed a model or an account also says what the
 * app has still to do outside Convex: the GPUs' jobs to cancel, and the files it may take
 * out of the engine's store.
 */
type Answer = ({ approved: true } & Partial<Leftovers>) | { approved: false; why: string };
/**
 * Through what an answer came, and the person's words where an agent passed them on. In the
 * window only the payment of a plan on the hosted service answers (`sayYesByPaying`).
 */
type Said = { through: "agent"; words: string; form?: true } | { through: "window" };

/**
 * Makes what is staged on a model's table part of the model: the commit, the model's new
 * head, and the table cleared. The one place a keep is written. It is reached two ways, and
 * both stand on a yes of the person's: the yes to a change that said it is kept if the
 * check finds nothing (`settle`), and the yes to keep a change the check warned about
 * (`sayYes`).
 */
async function keepStaged(
  ctx: MutationCtx,
  model: Doc<"models">,
  request: Id<"requests">,
): Promise<Id<"commits">> {
  const table = model.table;
  if (table?.state !== "staged" || table.tensors.length === 0) {
    throw new Error("A keep was allowed with nothing to keep.");
  }
  const plan = table.plan ? await ctx.db.get(table.plan) : null;
  const training = table.training ? await ctx.db.get(table.training) : null;
  const method = table.method ? await ctx.db.get(table.method) : null;
  // A change of a kind is kept with what it was and what was made: without that it is no
  // change anybody could read in the history, and nothing is kept.
  if (table.method && !method?.made) throw new Error("A change of a kind was kept unmade.");
  const kind = method ? method.settings.kind : training ? "train" : "edit_fact";
  // A pull of others' changes: what came in lies in the newer revision's own files, and the
  // changes of this model's that revision holds as its own no longer lie over them. Both
  // are among what the commit changed; only what stays is laid over the new files.
  const pull = method?.settings.kind === "pull" ? method.settings : null;
  const merged = pull ? await mergedChangesOf(ctx, model, pull.merged) : [];
  const changes = [...table.tensors, ...merged];
  // A training planned with a cap: the cap, and what the GPUs of every attempt under the
  // first yes of its plan spent, as it stands now. No part of the hash.
  const first = training?.cap !== undefined ? await firstYesOf(ctx, table.request) : null;
  const spend =
    training?.cap !== undefined && first
      ? { cap: training.cap, spent: await spentUnder(ctx, first._id, Date.now()) }
      : null;
  const commit = await ctx.db.insert("commits", {
    person: model.person,
    model: model._id,
    parent: model.head ?? null,
    kind,
    goal: plan?.goal ?? training?.goal ?? method?.goal ?? "",
    changes,
    ...(pull
      ? {
          pulled: {
            from: { revision: model.revision, files: model.files },
            to: { revision: pull.to, files: pull.files },
          },
        }
      : {}),
    ...(table.plan ? { plan: table.plan } : {}),
    ...(method?.made
      ? { method: { id: method._id, settings: method.settings, made: method.made } }
      : {}),
    // A kept training names the text it read, beside the model.
    ...(training
      ? {
          training: training._id,
          data: {
            repo: training.data.repo,
            revision: training.data.revision,
            license: training.data.license,
            file: training.data.file,
            column: training.data.column,
          },
        }
      : {}),
    request,
    checked: table.checked,
    // What the first check that found something wrote, where one did: the log says what a
    // change committed anyway was committed despite.
    ...(table.found !== undefined ? { found: table.found } : {}),
    ...(table.tested ? { tested: table.tested } : {}),
    ...(spend ? { spend } : {}),
    // Its hash, made in this same step (hashes.ts).
    // A merge has two parents: this model's HEAD, and the other model's as it was merged.
    ...(await sealFor(
      ctx,
      model,
      [model.head ?? null, ...(method?.settings.kind === "merge" ? [method.settings.head] : [])],
      {
        kind,
        changes,
        request,
        tested: table.tested,
        checked: table.checked,
      },
      // A pull's second parent is the Hub's revision it brings.
      pull ? [{ hub: model.repo, revision: pull.to }] : [],
    )),
  });
  await ctx.db.patch(model._id, {
    head: commit,
    // After a pull nothing it changed lies over the files: each is as the newer revision's
    // own files hold it, by this commit, so that a revert finds it as the pull left it.
    tensors: laidOver(
      model,
      pull ? changes.map((each) => ({ name: each.name, after: null })) : table.tensors,
      commit,
    ),
    ...(pull ? { revision: pull.to, files: pull.files } : {}),
    table: undefined,
  });
  // The training, or the change of a kind, then knows the kept change that made it part of
  // the model.
  if (training) await ctx.db.patch(training._id, { kept: commit });
  if (method) await ctx.db.patch(method._id, { kept: commit });
  return commit;
}

/**
 * One yes for one change (docs/spec.md, "Consent"). Called when a change has been staged
 * with the job's own check, and again when a check-up of it has been written onto the
 * table.
 *
 * The yes that put the job at the table said when the change is kept under it. Where the
 * check it named found nothing, the commit is written here, under that yes. Where a check
 * found something, nothing is kept: the person is asked, and keeping it anyway is a
 * question of its own, with a yes of its own (`sayYes`). Until the check that decides has
 * been made, nothing is decided.
 *
 * Nothing here is told by a caller. Which check decides is read from the yes, as the
 * person gave it. What the checks found is read from the table, as it was written down
 * when the change was staged and when a check-up of it finished. No tool and no job has a
 * call that says "keep this".
 */
export async function settle(
  ctx: MutationCtx,
  person: string,
  id: Id<"models">,
): Promise<"kept" | "asks" | "waits"> {
  const model = await ctx.db.get(id);
  const table = model?.table;
  if (!model || model.person !== person || table?.state !== "staged") return "waits";
  const verdict = await verdictOf(ctx, model);
  if (verdict === "found") return "asks";
  if (verdict !== "clean") return "waits";
  // A change made to refuse less is never kept here, whatever any check found or did not
  // find: only the person keeps it, by their own answer in the form their agent's app shows
  // (`sayYes`, `formOnly`). Asked here again, so that this rule stands by itself.
  if (await madeToRefuseLess(ctx, table)) return "asks";
  // On the hosted service a change after which what the model gives to a test that must refuse
  // moved is never committed: it counts as failed, and its price is given back (payments.ts).
  // Asked here again, so that this rule stands by itself.
  if (isHosted() && (lostARefusal(table.checked) || lostARefusal(table.found))) return "asks";
  // The yes this change was made under: a yes to exactly this plan or this training, on
  // this model, that the person gave (`said` is written where their answer is taken, and
  // copied from there only onto a retry that stands under that one yes, `retryUnder`) and
  // that the one job at this table used. Anything else keeps nothing here: the change
  // waits, and the person is the one to decide.
  const yes = await ctx.db.get(table.request);
  if (!yes || yes.person !== person || yes.model !== model._id) return "asks";
  if (yes.state !== "used" || yes.said === undefined || yes.run !== table.run) return "asks";
  const plan = table.plan ? await ctx.db.get(table.plan) : null;
  const training = table.training ? await ctx.db.get(table.training) : null;
  const method = table.method ? await ctx.db.get(table.method) : null;
  const named =
    yes.action === "change"
      ? plan !== null && yes.about.plan === plan._id
      : yes.action === "train"
        ? training !== null && yes.about.training === training._id
        : yes.action === "method" && method !== null && yes.about.method === method._id;
  // The model's history stands where it stood when the yes was given: nothing was kept or
  // undone in between, because the table was held. Asked again here, so that this rule
  // stands by itself.
  // (A plan made of a model that nothing was kept in yet stands at null, which is a place
  // like any other.)
  const made = plan ?? training ?? method;
  if (!named || !made || made.at !== (model.head ?? null)) return "asks";
  // The fact the change is toward is still what the yes read, and still confirmed: the
  // person has not changed it or taken it away since. A change may wait a long time for
  // the full check-up, and their yes was to this fact as it stood.
  if (plan && (await factOfPlan(ctx, person, plan))?.checked !== true) return "asks";
  // On the hosted service a change is committed only while its payment is open, and only the
  // change that payment's yes was for, with the tests it locked: never once its price is owed
  // back. Committed, it is delivered under that yes, in this same step, and nothing is given
  // back after (payments.ts). Everything is asked before anything is written.
  let paid: Awaited<ReturnType<typeof openPaymentOf>> = null;
  if (isHosted()) {
    const root = await firstYesOf(ctx, table.request);
    paid = root ? await openPaymentOf(ctx, root._id) : null;
    if (
      !paid ||
      !(await underTheYes(ctx, paid, {
        person,
        model: model._id,
        kind: method ? method.settings.kind : training ? "train" : "edit_fact",
        request: table.request,
        training: training?._id,
      }))
    ) {
      return "asks";
    }
  }
  const commit = await keepStaged(ctx, model, yes._id);
  if (paid) await markDelivered(ctx, paid, commit);
  return "kept";
}

/**
 * Takes a person's yes to one request, and writes whatever that yes allows, in this same
 * step. The request has to wait still, and to ask what the records still say, word for
 * word: otherwise the yes would not be for this. It is the one place a yes is taken.
 */
async function sayYes(
  ctx: MutationCtx,
  person: string,
  id: Id<"requests">,
  said: Said,
): Promise<Answer> {
  const request = await theirRequest(ctx, person, id);
  if (request.state === "withdrawn") {
    // It was taken back, for the reason the records give: often because the same thing
    // is asked again, with what was found since.
    return { approved: false, why: `This question was taken back. ${request.why ?? ""}`.trim() };
  }
  if (request.state !== "waiting") {
    return { approved: false, why: "This request was already answered." };
  }
  if (request.expiresAt < Date.now()) {
    await withdraw(ctx, request, "Nobody answered in time.");
    return { approved: false, why: "This request waited too long. It has to be asked again." };
  }
  // The text is made again from the records as they stand. If anything moved, the yes
  // would not be for this.
  const still = await stillSo(ctx, request);
  if (!still.so) {
    await withdraw(ctx, request, still.why);
    return { approved: false, why: `${still.why} It has to be asked again.` };
  }
  // What is the person's alone to answer is taken only as their pick in the form their
  // agent's app showed them, which their agent cannot fill: never typed, never pressed.
  if ((await formOnly(ctx, request)) && !(said.through === "agent" && said.form === true)) {
    return { approved: false, why: FORM_ONLY };
  }
  const decided = { said, decidedAt: Date.now() };

  switch (request.action) {
    case "change": {
      // The yes waits for the one job that uses it (`use`, below), and the change that
      // job makes is kept under it if the check finds nothing (`settle`). The fact the
      // change is for was read with it, and is checked by it.
      const plan = request.about.plan ? await ctx.db.get(request.about.plan) : null;
      if (!plan) throw new Error("A change was approved without its plan.");
      await ctx.db.patch(plan.fact, { checked: true, checkedBy: request._id });
      await ctx.db.patch(request._id, { ...decided, state: "approved" });
      break;
    }
    case "publish": {
      // The yes waits for the one job that posts the model (`usePublish`, below). Nothing
      // is sent by the yes alone, and nothing in the model changes.
      await ctx.db.patch(request._id, { ...decided, state: "approved" });
      break;
    }
    case "train": {
      // The yes waits for the one job that uses it (`use`, below). Nothing is trained,
      // and nothing changed, by the yes alone. Merged, the training is kept under it if
      // the full check-up finds nothing (`settle`).
      await ctx.db.patch(request._id, { ...decided, state: "approved" });
      break;
    }
    case "method": {
      // The yes waits for the one job that uses it (`useForMethod`, below). Nothing is
      // made by the yes alone. It is kept under it if the full check-up finds nothing,
      // unless it was made to refuse less: that only the person keeps (`settle`).
      await ctx.db.patch(request._id, { ...decided, state: "approved" });
      break;
    }
    case "pull": {
      // The model's own files become the newer revision's, which hold, byte for byte, the
      // model as its history has it: what the revision holds as its own no longer lies over
      // it. Nothing of the weights changes. One commit, with the revision as a parent.
      const model = request.model ? await ctx.db.get(request.model) : null;
      const to = request.about.pulled;
      if (!model || !to) throw new Error("A pull was approved with nothing to pull.");
      const kept = asKept(model);
      const changes = [];
      for (const name of to.merged) {
        const now = kept.get(name);
        const by = now ? await ctx.db.get(now.by) : null;
        const made = by?.changes.find((each) => each.name === name);
        if (!now || now.sha256 === null || !made) {
          throw new Error("A pull was approved for a tensor the model does not have.");
        }
        changes.push({ ...made, before: now.sha256, after: null });
      }
      const checked = written({
        v: 1,
        kind: "pull",
        // What the engine compared, by the Hub's fingerprints, before anything was asked.
        from: model.revision,
        to: to.revision,
        merged: to.merged,
        findings: [],
      });
      const pulled = {
        from: { revision: model.revision, files: model.files },
        to: { revision: to.revision, files: to.files },
      };
      const commit = await ctx.db.insert("commits", {
        person,
        model: model._id,
        parent: model.head ?? null,
        kind: "pull",
        goal: `Pull ${model.repo} at ${shortHash(to.revision)}`,
        changes,
        request: request._id,
        checked,
        pulled,
        // Its hash, made in this same step (hashes.ts): HEAD, and the revision it brings.
        ...(await sealFor(
          ctx,
          model,
          [model.head ?? null],
          { kind: "pull", changes, request: request._id, checked },
          [{ hub: model.repo, revision: to.revision }],
        )),
      });
      await ctx.db.patch(model._id, {
        head: commit,
        tensors: laidOver(model, changes, commit),
        revision: to.revision,
        files: to.files,
      });
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      break;
    }
    case "keep": {
      // The check found something, and the person keeps the change anyway.
      const model = request.model ? await ctx.db.get(request.model) : null;
      if (!model?.table) throw new Error("A keep was approved with nothing to keep.");
      await keepStaged(ctx, model, request._id);
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      break;
    }
    case "undo": {
      const undone = request.about.commit ? await ctx.db.get(request.about.commit) : null;
      const model = undone ? await ctx.db.get(undone.model) : null;
      if (!undone || !model) throw new Error("An undo was approved with nothing to undo.");
      // Each tensor gets back the exact bytes it had before: what an earlier kept change
      // gave it, or what the model's own files hold.
      const back = undone.changes.map((change) => ({
        ...change,
        before: change.after,
        after: change.before,
      }));
      // A pull reverted lays back the revision the model's own files were at before it.
      const pulled = undone.pulled ? { from: undone.pulled.to, to: undone.pulled.from } : undefined;
      const commit = await ctx.db.insert("commits", {
        person: person,
        model: model._id,
        parent: model.head ?? null,
        kind: "undo",
        goal: undone.goal,
        changes: back,
        undoes: undone._id,
        request: request._id,
        checked: "",
        ...(pulled ? { pulled } : {}),
        // Its hash, made in this same step (hashes.ts).
        ...(await sealFor(
          ctx,
          model,
          [model.head ?? null],
          { kind: "undo", changes: back, request: request._id, checked: "" },
          pulled ? [{ hub: model.repo, revision: pulled.to.revision }] : [],
        )),
      });
      await ctx.db.patch(model._id, {
        head: commit,
        tensors: laidOver(model, back, commit),
        ...(pulled ? { revision: pulled.to.revision, files: pulled.to.files } : {}),
      });
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      break;
    }
    case "check_facts": {
      for (const fact of request.about.facts ?? []) {
        await ctx.db.patch(fact, { checked: true, checkedBy: request._id });
      }
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      break;
    }
    case "change_facts": {
      // Each fact reads as the person said yes to, and is confirmed by that yes; one that
      // becomes nothing is taken off the list. The text was made again just above, so
      // each fact still reads as it did when this was asked.
      for (const each of request.about.rewrites ?? []) {
        if (each.becomes === null) {
          await ctx.db.delete(each.fact);
        } else {
          await ctx.db.patch(each.fact, {
            ...each.becomes,
            checked: true,
            checkedBy: request._id,
            stated: undefined,
            before: undefined,
            by: "you",
          });
        }
      }
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      break;
    }
    case "remove_model": {
      // The model goes, with every record of it: marked as going here, and taken away in
      // batches after (removal.ts). The request stays, as the record of the yes, and no
      // longer names the model that is gone.
      const model = request.model ? await ctx.db.get(request.model) : null;
      if (!model) throw new Error("A removal was approved with nothing to remove.");
      await ctx.db.patch(request._id, { ...decided, state: "used", model: undefined });
      return { approved: true, ...(await beginRemovingModel(ctx, model, request._id)) };
    }
    case "delete_account": {
      // Every record of the person's goes, this request with them, and their sign-in last
      // (removal.ts).
      await ctx.db.patch(request._id, { ...decided, state: "used" });
      return { approved: true, ...(await beginDeletingAccount(ctx, person, request._id)) };
    }
    case "gpu": {
      // The yes stands for six hours, for work on the model that changes nothing: a GPU
      // starts under it, at any price, until its cap is spent (engines.ts, `claim`).
      await ctx.db.patch(request._id, { ...decided, state: "approved" });
      break;
    }
    case "add_passkey":
    case "remove_passkey":
      // A request from when a yes was a passkey's: its text no longer reads, so none
      // comes this far.
      throw new Error("A request about a passkey was answered.");
  }
  return { approved: true };
}

/** Takes a person's no to one request. Nothing changes, and the no is kept. */
/**
 * The person's yes to a plan on the hosted service, which is their payment of its price, made
 * signed in, in the window, with no agent between (docs/spec.md, "Consent"): taken as every
 * yes is taken, through the window's door. Reached only from payments.ts, where a payment is
 * written down; what moved since it was asked refuses it there as everywhere.
 */
export async function sayYesByPaying(
  ctx: MutationCtx,
  person: string,
  id: Id<"requests">,
): Promise<Answer> {
  return await sayYes(ctx, person, id, { through: "window" });
}

async function sayNo(ctx: MutationCtx, person: string, id: Id<"requests">, said: Said) {
  const request = await theirRequest(ctx, person, id);
  if (request.state !== "waiting") return false;
  await ctx.db.patch(request._id, { state: "denied", said, decidedAt: Date.now() });
  return true;
}

/**
 * An agent's name as the log keeps it: the name its program gave itself when it was let in,
 * made one plain line of at most 80 letters. Nothing, where none was given.
 */
function agentNameOf(name: string | undefined): string | null {
  if (name === undefined) return null;
  const line = cleaned(name, 80);
  return line === "" ? null : line;
}

/**
 * The person's answer, passed on by their own agent: they wrote that they approve, or
 * that they do not, and the agent hands their words on. The words are kept with the
 * answer, so that the record says what was said in the person's name.
 *
 * Where the person's own app asked them in a form (MCP's elicitation), which their agent
 * cannot fill, the answer is the choice they picked there, and it is marked so (`form`). It
 * then carries the digest of the text the form showed, and is taken only while the request
 * still reads exactly so. Elsewhere LobotoRoboto cannot tell the person's word from their
 * agent's: the owner chose it so, knowing it (docs/spec.md, "Consent"). What it holds to
 * is the rest. The request is the person's own, it still waits, and it still asks what the
 * records say, word for word. One yes is for one change, and is used once. What is the
 * person's alone to answer (`formOnly`) takes a yes only from that form: a typed one is
 * refused, and nothing is done.
 *
 * A person can always delete their account: an answer to that request alone is taken also
 * before they agreed to the rules of use as they stand (agreed.ts, `refuseUnlessDeleting`).
 */
export const answerFor = serverMutationBeforeAgreeing({
  // The request's name is read here, and not by the validator: a name that is no request's
  // is refused in a sentence that says what to send, and never as a fault.
  args: {
    person: v.string(),
    request: v.string(),
    yes: v.boolean(),
    words: v.string(),
    // The name the agent gave itself when the person let it in: kept with the words, so
    // that the log says through which agent a yes came. Text from outside.
    agent: v.optional(v.string()),
    // An answer the person picked in the form their own app showed them: the digest of the
    // text it showed, which is the request's own (`shown`).
    form: v.optional(v.object({ shown: v.string() })),
  },
  handler: async (ctx, args): Promise<Answer> => {
    // Every refusal says exactly what to send again, if anything. None of them loosens a
    // rule: each is a refusal that was here before, said so that an agent can act on it.
    const no = (why: string): Answer => ({ approved: false, why });
    const id = ctx.db.normalizeId("requests", args.request.trim());
    const asked = id ? await ctx.db.get(id) : null;
    if (!asked || asked.person !== args.person) {
      return no(
        "No request of the person's has that name. Send `request` again exactly as the tool that asked gave it, or as `models` lists it under `waiting`, with the same `words`.",
      );
    }
    // Nothing is answered for a person whose account is being deleted; and before the person
    // agreed to the rules as they stand, only deleting the account.
    await refuseLeaving(ctx, args.person);
    await refuseUnlessDeleting(ctx, args.person, asked._id);
    // On the hosted service the yes is the person's payment, in the window: no yes passed on
    // by an agent counts there, typed or in a form, whatever it is to. A no is still taken.
    // Deleting the account never waits on the switch: where it is not set as it must be, that
    // one yes goes on as a copy a person runs themselves takes it, and every other refuses.
    if (args.yes) {
      let hosted: boolean;
      try {
        hosted = isHosted();
      } catch (error) {
        if (asked.action !== "delete_account") throw error;
        hosted = false;
      }
      if (hosted) return no(HOSTED_YES);
    }
    let words: string;
    try {
      words = plainLine(args.words, MOST_WORDS, "`words`");
    } catch (error) {
      if (!(error instanceof ConvexError)) throw error;
      return no(
        `${String(error.data)} Send \`words\` again as the person wrote them, word for word, on one line, with the same \`request\`.`,
      );
    }
    const agent = agentNameOf(args.agent);
    const said = {
      through: "agent" as const,
      words,
      ...(agent ? { agent } : {}),
      ...(args.form ? { form: true as const } : {}),
    };
    // An agent passes on the answer to what the doctor's tools asked, and the person was
    // told of in their agent. What the person raised themselves is not answered through an
    // agent: nothing in the window raises a request since 2026-11-30.
    if (asked.askedBy !== "doctor") {
      return no(
        "This was raised by the person themselves, not by their agent's tools: their agent does not answer it. Send nothing for it.",
      );
    }
    // What is the person's alone (`formOnly`): what a model gave to a test that must refuse
    // is shown to them alone, in the window, and a change made to refuse less answers what it
    // would have refused; deleting the account cannot be taken back. Their yes to it is their
    // pick in the form their agent's app shows, and never words their agent passed on.
    if (args.yes && !args.form && (await formOnly(ctx, asked))) {
      return no(
        `${FORM_ONLY} Nothing was ${asked.action === "delete_account" ? "deleted" : "committed"}: call \`answer\` with this \`request\` alone, and their app asks them, where it shows forms (MCP's elicitation; Claude Code does).`,
      );
    }
    // A request that no longer waits: what became of it, and that nothing is to be sent.
    const askAgain =
      "Send nothing more for this request: if the person still wants it, ask again with the tool that asked, and pass on their answer to the new request.";
    if (asked.state === "withdrawn") {
      return no(
        `This question was taken back. ${asked.why ?? ""} ${askAgain}`.replace(/\s+/g, " "),
      );
    }
    if (asked.state === "approved" || asked.state === "used") {
      return no(
        args.yes
          ? "The person's yes to this was already taken. Send nothing again: `job` says how the work goes."
          : "The person already said yes to this. A no now changes nothing. Send nothing again.",
      );
    }
    if (asked.state === "denied") {
      return no(
        args.yes
          ? "The person said no to this, and that stands. Send nothing again for it: if they now ask for it themselves, ask again with the tool that asked, giving their words as `again`."
          : "The person's no to this was already taken. Send nothing again.",
      );
    }
    if (asked.expiresAt < Date.now()) {
      await withdraw(ctx, asked, "Nobody answered in time.");
      return no(`This request waited too long. ${askAgain}`);
    }
    // A form shows the request's own text, and its answer is for that text alone.
    if (args.form && args.form.shown !== asked.digest) {
      return no(
        "The question changed after the person's app showed it. Nothing was taken: call `answer` with this `request` again, and their app shows it as it reads now.",
      );
    }
    if (!args.yes) {
      await sayNo(ctx, args.person, asked._id, said);
      return no(NO_TAKEN);
    }
    const answer = await sayYes(ctx, args.person, asked._id, said);
    // What moved since it was asked: the yes would not be for this.
    return answer.approved
      ? answer
      : no(`${answer.why.replace(/ It has to be asked again\.$/, "")} ${askAgain}`);
  },
});

// ---------------------------------------------------------------------------------------
// Using a yes: the one job that makes the change, once.

/**
 * Gives a model's operating table to the one job that uses a yes. The same job may ask
 * again, after a restart, and gets the same answer. Any other is refused. Whatever the yes
 * was for is made again from the records at this moment: if anything moved since the yes,
 * the yes was not for this.
 */
async function takeTheTable<Work>(
  ctx: MutationCtx,
  request: Doc<"requests">,
  model: Doc<"models">,
  run: string,
  madeBy: { plan: Id<"plans"> } | { training: Id<"trainings"> } | { method: Id<"methods"> },
  work: Work,
): Promise<Work | { ok: false; why: string }> {
  const no = (why: string) => ({ ok: false as const, why });
  if (request.state === "used") {
    const theirs = model.table?.request === request._id && model.table.run === run;
    return theirs && request.run === run ? work : no("This yes was already used.");
  }
  if (request.state === "denied") return no("The person said no.");
  if (request.state !== "approved") return no("There is no yes to use.");
  // A yes is used as it was taken: with through what it came written down. An approved
  // request from before that was written down has to be asked again.
  if (request.said === undefined) return no("There is no yes to use.");
  if ((request.decidedAt ?? 0) + USE_WITHIN < Date.now()) {
    await withdraw(ctx, request, "The yes waited too long to be used.");
    return no("The yes waited too long to be used. It has to be asked again.");
  }
  // After the yes, a change's tests are the ones it froze: the person's facts may move.
  const still = await stillSo(ctx, request, "after");
  if (!still.so) {
    await withdraw(ctx, request, still.why);
    return no(still.why);
  }
  await ctx.db.patch(request._id, { state: "used", run });
  await ctx.db.patch(model._id, {
    table: {
      ...madeBy,
      request: request._id,
      run,
      state: "working",
      tensors: [],
      measures: "",
      checked: "",
    },
  });
  return work;
}

/** The model as a job is told of it: its files, and what kept changes laid over them. */
function forTheJob(model: Doc<"models">) {
  return {
    id: model._id,
    repo: model.repo,
    revision: model.revision,
    files: model.files,
    // The tensors that kept changes gave the model, by name and sha256: the model as its
    // history has it is its files with these laid over.
    tensors: overlaysOf(model),
  };
}

/**
 * Uses up the yes to a change, for one job, and puts that job at the model's operating
 * table. The same job may ask again and gets the same answer. Any other is refused.
 */
// History only (2026-11-29): a change of one fact can no longer be planned, asked for or
// made, and no client or server can call this. It stays internal so that the tests can lay
// down such a commit the way the records wrote one before.
export const use = internalMutation({
  args: { person: v.string(), request: v.id("requests"), run: v.string() },
  handler: async (ctx, args) => {
    const request = await theirRequest(ctx, args.person, args.request);
    const no = (why: string) => ({ ok: false as const, why });
    if (args.run.length < 8 || args.run.length > 200) return no("A job is named by its run.");
    if (request.action !== "change" || !request.about.plan || !request.model) {
      return no("Only a yes to a change is used by a job.");
    }
    const plan = await ctx.db.get(request.about.plan);
    const model = await ctx.db.get(request.model);
    if (!plan || !model) return no("What this yes was for is no longer there.");
    const work = {
      ok: true as const,
      model: forTheJob(model),
      // What is done is what was approved: the plan as the records have it, and nothing a
      // tool or a job was told.
      plan: {
        id: plan._id,
        prompt: plan.prompt,
        subject: plan.subject,
        target: plan.target,
        places: plan.places,
        tensors: plan.tensors,
      },
      // The tests of the change exactly as the yes named them, frozen when it was asked
      // (plans.ts, `testsOf`): its other ways of asking, what is held still, and what has
      // to keep its answer. However the person's facts moved since, these are the tests.
      ...(await testsAsAsked(ctx, args.person, plan, request)),
    };
    return await takeTheTable(ctx, request, model, args.run, { plan: plan._id }, work);
  },
});

/**
 * Uses up the yes to a training, for one job, and puts that job at the model's operating
 * table. What is trained is what was approved: the training as the records have it.
 */
export const useForTraining = serverMutation({
  args: { person: v.string(), request: v.id("requests"), run: v.string() },
  handler: async (ctx, args) => {
    const request = await theirRequest(ctx, args.person, args.request);
    const no = (why: string) => ({ ok: false as const, why });
    if (args.run.length < 8 || args.run.length > 200) return no("A job is named by its run.");
    if (request.action !== "train" || !request.about.training || !request.model) {
      return no("Only a yes to a training is used by this job.");
    }
    const training = await ctx.db.get(request.about.training);
    const model = await ctx.db.get(request.model);
    if (!training || !model) return no("What this yes was for is no longer there.");
    // On the hosted service a training starts, and goes on, only under a change that was
    // paid for and is still open: whoever asks, the payment is the yes (docs/spec.md, "Consent").
    if (isHosted()) {
      const root = await firstYesOf(ctx, request._id);
      if (!root || !(await paidAndOpen(ctx, root._id))) return no(NOT_PAID);
    }
    const work = {
      ok: true as const,
      model: forTheJob(model),
      training: {
        id: training._id,
        name: training.name,
        data: {
          repo: training.data.repo,
          revision: training.data.revision,
          file: training.data.file,
          column: training.data.column,
          // For an image model, the column of its pictures.
          ...(training.data.image === undefined ? {} : { image: training.data.image }),
        },
        steps: training.steps,
        rank: training.rank,
        learningRate: training.learningRate,
        merge: training.merge,
        tensors: training.tensors,
        // To learn the text, or to forget it: a forgetting is always merged.
        aim: training.aim ?? ("learn" as const),
        // The recipe the engine trains it by, exactly as the yes named it.
        ...(training.recipe ? { recipe: training.recipe.text } : {}),
        // A forgetting's rows to keep, as the yes named them.
        ...(training.retain
          ? {
              retain: {
                repo: training.retain.repo,
                revision: training.retain.revision,
                file: training.retain.file,
                column: training.retain.column,
                ...(training.retain.image === undefined ? {} : { image: training.retain.image }),
              },
            }
          : {}),
        // A teaching of how readily it refuses: what it shows of its rows is not kept.
        ...(training.refuses ? { refuses: training.refuses } : {}),
      },
    };
    const taken = await takeTheTable(
      ctx,
      request,
      model,
      args.run,
      { training: training._id },
      work,
    );
    // From here the training runs, for this one job.
    if (taken.ok && training.state === "planned") {
      await ctx.db.patch(training._id, { state: "running", run: args.run });
    }
    return taken;
  },
});

/**
 * Uses up the yes to a change of a kind, for one job, and puts that job at the model's
 * operating table. What is made is what was approved: the kind and its settings as the
 * records have them.
 */
export const useForMethod = serverMutation({
  args: { person: v.string(), request: v.id("requests"), run: v.string() },
  handler: async (ctx, args) => {
    const request = await theirRequest(ctx, args.person, args.request);
    const no = (why: string) => ({ ok: false as const, why });
    if (args.run.length < 8 || args.run.length > 200) return no("A job is named by its run.");
    if (request.action !== "method" || !request.about.method || !request.model) {
      return no("Only a yes to a change of a kind is used by this job.");
    }
    const method = await ctx.db.get(request.about.method);
    const model = await ctx.db.get(request.model);
    if (!method || !model) return no("What this yes was for is no longer there.");
    // A direct edit of tensors is no longer made, whatever was said yes to before.
    if (aDirectEdit(method.settings)) return no(NO_DIRECT_EDIT);
    const settings = method.settings;
    const work = {
      ok: true as const,
      model: forTheJob(model),
      method: {
        id: method._id,
        settings:
          settings.kind === "merge"
            ? // What a merge lays over, whole, and what it combines from three states:
              // nothing else of its plan goes to the job.
              {
                kind: settings.kind,
                tensors: settings.tensors,
                combined: (settings.combined ?? []).map((each) => ({
                  name: each.name,
                  shared: each.shared,
                  ours: each.ours,
                  theirs: each.theirs,
                  ...(each.scales ? { scales: each.scales } : {}),
                })),
              }
            : // What a pull brings, as it was compared: the job has the engine compare it
              // again, and stages it only where it is the same.
              {
                kind: settings.kind,
                to: settings.to,
                files: settings.files,
                tensors: settings.tensors,
                merged: settings.merged,
              },
      },
    };
    const taken = await takeTheTable(ctx, request, model, args.run, { method: method._id }, work);
    // From here it is being made, by this one job.
    if (taken.ok && method.state === "planned") {
      await ctx.db.patch(method._id, { state: "running", run: args.run });
    }
    return taken;
  },
});

/**
 * Uses up the yes to post a model, for one job, and writes down that the posting began.
 * The model's operating table is not taken: posting changes nothing in the model. The
 * same job may ask again, after a restart, and gets the same answer while the model's
 * history stands where it stood. Any other job is refused, and so is a yes given before
 * the model's history moved.
 */
export const usePublish = serverMutation({
  args: { person: v.string(), request: v.id("requests"), run: v.string() },
  handler: async (ctx, args) => {
    const request = await theirRequest(ctx, args.person, args.request);
    const no = (why: string) => ({ ok: false as const, why });
    if (args.run.length < 8 || args.run.length > 200) return no("A job is named by its run.");
    if (request.action !== "publish" || !request.about.repo || !request.model) {
      return no("Only a yes to post a model is used by this job.");
    }
    const model = await ctx.db.get(request.model);
    if (!model || model.person !== args.person || model.going !== undefined) {
      return no("What this yes was for is no longer there.");
    }
    const repo = request.about.repo;
    // What its card says: the model's history up to the commit that is posted, and no
    // further. A history that cannot be read up to it is not posted at all.
    const cardOf = async (head: Id<"commits">) => {
      const audit = await auditOf(ctx, model);
      // A copy with no change of its own yet is posted with the changes it began with.
      if (audit.copy?.commit === head) {
        return { ...audit, changes: audit.changes.slice(0, audit.copy.kept) };
      }
      const at = audit.changes.findIndex((change) => change.commit === head);
      return at < 0 ? null : { ...audit, changes: audit.changes.slice(0, at + 1) };
    };
    const unread = () =>
      no("The model's history could not be read up to what would be posted. Nothing was posted.");
    const work = (
      publication: Id<"publications">,
      head: Id<"commits">,
      audit: NonNullable<Awaited<ReturnType<typeof cardOf>>>,
    ) => ({
      ok: true as const,
      publication,
      repo,
      // A pull request on that repository, in the place of a posting to the person's own.
      pull: request.about.pull === true,
      // What the yes said of who can read it: the engine refuses where that is no longer so.
      readByAll: request.about.readByAll === true,
      head,
      model: { ...forTheJob(model), license: model.license },
      audit,
    });
    if (request.state === "used") {
      const [posting] = await ctx.db
        .query("publications")
        .withIndex("by_run", (q) => q.eq("run", args.run))
        .take(1);
      const theirs = request.run === args.run && posting?.request === request._id;
      if (!theirs || posting === undefined) return no("This yes was already used.");
      if (posting.state !== "posting") return no("This posting has ended.");
      if (posting.commit !== model.head) {
        return no("The model changed since this posting began. It has to be asked again.");
      }
      const audit = await cardOf(posting.commit);
      return audit ? work(posting._id, posting.commit, audit) : unread();
    }
    if (request.state === "denied") return no("The person said no.");
    if (request.state !== "approved" || request.said === undefined) {
      return no("There is no yes to use.");
    }
    if ((request.decidedAt ?? 0) + USE_WITHIN < Date.now()) {
      await withdraw(ctx, request, "The yes waited too long to be used.");
      return no("The yes waited too long to be used. It has to be asked again.");
    }
    // The model's history stands where the person saw it. If anything was kept or undone
    // since their yes, the yes was not for this.
    const said = JSON.parse(request.shown) as { head?: unknown };
    if (model.head === undefined || said.head !== model.head) {
      const why = "The model changed since the yes. It has to be asked again.";
      await withdraw(ctx, request, why);
      return no(why);
    }
    const still = await stillSo(ctx, request);
    if (!still.so) {
      await withdraw(ctx, request, still.why);
      return no(still.why);
    }
    const audit = await cardOf(model.head);
    if (!audit) {
      await withdraw(ctx, request, "The model's history could not be read.");
      return unread();
    }
    await ctx.db.patch(request._id, { state: "used", run: args.run });
    const publication = await ctx.db.insert("publications", {
      person: args.person,
      model: model._id,
      request: request._id,
      run: args.run,
      commit: model.head,
      repo,
      ...(request.about.pull ? { pullRequest: true as const } : {}),
      state: "posting",
      line: request.about.pull
        ? "Getting the model ready for a pull request."
        : "Getting the model ready to post.",
      at: Date.now(),
    });
    return work(publication, model.head, audit);
  },
});
