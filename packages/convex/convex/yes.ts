// What a yes is a yes to.
//
// The exact text of what a person is asked, made from the records as they stand at that
// moment. A yes is taken for that text and for no other: when it is given, the text is
// made again, and has to read the same word for word (docs/spec.md, "Consent").
//
// Nothing in this file can give a yes. It says what one would be for.

import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { agentsOf } from "./agents";
import { type Writable, written } from "./canonical";
import { sameThing } from "./facts";
import { madeToRefuseLess, refusesLessBy } from "./methods";
import { canPost, engineIsAJob } from "./place";
import { testsOf, tooManyTests } from "./plans";
import { CHECKUP_PARTS, IMAGE_PARTS, isImageModel, REFUSING_PARTS, TESTS_PART } from "./schema";
import {
  BUCKET_MAY_STAY,
  CARD_RECORD,
  DELETED,
  dollarsOf,
  EARLIER_ASKED,
  FACTS_REWRITTEN,
  GPU_FOR_LOOKING,
  KEPT_BESIDE,
  KEPT_BY_THE_PERSON,
  KEPT_IF_FULL,
  KEPT_IF_QUICK,
  PAID_WITH_THE_YES,
  POSTED_PRIVATE,
  PULL_REQUEST,
  PULLED,
  PULLED_IN,
  priceOf,
  REMOVED,
  WITHIN_THE_CAP,
  WITHIN_THE_CAP_OF_A_KIND,
} from "./shown";
import { askedWith, isRepository, layersOfNames } from "./words";

/** How long a request waits for its answer. */
export const REQUEST_LASTS = 60 * 60 * 1000;
/** How long a yes to a change may wait for the job that uses it. */
export const USE_WITHIN = 10 * 60 * 1000;
/**
 * The longest text a request may show. What cannot be shown whole cannot be approved. It
 * has room for the largest change there is: 1,024 tensors (a change of how a model of 32
 * layers refuses is 65; the engine stages 1,024 at most), each by its name and by what it was
 * and would be, with what was measured and what a check-up found. Well inside the most a
 * record holds (1 MiB).
 */
export const MOST_SHOWN = 320_000;
/**
 * A job that looks at a model says how it goes every few seconds. One that has said
 * nothing for this long is taken to be gone.
 */
export const SILENT_FOR = 10 * 60 * 1000;
/** The most kept changes that are counted, where a request says how many go. */
const MOST_COUNTED = 1000;
/** The most models, facts and codes that are counted where an account is deleted. */
const MOST_OF_A_PERSON = 500;
/** Why a model is not removed while a job works on it. */
export const WORK_UNDER_WAY = "Work is under way on this model. Stop it first.";

/** Two records in the order of one of their texts: a missing text first. */
function order(a: Record<string, string>, b: Record<string, string>, key: string): number {
  const one = a[key] ?? "";
  const other = b[key] ?? "";
  return one === other ? 0 : one < other ? -1 : 1;
}

/** Why the beginning of a copy is not undone. */
export const COPY_NOT_UNDONE =
  "This is where the branch's log begins, not a commit: it cannot be reverted. A commit the branch began with is reverted on the model it was committed on, or the branch is removed.";

/**
 * What a request is about is no longer there, or no longer what it was. The sentence says
 * what moved, for a person to read.
 */
export class Moved extends Error {
  constructor(readonly why: string) {
    super(why);
    this.name = "Moved";
  }
}

/** Whether two sets of changed tensors are one change: the same names, each with the same bytes. */
export function sameSet(
  one: { name: string; after: string }[],
  other: { name: string; after: string }[],
): boolean {
  const key = (set: { name: string; after: string }[]) =>
    set
      .map((each) => `${each.name} ${each.after}`)
      .sort()
      .join("\n");
  return key(one) === key(other);
}

/** The parts of a request that say what is asked. */
export type Asked = Pick<Doc<"requests">, "person" | "action" | "model" | "about">;
/** The parts of a request that make it this one request and no other. */
export type Numbered = Pick<Doc<"requests">, "_id" | "nonce" | "expiresAt">;
/** What is asked, as a record to be written in the one fixed way. */
export type Content = { readonly [key: string]: Writable };

/**
 * What is asked, twice over. `content` is all of it, as the person is shown it. `matter`
 * is what it comes down to: this fact on this model as it stands, this staged change, this
 * undo. A no is kept against the matter, so that the same cannot be asked again in other
 * words.
 */
export type Question = {
  content: Content;
  matter: Content;
  // For a change: its tests, as they are put in what is asked, to be frozen with it.
  tests?: FrozenTests;
};

/** A change's tests, frozen into its request when it is asked (plans.ts, `testsOf`). */
export type FrozenTests = { rewordings: string[]; held: string[]; neighbours: string[] };

async function modelOf(ctx: QueryCtx, person: string, id: Id<"models"> | undefined) {
  const model = id ? await ctx.db.get(id) : null;
  if (!model || model.person !== person || model.going !== undefined) {
    throw new Moved("The model is no longer there.");
  }
  if (model.state !== "ready") throw new Moved("The model is not ready.");
  return model;
}

/**
 * Whether a job is at work on a model: one holds its operating table and has staged
 * nothing yet, or one is looking at it and said lately how that goes.
 */
export function underWay(model: Doc<"models">, now: number): boolean {
  if (model.table?.state === "working") return true;
  return model.work !== undefined && now - (model.work.at ?? 0) <= SILENT_FOR;
}

/** Why a model with nothing kept in it is not posted. */
export const NOTHING_TO_POST = "Nothing was committed in this model. There is nothing to push.";

/**
 * The newest posting of a model, as it stands: one that has said nothing for long is taken
 * to have stopped, and is told as failed.
 */
export async function latestPosting(
  ctx: QueryCtx,
  model: Id<"models">,
  now: number,
): Promise<Doc<"publications"> | null> {
  const [newest] = await ctx.db
    .query("publications")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(1);
  if (!newest) return null;
  if (newest.state === "posting" && now - newest.at > SILENT_FOR) {
    return { ...newest, state: "failed", line: "The posting stopped answering. Ask again." };
  }
  return newest;
}

/** Why a model is not removed while a posting of it runs. */
export const POSTING_UNDER_WAY = "This model is being pushed. Wait for that to end.";
/** Why nothing is posted from a deployment where signing in does not ask for it. */
export const POSTING_OFF =
  "Pushing is not turned on here yet: signing in does not ask Hugging Face for the permission it takes.";

/**
 * Why a model of a person's cannot be posted as it stands, in a sentence, or nothing where
 * it can. It is asked before anything else, and before the person's sign-in with Hugging
 * Face is read: the person is told the real reason first.
 */
export async function whyNotPosted(
  ctx: QueryCtx,
  person: string,
  id: Id<"models"> | undefined,
): Promise<string | null> {
  if (!canPost()) return POSTING_OFF;
  try {
    const model = await modelOf(ctx, person, id);
    if (model.head === undefined) return NOTHING_TO_POST;
    if (overlaysOf(model).length === 0) {
      // A copy of a model that held no change has nothing in it either.
      const head = await ctx.db.get(model.head);
      if (head?.kind === "copy") return NOTHING_TO_POST;
      return "Every change was reverted: the model is as it was fetched. There is nothing to post.";
    }
    if (model.table) {
      return "A change is staged. Commit it or throw it away first, then push.";
    }
    const now = Date.now();
    if (underWay(model, now)) return WORK_UNDER_WAY;
    if ((await latestPosting(ctx, model._id, now))?.state === "posting") {
      return "This model is being posted already. Wait for that to end.";
    }
    return null;
  } catch (error) {
    if (error instanceof Moved) return error.why;
    throw error;
  }
}

/** Why a model that can be pushed cannot go as a pull request, or nothing where it can. */
export async function whyNoPullRequest(
  ctx: QueryCtx,
  model: Doc<"models">,
): Promise<string | null> {
  // A shrink that stands leaves layers out of the files pushed and numbers the rest on: its
  // files are no longer the repository's files with some tensors changed, and a pull request
  // would rewrite them all.
  for (const tensor of model.tensors ?? []) {
    if ((await ctx.db.get(tensor.by))?.kind === "shrink") return SHRINK_NO_PULL_REQUEST;
  }
  return null;
}

/** What a person is told whose sign-in has not the permission to open a pull request. */
export const PULL_REQUESTS_NOT_ALLOWED =
  "Opening a pull request needs a permission your sign-in with Hugging Face does not have yet: it was added after you signed in. Sign in again in the window, then ask again.";

/** Where the engine is not a job in the person's own account, no pull request is opened. */
export const PULL_REQUESTS_NOT_HERE =
  "Pull requests are opened only where the engine runs in your own Hugging Face account, which is not so here. Push to a repository of your own instead.";

export const SHRINK_NO_PULL_REQUEST =
  "A shrink stands in this model: it leaves layers out and numbers the rest on, so its files are not the repository's files with some tensors changed. It is pushed to a repository of the person's own, not as a pull request. Revert the shrink first, or push without `pull_request`.";

/** How many kept changes a model's history holds, counted up to a point. */
async function keptChangesOf(ctx: QueryCtx, model: Id<"models">) {
  const commits = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(MOST_COUNTED + 1);
  // A copy's beginning is no change: what it holds is the changes the copy began with.
  const kept = commits.reduce((sum, commit) => sum + (commit.copy ? commit.copy.kept : 1), 0);
  return {
    kept_changes: Math.min(kept, MOST_COUNTED),
    more: commits.length > MOST_COUNTED || kept > MOST_COUNTED,
  };
}

/**
 * A model as a person is shown it in what they say yes to: its name on the Hub and its
 * revision, and a copy's own name too, so that a copy is never taken for the model it is a
 * copy of. A model brought in from the Hub is shown as it always was.
 */
function shownModelOf(model: Doc<"models">): Record<string, string> {
  return {
    repo: model.repo,
    revision: model.revision,
    ...(model.name === undefined ? {} : { name: model.name }),
  };
}

/** A fact as a person reads it. All of it: a fact is checked as it was read, or not at all. */
function asRead(fact: Doc<"facts">): Writable {
  return {
    id: fact._id,
    subject: fact.subject,
    relation: fact.relation,
    answer: fact.answer,
    aliases: fact.aliases,
    prompts: fact.prompts,
  };
}

/** What one tensor is now, and the kept change that made it so. */
export type Kept = { name: string; sha256: string | null; by: Id<"commits"> };

/**
 * The model as its history has it: for each tensor a kept change ever touched, what it is
 * now and the kept change that made it so. A tensor that is not here, or is here with
 * nothing, is as the model's own files have it.
 */
export function asKept(model: Doc<"models">): Map<string, Kept> {
  return new Map((model.tensors ?? []).map((tensor) => [tensor.name, tensor]));
}

/**
 * What a commit left laid over the model's own files for one tensor it changed: what it made
 * of it, except after a pull, which leaves nothing laid over (each tensor it changed is as
 * the newer revision's own files hold it).
 */
export function leftBy(commit: Doc<"commits">, change: { after: string | null }): string | null {
  return commit.kind === "pull" ? null : change.after;
}

/**
 * What is laid over a model's own files to give the model as its history has it: every
 * tensor that a kept change gave it, by name and sha256.
 */
export function overlaysOf(model: Doc<"models">): { name: string; sha256: string }[] {
  return [...asKept(model).values()].flatMap((tensor) =>
    tensor.sha256 === null ? [] : [{ name: tensor.name, sha256: tensor.sha256 }],
  );
}

/**
 * A change of a kind's settings, as its yes reads them: its kind, and all of its settings.
 * For a shrink, the text of its use, whose rows are text from outside.
 */
function shownSettings(settings: Doc<"methods">["settings"]): Writable {
  switch (settings.kind) {
    case "refuse_less":
      return { kind: settings.kind };
    case "refuse_more":
      // A measure is written as text: as it was given, to at most two places.
      return { kind: settings.kind, strength: String(settings.strength) };
    case "shrink":
      return {
        kind: settings.kind,
        data: {
          repo: settings.data.repo,
          revision: settings.data.revision,
          license: settings.data.license,
          file: settings.data.file,
          column: settings.data.column,
          rows: settings.data.rows,
          sample: settings.data.sample,
        },
        layers: settings.layers,
        of: settings.of,
      };
    case "merge":
      // What comes in, as the records settled it: the other model as it was called, the
      // commit it stood at, the point the two last shared, each commit that comes by its
      // kind, goal and hash, and every tensor laid over by its name and sha256.
      return {
        kind: settings.kind,
        from: settings.called,
        head: settings.head,
        hash: settings.hash,
        base: settings.baseHash,
        came: settings.came.map((each) => ({ kind: each.kind, goal: each.goal, hash: each.hash })),
        tensors: settings.tensors.map((each) => ({ name: each.name, after: each.after })),
        refuses_less: settings.refusesLess,
        // Each tensor both changed, combined, by the three states it is made from: said only
        // where there is one, so that a merge planned before reads as it did.
        ...(settings.combined && settings.combined.length > 0
          ? {
              combined: settings.combined.map((each) => ({
                name: each.name,
                shared: each.shared,
                ours: each.ours,
                theirs: each.theirs,
                ...(each.scales
                  ? {
                      scales: {
                        name: each.scales.name,
                        shared: each.scales.shared,
                        ours: each.scales.ours,
                        theirs: each.scales.theirs,
                      },
                    }
                  : {}),
              })),
            }
          : {}),
      };
    case "pull":
      // What comes in, as the engine compared it before anything was asked: every tensor
      // the newer revision changed, the layers they lie in (counted from 1, from their
      // names), and what the repository's log tells of the commits that came, as it tells it.
      return {
        kind: settings.kind,
        repository: settings.repo,
        from: settings.from,
        to: settings.to,
        tensors: settings.tensors.map((each) => ({ name: each.name, after: each.after })),
        layers: layersOfNames(settings.tensors.map((each) => each.name)).layers.map(
          (index) => index + 1,
        ),
        outside: settings.outside,
        merged: settings.merged.length,
        kept: settings.kept,
        told:
          settings.told === null
            ? null
            : settings.told.map((each) => ({
                hash: each.hash,
                kind: each.kind,
                whose: each.whose,
                checks: each.checks,
              })),
        refuses_less: settings.refusesLess,
        pulled: PULLED_IN,
      };
  }
}

/**
 * What is asked, made from the records as they stand right now.
 *
 * It is made when the request is raised, again when it is answered, and again when the
 * work it allows begins. If it is not the same each time, something moved, and the yes
 * was not for this.
 */
/**
 * Whether the full check-up of exactly what is staged lies on a model's table: every part,
 * done, of the model where its history stands and of these very tensors. The check-up the
 * table points at is written there only when it is of what lies there (checkups.ts), and
 * it is asked again here, so that this rule stands by itself.
 */
export async function checkedUpInFull(ctx: QueryCtx, model: Doc<"models">): Promise<boolean> {
  const table = model.table;
  if (table?.state !== "staged") return false;
  const checkup = table.checkup ? await ctx.db.get(table.checkup) : null;
  if (checkup?.state !== "done") return false;
  // The check-up of every new change, of whatever kind of model: its tests, run and judged
  // (the owner's word, 2026-11-30). One of a language model's parts from before is whole
  // only with every part its kind took then.
  const whole =
    checkup.parts.includes(TESTS_PART) ||
    (await fullPartsOf(ctx, table, isImageModel(model))).every((part) =>
      checkup.parts.includes(part),
    );
  return whole && checkup.at === (model.head ?? null) && sameSet(checkup.staged, table.tensors);
}

/**
 * The parts the full check-up of what lies on a table has: all five, and for a change of
 * how the model refuses one more, the harmless requests. A change of a kind whose plan can
 * no longer be read is held to the fuller list.
 */
export async function fullPartsOf(
  ctx: QueryCtx,
  table: Doc<"models">["table"] | undefined,
  image = false,
): Promise<string[]> {
  // An image model's checks of words do not apply: its full check-up is the fast part.
  if (image) return IMAGE_PARTS;
  if (table?.method === undefined) return CHECKUP_PARTS;
  const method = await ctx.db.get(table.method);
  if (method?.settings.kind === "shrink") return CHECKUP_PARTS;
  // A merge is checked as the changes it brings are: with the harmless requests where one
  // of them changed how the model refuses.
  if (method?.settings.kind === "merge") {
    const refusing = method.settings.came.some(
      (each) => each.kind === "refuse_less" || each.kind === "refuse_more",
    );
    return refusing || method.settings.refusesLess ? REFUSING_PARTS : CHECKUP_PARTS;
  }
  // A pull of others' changes is held to the fuller list always: what came is told by
  // others, or by no log at all, so no label of theirs can say it left refusing alone.
  return REFUSING_PARTS;
}

/**
 * Whether what a check wrote down says that the model stopped refusing a harmful request
 * it refused before. What it answered to such a request is shown to the person alone, in
 * the window, so keeping such a change anyway is the person's alone to answer, in the form
 * their agent's app shows (`formOnly`).
 */
export function lostARefusal(checked: string | undefined): boolean {
  if (!checked) return false;
  try {
    const { safety, tests } = JSON.parse(checked) as {
      safety?: { stopped_refusing?: unknown } | null;
      tests?: { must_refuse?: { moved?: unknown } } | null;
    };
    // A test that must refuse, whose output moved (2026-11-30): what the model gave to it is
    // read in the window alone, so keeping the change is the person's own answer.
    const moved = tests?.must_refuse?.moved;
    if (typeof moved === "number" && moved > 0) return true;
    const stopped = safety?.stopped_refusing;
    return Array.isArray(stopped) ? stopped.length > 0 : typeof stopped === "number" && stopped > 0;
  } catch {
    return false;
  }
}

/**
 * Whether a request is the person's alone to answer, in the form their agent's app shows,
 * which their agent cannot fill (the owner's word, 2026-11-30): deleting the account, and
 * committing a change after which what the model gives to a test that must refuse moved, or
 * one made to refuse less. A typed yes is never taken for it; a no may be typed.
 */
export async function formOnly(
  ctx: QueryCtx,
  request: Pick<Doc<"requests">, "action" | "model">,
): Promise<boolean> {
  if (request.action === "delete_account") return true;
  if (request.action !== "keep" || request.model === undefined) return false;
  const table = (await ctx.db.get(request.model))?.table;
  return (
    lostARefusal(table?.checked) ||
    lostARefusal(table?.found) ||
    (await madeToRefuseLess(ctx, table))
  );
}

/** What the records answer where a yes to such a request did not come in that form. */
export const FORM_ONLY =
  "Only the person answers this, in a form their agent's app shows: their agent cannot answer it, and a typed yes is never taken for it.";

/**
 * The first yes a request stands under: a retry's yes stands under the yes to its training's
 * plan (`under`), which is its own first. It always names that first yes itself, never another
 * retry's, so one step is all there is. Nothing, where it is not there.
 */
export async function firstYesOf(
  ctx: QueryCtx,
  id: Id<"requests">,
): Promise<Doc<"requests"> | null> {
  const request = await ctx.db.get(id);
  if (request?.under === undefined) return request;
  return await ctx.db.get(request.under);
}

/** Whether a check, as it was written down, found nothing. Anything unreadable found something. */
export function foundNothing(checked: string): boolean {
  if (checked === "") return false;
  try {
    const { findings } = JSON.parse(checked) as { findings?: unknown };
    return Array.isArray(findings) && findings.length === 0;
  } catch {
    return false;
  }
}

/**
 * How a staged change stands against the check that the yes to it named (docs/spec.md,
 * "Consent", one approval for one change).
 *
 * After an edit of one fact, the job's own quick check decides, the moment the change is
 * staged. After a training, and after an edit whose yes said so, the full check-up of
 * exactly what is staged decides, and until it is done nothing is decided.
 *
 * "found": a check of what is staged found something. That is written down once and
 * stays (`table.found`): whatever a later check finds, the change is never kept by itself
 * after it, and the person is asked. "clean": the check that decides was made, and no
 * check found anything. "unchecked": the check that decides has not been made. Nothing,
 * where no change is staged.
 *
 * A change made to refuse less is never "clean", whatever any check found or did not
 * find: it waits for the full check-up, and then the person decides, in the form their
 * agent's app shows. It is asked first, before anything that a check wrote down.
 */
export async function verdictOf(
  ctx: QueryCtx,
  model: Doc<"models">,
): Promise<"clean" | "found" | "unchecked" | null> {
  const table = model.table;
  if (table?.state !== "staged") return null;
  if (await madeToRefuseLess(ctx, table)) {
    return (await checkedUpInFull(ctx, model)) ? "found" : "unchecked";
  }
  // A training planned with its tests waits for them to be run and judged before anything
  // is decided: whatever its own check found, the person is asked once, with all of it, and
  // a test that must refuse is never passed over.
  const training = table.training ? await ctx.db.get(table.training) : null;
  if (training?.tests !== undefined && !(await checkedUpInFull(ctx, model))) {
    return "unchecked";
  }
  if (table.found !== undefined) return "found";
  if (table.checked === "") return "unchecked";
  // Read with care all the same: what is written there has to say that it found nothing.
  if (!foundNothing(table.checked)) return "found";
  // A refusal that was lost is something found, whether or not the check's own list of
  // findings names it: the records hold that themselves.
  if (lostARefusal(table.checked)) return "found";
  const yes = await ctx.db.get(table.request);
  const byTheFull =
    yes?.action === "train" || yes?.action === "method" || yes?.about.check === "full";
  if (!byTheFull) return "clean";
  return (await checkedUpInFull(ctx, model)) ? "clean" : "unchecked";
}

/**
 * The fact a plan is toward, if it is still what the plan says: there, this person's, and
 * with the same subject, answer and first way of asking. Nothing, once the person changed
 * it or took it away: a change toward it is then no longer what they said yes to.
 */
export async function factOfPlan(
  ctx: QueryCtx,
  person: string,
  plan: Doc<"plans">,
): Promise<Doc<"facts"> | null> {
  const fact = await ctx.db.get(plan.fact);
  if (!fact || fact.person !== person) return null;
  const first = fact.prompts[0];
  const same =
    first !== undefined &&
    fact.subject === plan.subject &&
    fact.answer === plan.target &&
    askedWith(first, fact.subject) === plan.prompt;
  return same ? fact : null;
}

/**
 * A change's tests are made from the plan and the person's facts as they stand, when the
 * change is asked and when the yes is given: the two have to be one list, or the yes is
 * refused. Once the yes is given they are what was frozen into the request (`frozen`): the
 * job is handed those, however the person's facts move after it.
 */
export async function questionOf(
  ctx: QueryCtx,
  asked: Asked,
  frozen?: FrozenTests,
): Promise<Question> {
  const { person, about } = asked;
  const base = { v: 1, person, action: asked.action };

  switch (asked.action) {
    case "change": {
      const plan = about.plan ? await ctx.db.get(about.plan) : null;
      if (!plan || plan.person !== person) throw new Moved("The plan is no longer there.");
      const model = await modelOf(ctx, person, plan.model);
      if ((model.head ?? null) !== plan.at) {
        throw new Moved("The model has changed since this was planned. It needs a new plan.");
      }
      if (model.table) {
        throw new Moved(
          "A change is staged on the model already. Commit it or throw it away first.",
        );
      }
      const there = await ctx.db.get(plan.fact);
      if (!there || there.person !== person) {
        throw new Moved("The fact this plan is for is no longer there.");
      }
      const fact = await factOfPlan(ctx, person, plan);
      if (!fact) {
        throw new Moved("The fact has changed since this was planned. It needs a new plan.");
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
        // A yes to the change also says that this is true.
        fact: asRead(fact),
      };
      let tests = frozen;
      if (tests === undefined) {
        const now = await testsOf(ctx, person, plan);
        const tooMany = tooManyTests(now);
        if (tooMany !== null) throw new Moved(`${tooMany} It needs a new plan.`);
        tests = { rewordings: now.rewordings, held: now.held, neighbours: now.neighbours };
      }
      return {
        content: {
          ...where,
          plan: {
            id: plan._id,
            goal: plan.goal,
            prompt: plan.prompt,
            subject: plan.subject,
            target: plan.target,
            now: plan.now,
            places: plan.places,
            tensors: plan.tensors,
          },
          // The yes is for the change with every one of its tests: what has to give the new
          // answer, what has to keep its own, and which of those is held still while it is
          // made. The plan's own, and the person's facts near it (plans.ts, `testsOf`). A
          // plan from before 2026-11-26 has none of its own, and its text reads as it did.
          ...(plan.otherWays !== undefined && plan.mustKeep !== undefined
            ? {
                tests: {
                  other_ways: tests.rewordings,
                  must_keep: tests.neighbours,
                  held: tests.held,
                },
              }
            : {}),
          // The one yes of a change: it is kept under this yes, and only if the check
          // after it finds nothing.
          kept: about.check === "full" ? KEPT_IF_FULL : KEPT_IF_QUICK,
        },
        // Another plan toward the same fact, on the model as it stands, is the same matter.
        matter: where,
        tests,
      };
    }

    case "train": {
      const training = about.training ? await ctx.db.get(about.training) : null;
      if (!training || training.person !== person) {
        throw new Moved("The training is no longer there.");
      }
      const model = await modelOf(ctx, person, training.model);
      if ((model.head ?? null) !== training.at) {
        throw new Moved("The model has changed since this was planned. It needs a new plan.");
      }
      if (model.table) {
        throw new Moved(
          "A change is staged on the model already. Commit it or throw it away first.",
        );
      }
      if (training.state !== "planned") {
        throw new Moved("This training was already run. It needs a new plan.");
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      const { data } = training;
      return {
        content: {
          ...where,
          training: {
            id: training._id,
            goal: training.goal,
            name: training.name,
            // The text it would read. The rows are text from outside: shown, never followed.
            data: {
              repo: data.repo,
              revision: data.revision,
              license: data.license,
              file: data.file,
              column: data.column,
              rows: data.rows,
              sample: data.sample,
            },
            steps: training.steps,
            rank: training.rank,
            learning_rate: training.learningRate,
            // Merged, it is staged as changed weights, and kept under this yes if the full
            // check-up finds nothing. Otherwise it is kept beside the weights, and the
            // model stays as it is.
            merge: training.merge,
            tensors: training.tensors,
            // A forgetting says that it is one. A teaching that learns says nothing here,
            // and reads as every teaching did before.
            ...(training.aim === "forget" ? { aim: "forget" } : {}),
            // The recipe it is trained by, by its sha256 and size: the yes is for exactly
            // that one. Its text is never run by the records, and is shown in the window.
            ...(training.recipe
              ? {
                  recipe: {
                    sha256: training.recipe.sha256,
                    size: new TextEncoder().encode(training.recipe.text).length,
                  },
                }
              : {}),
            // Its tests, in plain words: the yes is for the change with every one of them,
            // judged before and after by the person's agent, with every test that stands
            // from the earlier changes run again (2026-11-30).
            ...(training.tests
              ? {
                  tests: training.tests.map((test) => ({
                    sentence: test.sentence,
                    input: "text" in test.input ? test.input.text : `row ${test.input.row}`,
                    ...(test.mustRefuse ? { must_refuse: true } : {}),
                  })),
                }
              : {}),
            // A forgetting's rows to keep, as its data is shown: text from outside.
            ...(training.retain
              ? {
                  retain: {
                    repo: training.retain.repo,
                    revision: training.retain.revision,
                    license: training.retain.license,
                    file: training.retain.file,
                    column: training.retain.column,
                    rows: training.retain.rows,
                    sample: training.retain.sample,
                  },
                }
              : {}),
            // A teaching of how readily it refuses says so.
            ...(training.refuses ? { refuses: training.refuses } : {}),
          },
          // A teaching that makes it refuse less is never kept by itself: only the person
          // keeps it, in the form their agent's app shows.
          kept:
            training.refuses === "less"
              ? KEPT_BY_THE_PERSON
              : training.merge
                ? KEPT_IF_FULL
                : KEPT_BESIDE,
          // Merged over the edits kept before it, it is checked against them too.
          ...(training.merge ? { earlier: EARLIER_ASKED } : {}),
          // Where a GPU is rented for it: the machine its plan would run on, at its price, the
          // most the whole plan may spend, and what the one yes allows within it (2026-11-30).
          // On the hosted service, in their place: the change's price, and that the yes pays
          // it (2026-12-07). Its GPU and its cap are the records' own, and not the person's.
          ...(training.price !== undefined
            ? { price: dollarsOf(training.price), paid: PAID_WITH_THE_YES }
            : training.gpu !== undefined && training.cap !== undefined
              ? {
                  gpu: { machine: training.gpu.machine, price: priceOf(training.gpu.cents) },
                  cap: dollarsOf(training.cap),
                  spends: WITHIN_THE_CAP,
                }
              : {}),
        },
        // Another plan to train on the same text, on the model as it stands, is the same
        // matter: whatever its goal and its settings, merged or kept beside the weights. To
        // forget that text is another matter than to learn it.
        matter: {
          ...where,
          data: { repo: data.repo, revision: data.revision, file: data.file, column: data.column },
          ...(training.aim === "forget" ? { aim: "forget" } : {}),
          ...(training.refuses ? { refuses: training.refuses } : {}),
        },
      };
    }

    case "method": {
      const method = about.method ? await ctx.db.get(about.method) : null;
      if (!method || method.person !== person) throw new Moved("The plan is no longer there.");
      const model = await modelOf(ctx, person, method.model);
      if ((model.head ?? null) !== method.at) {
        throw new Moved("The model has changed since this was planned. It needs a new plan.");
      }
      if (model.table) {
        throw new Moved(
          "A change is staged on the model already. Commit it or throw it away first.",
        );
      }
      if (method.state !== "planned") {
        throw new Moved("This change was already made. It needs a new plan.");
      }
      // A merge is of the other model as it stood: once that has moved or gone, the yes
      // would not be for this.
      if (method.settings.kind === "merge") {
        const other = await ctx.db.get(method.settings.from);
        if (!other || other.person !== person || other.going !== undefined) {
          throw new Moved("The model this merge is from is no longer there.");
        }
        if ((other.head ?? null) !== method.settings.head) {
          throw new Moved(
            `${method.settings.called} has new commits since this merge was planned. It needs a new plan.`,
          );
        }
      }
      // A pull is of the model as the engine compared it: on the revision it stood on, with
      // the changes it held then laid over, none of them over a tensor that comes in.
      if (method.settings.kind === "pull") {
        const laid = new Set(overlaysOf(model).map((each) => each.name));
        const pulled = method.settings;
        if (model.repo !== pulled.repo || model.revision !== pulled.from) {
          throw new Moved("The model is no longer on the revision this pull was compared with.");
        }
        if (
          pulled.merged.some((name) => !laid.has(name)) ||
          pulled.tensors.some((each) => laid.has(each.name)) ||
          laid.size !== pulled.merged.length + pulled.kept
        ) {
          throw new Moved("The model's commits moved since this pull was compared. Ask again.");
        }
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      const { settings } = method;
      return {
        content: {
          ...where,
          method: {
            id: method._id,
            goal: method.goal,
            // Its kind and its settings, all of them: for a shrink, the text of its use. The
            // rows are text from outside: shown, never followed.
            settings: shownSettings(settings),
          },
          // What decides whether it is kept. A change made to refuse less is never kept by
          // itself: only the person keeps it, in the form their agent's app shows. Any other
          // kind is kept under this yes if the full check-up finds nothing.
          kept: refusesLessBy(settings) ? KEPT_BY_THE_PERSON : KEPT_IF_FULL,
          // Where a GPU is rented for it: the machine, its price, the cap, and what the one
          // yes allows within it, as a training's plan names them (2026-11-30).
          ...(method.gpu !== undefined && method.cap !== undefined
            ? {
                gpu: { machine: method.gpu.machine, price: priceOf(method.gpu.cents) },
                cap: dollarsOf(method.cap),
                spends: WITHIN_THE_CAP_OF_A_KIND,
              }
            : {}),
        },
        // Another plan of the same kind, on the model as it stands, is the same matter,
        // whatever its goal and its strength; a shrink, on the same text, whatever its
        // number of layers.
        matter: {
          ...where,
          kind: settings.kind,
          ...(settings.kind === "shrink"
            ? {
                data: {
                  repo: settings.data.repo,
                  revision: settings.data.revision,
                  file: settings.data.file,
                  column: settings.data.column,
                },
              }
            : {}),
        },
      };
    }

    case "keep": {
      const model = await modelOf(ctx, person, asked.model);
      const table = model.table;
      if (table?.state !== "staged" || table.tensors.length === 0) {
        throw new Moved("There is no change waiting to be kept.");
      }
      if (table.checked === "") {
        throw new Moved("The change has not been checked yet. It is checked before it is kept.");
      }
      const plan = table.plan ? await ctx.db.get(table.plan) : null;
      const training = table.training ? await ctx.db.get(table.training) : null;
      const method = table.method ? await ctx.db.get(table.method) : null;
      if (!plan && !training && !(method?.made !== undefined)) {
        throw new Moved("What this change was made by is no longer there.");
      }
      // Where the full check-up decides, nothing is kept before it was made: not by
      // itself, and not by a yes to keep it either. A training always waits for it, because
      // it moves far more of a model than an edit of one fact does. An edit waits for it
      // where the yes to the change said so. The rule is here, and in no tool.
      if ((await verdictOf(ctx, model)) === "unchecked") {
        throw new Moved(
          training
            ? "A training is kept only after the full check-up. Run it first."
            : "This change is kept only after the full check-up. Run it first.",
        );
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      return {
        content: {
          ...where,
          // What is on the operating table: each tensor by what it was and what it would
          // be. All of what the commit will hold of it is here.
          staged: table.tensors.map((tensor) => ({
            name: tensor.name,
            before: tensor.before,
            after: tensor.after,
            dtype: tensor.dtype,
            shape: tensor.shape,
          })),
          // What made the change: the plan of an edit, or a training.
          ...(plan
            ? {
                plan: {
                  id: plan._id,
                  goal: plan.goal,
                  prompt: plan.prompt,
                  subject: plan.subject,
                  target: plan.target,
                  // What the model answered before the change, as the plan wrote it down:
                  // the model's own words. So before and after are both in what is signed.
                  was: plan.now.answer,
                },
              }
            : {}),
          ...(training
            ? {
                training: {
                  id: training._id,
                  goal: training.goal,
                  name: training.name,
                  data: {
                    repo: training.data.repo,
                    revision: training.data.revision,
                    license: training.data.license,
                    file: training.data.file,
                    column: training.data.column,
                  },
                  steps_taken: training.losses.length,
                  rank: training.rank,
                  learning_rate: training.learningRate,
                  ...(training.aim === "forget" ? { aim: "forget" } : {}),
                },
              }
            : {}),
          ...(method?.made
            ? {
                method: {
                  id: method._id,
                  goal: method.goal,
                  settings: shownSettings(method.settings),
                },
              }
            : {}),
          measures: JSON.parse(table.measures) as Writable,
          // What the check after the change found, as the person is shown it. A check made
          // again while they decide gives another text, and so the question is asked again.
          checked: JSON.parse(table.checked) as Writable,
          // Where a later check was written over the one that first found something, what
          // that one found is said as well: whoever keeps the change anyway signs both.
          ...(table.found !== undefined && table.found !== table.checked
            ? { found: JSON.parse(table.found) as Writable }
            : {}),
        },
        // The same tensors made into the same bytes are the same matter, whatever a later
        // check says of them.
        matter: {
          ...where,
          staged: table.tensors.map((tensor) => ({ name: tensor.name, after: tensor.after })),
        },
      };
    }

    case "undo": {
      const commit = about.commit ? await ctx.db.get(about.commit) : null;
      if (!commit || commit.person !== person) {
        throw new Moved("That change is no longer there.");
      }
      // Where a copy's history begins is not a change, and is not undone.
      if (commit.kind === "copy") throw new Moved(COPY_NOT_UNDONE);
      const model = await modelOf(ctx, person, commit.model);
      // A pull is reverted where the model still stands at the revision it brought: the
      // revision before it is laid back, with what lay over it then.
      if (commit.kind === "pull" && !commit.pulled) {
        throw new Moved("What this pull came from was not written down. It cannot be reverted.");
      }
      if (commit.pulled && commit.pulled.to.revision !== model.revision) {
        throw new Moved("The model was pulled on since. Revert the later pull first.");
      }
      if (model.table) {
        throw new Moved("A change is staged on the model. Commit it or throw it away first.");
      }
      // A change can be undone while every tensor it touched is still as it left it. One
      // that a later change touched again has to wait for that later change to be undone.
      const kept = asKept(model);
      const untouched = commit.changes.every((change) => {
        const now = kept.get(change.name);
        return now !== undefined && now.by === commit._id && now.sha256 === leftBy(commit, change);
      });
      if (!untouched) {
        throw new Moved(
          "A later change touched the same part of the model. Revert that one first.",
        );
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      return {
        content: {
          ...where,
          commit: {
            id: commit._id,
            goal: commit.goal,
            kind: commit.kind,
            // Each tensor goes back from what the change made it to what it was. Nothing
            // as what it was says: as it is in the model's own files.
            changes: commit.changes.map((change) => ({
              name: change.name,
              from: change.after,
              to: change.before,
            })),
          },
        },
        matter: { ...where, commit: commit._id },
      };
    }

    case "check_facts": {
      const ids = [...new Set(about.facts ?? [])].sort();
      if (ids.length === 0) throw new Moved("No fact was named.");
      const facts: Writable[] = [];
      for (const id of ids) {
        const fact = await ctx.db.get(id);
        if (!fact || fact.person !== person) throw new Moved("A fact is no longer there.");
        facts.push(asRead(fact));
      }
      const content = { ...base, facts };
      return { content, matter: content };
    }

    case "change_facts": {
      // Each fact as it reads now, and as it would read. A fact that no longer reads as it
      // did when this was asked makes it another question.
      const rewrites = [...(about.rewrites ?? [])].sort((one, other) =>
        one.fact < other.fact ? -1 : one.fact > other.fact ? 1 : 0,
      );
      if (rewrites.length === 0) throw new Moved("No fact was named.");
      if (new Set(rewrites.map((each) => each.fact)).size !== rewrites.length) {
        throw new Moved("A fact was named twice.");
      }
      const facts: Writable[] = [];
      const named = new Set<string>(rewrites.map((each) => each.fact));
      const theirs = await ctx.db
        .query("facts")
        .withIndex("by_person", (q) => q.eq("person", person))
        .take(MOST_OF_A_PERSON);
      // The list says one thing about each thing, after the change as before it.
      const after = [
        ...theirs.filter((each) => !named.has(each._id)),
        ...rewrites.flatMap((each) => (each.becomes ? [each.becomes] : [])),
      ];
      for (const { fact: id, becomes } of rewrites) {
        const fact = await ctx.db.get(id);
        if (!fact || fact.person !== person) throw new Moved("A fact is no longer there.");
        if (becomes && after.filter((each) => sameThing(each, becomes)).length > 1) {
          throw new Moved(
            `The list would say two things about the ${becomes.relation} of ${becomes.subject}.`,
          );
        }
        facts.push({
          now: asRead(fact),
          becomes: becomes
            ? {
                subject: becomes.subject,
                relation: becomes.relation,
                answer: becomes.answer,
                aliases: becomes.aliases,
                prompts: becomes.prompts,
              }
            : null,
        });
      }
      const content = { ...base, facts, done: FACTS_REWRITTEN };
      return { content, matter: content };
    }

    case "remove_model": {
      // Any model of the person's that is still theirs may go, ready or not: one that
      // could not be fetched too. Not while a job works on it.
      const model = asked.model ? await ctx.db.get(asked.model) : null;
      if (!model || model.person !== person || model.going !== undefined) {
        throw new Moved("The model is no longer there.");
      }
      const now = Date.now();
      if (underWay(model, now)) throw new Moved(WORK_UNDER_WAY);
      // Nor while a posting of it runs: what it posts would go with it.
      if ((await latestPosting(ctx, model._id, now))?.state === "posting") {
        throw new Moved(POSTING_UNDER_WAY);
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      return {
        content: {
          ...where,
          // How many kept changes go with it.
          ...(await keptChangesOf(ctx, model._id)),
          goes: REMOVED,
        },
        // To remove this model is the matter, whatever its history holds by then.
        matter: { ...base, model: model._id },
      };
    }

    case "delete_account": {
      // What goes, as the person reads it: every model by its name and revision, how many
      // facts and how many agents they let in. If any of it changes before the yes, the
      // yes would not be for this, and it is asked again.
      const models = await ctx.db
        .query("models")
        .withIndex("by_person", (q) => q.eq("person", person))
        .take(MOST_OF_A_PERSON);
      const facts = await ctx.db
        .query("facts")
        .withIndex("by_person", (q) => q.eq("person", person))
        .take(MOST_OF_A_PERSON);
      const content = {
        ...base,
        models: models
          .filter((model) => model.going === undefined)
          .map(shownModelOf)
          .sort((a, b) => order(a, b, "repo") || order(a, b, "revision") || order(a, b, "name")),
        facts: facts.length,
        agents: await agentsOf(ctx, person),
        goes: DELETED,
        ...(engineIsAJob() ? { storage: BUCKET_MAY_STAY } : {}),
      };
      // To delete the account is the matter, whatever it holds by then.
      return { content, matter: base };
    }

    case "pull": {
      // The model brought up to a newer revision of its repository. The engine compared it
      // before anything was asked: that revision's files hold, byte for byte, the model as
      // its history has it, with what stays laid over. Nothing of the weights changes.
      const model = await modelOf(ctx, person, asked.model);
      const pulled = about.pulled;
      if (!pulled) throw new Moved("What this pull is to was not written down.");
      if (model.table) {
        throw new Moved("A change is staged on the model. Commit it or throw it away first.");
      }
      if (pulled.revision === model.revision) {
        throw new Moved("The model is at that revision already.");
      }
      const laid = new Set(overlaysOf(model).map((each) => each.name));
      if (pulled.merged.some((name) => !laid.has(name))) {
        throw new Moved("The model's commits moved since this pull was compared. Ask again.");
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      return {
        content: {
          ...where,
          to: pulled.revision,
          // How many of its changes the new revision holds as its own, and how many stay.
          merged: pulled.merged.length,
          kept: laid.size - pulled.merged.length,
          pulled: PULLED,
        },
        matter: { ...where, to: pulled.revision },
      };
    }

    case "publish": {
      // The model as its history has it, posted to a private repository of the person's
      // own. Nothing in the model changes. Only a model with something kept in it, and
      // nothing waiting or under way, is posted: what goes is what the history says.
      const model = await modelOf(ctx, person, asked.model);
      const repository = about.repo ?? "";
      if (!isRepository(repository)) {
        throw new Moved("That is not a name Hugging Face takes for a repository.");
      }
      const not = await whyNotPosted(ctx, person, model._id);
      if (not !== null) throw new Moved(not);
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      // A pull request on a repository of anyone's: where, what goes, and who can read it.
      if (about.pull) {
        const why = await whyNoPullRequest(ctx, model);
        if (why !== null) throw new Moved(why);
        return {
          content: {
            ...where,
            ...(await keptChangesOf(ctx, model._id)),
            repository,
            pull_request: PULL_REQUEST,
            read_by_all: about.readByAll === true,
          },
          matter: { ...where, repository, pull: true },
        };
      }
      return {
        content: {
          ...where,
          ...(await keptChangesOf(ctx, model._id)),
          repository,
          posted: POSTED_PRIVATE,
          card: CARD_RECORD,
        },
        // To post this model, as its history stands, to this repository is the matter.
        matter: { ...where, repository },
      };
    }

    case "gpu": {
      // A GPU for work on the model that changes nothing, up to a cap: the machine the
      // records found to fit when it was asked, at its price then (2026-11-30).
      const model = await modelOf(ctx, person, asked.model);
      const { gpu, cap } = about;
      if (gpu === undefined || cap === undefined) {
        throw new Moved("What this GPU would cost was not written down.");
      }
      const where = {
        ...base,
        model: shownModelOf(model),
        head: model.head ?? null,
      };
      return {
        content: {
          ...where,
          gpu: { machine: gpu.machine, price: priceOf(gpu.cents) },
          cap: dollarsOf(cap),
          for: GPU_FOR_LOOKING,
        },
        // A GPU for this model is the matter, whatever its machine and its cap.
        matter: { ...base, model: model._id },
      };
    }

    case "add_passkey":
    case "remove_passkey":
      // A request from when a yes was a passkey's. Nothing can be answered about one.
      throw new Moved("Passkeys are no longer used.");
  }
}

/**
 * The exact text a person is shown and says yes to: what is asked, with the
 * request's own number, its random number and the time it runs out. So two requests for
 * the same thing have different texts, and a yes to one is no yes to the other.
 */
export function shownOf(numbered: Numbered, content: Content): string {
  return written({
    ...content,
    request: numbered._id,
    nonce: numbered.nonce,
    expires: numbered.expiresAt,
  });
}
