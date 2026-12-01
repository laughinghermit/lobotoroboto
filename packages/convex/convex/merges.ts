// Merging one model's commits into another, as git merges a branch (docs/design.md, "Git for weights",
// 2026-11-27).
//
// Two models can be merged where they are made from the same model on the Hub at the same
// revision: a branch into its source, the source into a branch, or two branches. What comes
// in is what the other model committed since the point the two last shared. A merge lays the
// other's changed tensors over this model, whole: no tensor's numbers are ever mixed or
// averaged. So it is possible only where no tensor was changed on both sides since that
// point; where one was, it is refused before anything is asked, in a sentence that names the
// two changes by their goals.
//
// A merge changes weights, so it is a change like any other: planned here (a plan changes
// nothing), asked, answered with the person's yes, made on a working copy, checked with the
// full check-up, and committed under that one yes only if that finds nothing (methods.ts,
// yes.ts). The tests of every edit that came with it, and of this model's own edits, are
// asked again (checkups.ts). One that brings a change made to refuse less is never committed
// by itself. Its commit has two parents and is reverted as one change.
//
// What comes in is settled here, from both models' records, and never told by a caller. A
// fine-tuning kept beside the other model changes no tensor of it, and is not brought.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { serverMutation } from "./callers";
import { type Audit, auditOf, beganWith, MOST_CHANGES } from "./cases";
import { recipeOfModel } from "./checkups";
import { refuseLeaving } from "./leaving";
import { keepPlan, refusesLessBy } from "./methods";
import { calledOf, theirModel } from "./models";
import { plannedGpu } from "./schema";
import { MOST_TENSORS } from "./table";
import { spendingOf } from "./trainings";
import { plainLine } from "./words";

// The longest log a merge reads, and the most commits it can make part of this one's.
const LONGEST = 2_000;
// The most other ways of asking an edit that came brings to be asked again (cases.ts holds
// two for this model's own).
const MOST_WAYS = 2;

/** The sentences a merge is refused with, before anything is asked. */
export const MERGE = {
  itself: "A model is not merged into itself.",
  notReady: "Only models that are ready can be merged.",
  apart: (into: string, from: string) =>
    `${from} is not made from the same model on the Hub at the same revision as ${into}: the two cannot be merged.`,
  tooLong: "The two logs are too long to merge. Nothing was planned.",
  unread: "The other model's log could not be read whole. Nothing was planned.",
  nothing: (from: string) =>
    `Nothing to merge: every commit of ${from} is in this model's log already, or leaves the model as this one has it.`,
  tooMany: `A merge lays at most ${MOST_TENSORS} tensors over. Nothing was planned.`,
  backToFile: (from: string, goal: string) =>
    `${from} gave a tensor back the model's own file since the two last shared a commit ("${goal}"). A merge only lays changed tensors over, so it cannot bring that. Nothing was planned.`,
  collide: (one: string, into: string, other: string, from: string, tensor: string, more: number) =>
    `Not merged: "${one}" on ${into} and "${other}" on ${from} both changed the same part of the model since the two last shared a commit (${tensor}${more > 0 ? `, and ${more} more` : ""}). Revert one of them first, or keep the two apart.`,
} as const;

type Change = Audit["changes"][number];

/** The commits a model's log holds, its own and those it began with or brought in, by name. */
async function ancestorsOf(ctx: QueryCtx, model: Doc<"models">): Promise<Set<string>> {
  const own = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(LONGEST + 1);
  if (own.length > LONGEST) throw new ConvexError(MERGE.tooLong);
  const held = new Set<string>();
  for (const commit of own) {
    held.add(commit._id);
    // A branch holds the commit it began at, and the commits it began with (below).
    if (commit.copy?.at) held.add(commit.copy.at);
    // A merge holds what it made part of this log: the other's HEAD and all before it.
    const settings = commit.method?.settings;
    if (settings?.kind === "merge") {
      held.add(settings.head);
      for (const each of settings.brought) held.add(each);
    }
  }
  const [record] = await ctx.db
    .query("copies")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .take(1);
  for (const each of record ? beganWith(record.began) : []) {
    const commit = (each as { commit?: unknown }).commit;
    if (typeof commit === "string") held.add(commit);
  }
  return held;
}

/**
 * The points of a model's own line, newest first: its commits, then, for a branch, the
 * commit it began at and the commits it began with. The first that the other model holds
 * too is the point the two last shared.
 */
async function lineOf(ctx: QueryCtx, model: Doc<"models">, audit: Audit): Promise<string[]> {
  const own = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("desc")
    .take(LONGEST);
  const line: string[] = own.map((commit) => commit._id);
  const beginning = own.at(-1);
  if (beginning?.copy?.at) line.push(beginning.copy.at);
  const began = audit.copy ? audit.changes.slice(0, audit.copy.kept) : [];
  for (const each of [...began].reverse()) line.push(each.commit);
  return line;
}

/**
 * The tensors a side changed since the point the two last shared, each by the newest of its
 * commits that changed it: its commits that the other does not hold. A merge commit that
 * only brought what the other holds already changed nothing of its own.
 */
function touchedBy(changes: Change[], others: Set<string>): Map<string, Change> {
  const touched = new Map<string, Change>();
  for (const change of changes) {
    if (others.has(change.commit)) continue;
    const settings = change.method?.settings;
    if (settings?.kind === "merge" && settings.brought.every((each) => others.has(each))) continue;
    for (const tensor of change.tensors) touched.set(tensor.name, change);
  }
  return touched;
}

/** Whether a change made the model refuse less: made to, or a merge that brought one. */
function refusingLess(change: Change): boolean {
  const settings = change.method?.settings;
  return (
    change.kind === "refuse_less" ||
    (settings !== undefined && settings !== null && refusesLessBy(settings))
  );
}

/**
 * What merging `from` into `into` brings, settled from both models' logs, or a refusal in a
 * sentence. Nothing is written.
 */
export async function mergeOf(
  ctx: QueryCtx,
  into: Doc<"models">,
  from: Doc<"models">,
): Promise<Extract<Doc<"methods">["settings"], { kind: "merge" }>> {
  if (into._id === from._id) throw new ConvexError(MERGE.itself);
  if (into.state !== "ready" || from.state !== "ready" || from.going !== undefined) {
    throw new ConvexError(MERGE.notReady);
  }
  if (into.repo !== from.repo || into.revision !== from.revision) {
    throw new ConvexError(MERGE.apart(calledOf(into), calledOf(from)));
  }
  // The audit reads the newest so many commits of a model: a longer log is not merged, so
  // that no commit is left out of what comes in or of what collides.
  for (const model of [into, from]) {
    const counted = await ctx.db
      .query("commits")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .take(MOST_CHANGES + 1);
    if (counted.length > MOST_CHANGES) throw new ConvexError(MERGE.tooLong);
  }
  const [mine, theirs] = await Promise.all([auditOf(ctx, into), auditOf(ctx, from)]);
  const [held, others] = await Promise.all([ancestorsOf(ctx, into), ancestorsOf(ctx, from)]);

  // The point the two last shared: the newest of this model's line that the other holds
  // too. None: the two never shared a commit, and the point is the model on the Hub.
  const base = (await lineOf(ctx, into, mine)).find((each) => others.has(each)) ?? null;
  const baseCommit = base ? await ctx.db.get(base as Id<"commits">) : null;

  // What each side changed since then. Where one tensor was changed on both, nothing is
  // merged: no tensor's numbers are ever mixed.
  const ours = touchedBy(mine.changes, others);
  const came = theirs.changes.filter((change) => !held.has(change.commit));
  const touched = touchedBy(came, held);
  const both = [...touched.keys()].filter((name) => ours.has(name)).sort();
  const [first] = both;
  if (first !== undefined) {
    throw new ConvexError(
      MERGE.collide(
        ours.get(first)?.goal ?? "",
        calledOf(into),
        touched.get(first)?.goal ?? "",
        calledOf(from),
        first,
        both.length - 1,
      ),
    );
  }

  // What is laid over: each tensor the other changed, as it has it now, whole, where it is
  // not so here already.
  const now = new Map((into.tensors ?? []).map((each) => [each.name, each.sha256]));
  const commits = new Map<string, Doc<"commits"> | null>();
  const tensors = [];
  for (const [name, change] of [...touched].sort(([one], [other]) => (one < other ? -1 : 1))) {
    const theirsNow = (from.tensors ?? []).find((each) => each.name === name);
    const after = theirsNow?.sha256 ?? null;
    if (after === (now.get(name) ?? null)) continue;
    if (after === null || !theirsNow)
      throw new ConvexError(MERGE.backToFile(calledOf(from), change.goal));
    if (!commits.has(theirsNow.by)) commits.set(theirsNow.by, await ctx.db.get(theirsNow.by));
    const made = commits
      .get(theirsNow.by)
      ?.changes.find((each) => each.name === name && each.after === after);
    if (!made) throw new ConvexError(MERGE.unread);
    tensors.push({ name, after, dtype: made.dtype, shape: made.shape });
  }
  if (tensors.length === 0) throw new ConvexError(MERGE.nothing(calledOf(from)));
  if (tensors.length > MOST_TENSORS) throw new ConvexError(MERGE.tooMany);

  // A change made to refuse less that comes, and that the other did not undo, is said
  // wherever the merge is told of, and the merge is committed only by the person's press.
  const undone = new Set(theirs.changes.flatMap((each) => (each.undoes ? [each.undoes] : [])));
  const brought = [...others].filter((each) => !held.has(each));
  if (brought.length > LONGEST) throw new ConvexError(MERGE.tooLong);
  if (!from.head) throw new ConvexError(MERGE.nothing(calledOf(from)));
  const head = await ctx.db.get(from.head);
  return {
    kind: "merge",
    from: from._id,
    called: calledOf(from),
    head: from.head,
    hash: head?.hash ?? null,
    base,
    baseHash: baseCommit?.hash ?? null,
    came: came.map((change) => ({
      commit: change.commit,
      kind: change.kind,
      goal: change.goal,
      hash: change.hash ?? null,
      // An edit of a fact that comes is asked again after the merge, with its other ways.
      edit:
        change.kind === "edit_fact" && change.edit && !undone.has(change.commit)
          ? {
              prompt: change.edit.prompt,
              target: change.edit.target,
              rewordings: (change.tested?.tests ?? [])
                .filter((test) => test.kind === "follows")
                .map((test) => test.asked)
                .slice(0, MOST_WAYS),
            }
          : null,
    })),
    tensors,
    brought,
    refusesLess: came.some((change) => refusingLess(change) && !undone.has(change.commit)),
  };
}

/**
 * Plans a merge of another of the person's models into one: settles what comes in, or
 * refuses in a sentence. Nothing changes: `operate` asks the person's yes to it. Answers with
 * the plan and what it brings, and how many fine-tunings kept beside the other stay there.
 */
export const planFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    from: v.id("models"),
    goal: v.string(),
    // Where a GPU is rented: the one it would run on and the most it may spend (2026-11-30).
    gpu: v.optional(plannedGpu),
    cap: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    await refuseLeaving(ctx, args.person);
    const spending = spendingOf(args.gpu, args.cap);
    const into = await theirModel(ctx, args.person, args.model);
    const from = await theirModel(ctx, args.person, args.from);
    const goal = plainLine(args.goal, 200, "The goal");
    const settings = await mergeOf(ctx, into, from);
    // The tests that stand on the other model come with the merge, and with them the recipe
    // they run by: kept with the plan, so they can be run whatever becomes of the other.
    const plan = await keepPlan(
      ctx,
      into,
      goal,
      settings,
      await recipeOfModel(ctx, from),
      spending,
    );
    const trainings = await ctx.db
      .query("trainings")
      .withIndex("by_model", (q) => q.eq("model", from._id))
      .take(100);
    return {
      plan,
      of: settings.called,
      hash: settings.hash,
      since: settings.baseHash,
      shared: settings.base !== null,
      came: settings.came.map((each) => ({ kind: each.kind, goal: each.goal, hash: each.hash })),
      tensors: settings.tensors.length,
      refusesLess: settings.refusesLess,
      beside: trainings.filter((each) => each.state === "trained" && !each.merge).length,
    };
  },
});
