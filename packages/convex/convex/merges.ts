// Merging one model's commits into another, as git merges a branch (docs/spec.md, "Git for weights",
// 2026-11-27).
//
// Two models can be merged where they are made from the same model on the Hub at the same
// revision: a branch into its source, the source into a branch, or two branches. What comes
// in is what the other model committed since the point the two last shared. Each tensor is
// settled from its three states: at that point, here, and on the other model. One only the
// other changed is laid over this model whole, as the other has it. One both changed is
// combined (the owner's word, 2026-12-02): each side's change added onto what the two last
// shared, `shared + (ours - shared) + (theirs - shared)`, by the engine, the plain sum of two
// changes, as adding two LoRA adapters is in PEFT. One both made the same stays so. A weight
// stored as fp8 goes with its scales, as one. A combined model is not promised to keep both
// behaviours: the tests of both branches decide.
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
import { overlayAt } from "./commits";
import { NOT_ON_HOSTED } from "./hosted";
import { refuseLeaving } from "./leaving";
import { keepPlan, refusesLessBy } from "./methods";
import { calledOf, theirModel } from "./models";
import { isHosted } from "./place";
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
  unlike: (tensor: string) =>
    `${tensor} has a different shape or number format on the two sides, so the two changes to it cannot be added. Nothing was planned.`,
  unshared:
    "The commit the two last shared can no longer be rebuilt, so what both changed cannot be combined. Nothing was planned.",
} as const;

// A weight stored as fp8 keeps its scales beside it under this name (table.ts, quantized.py).
const SCALES = "_scale_inv";

/** One tensor as a state of a model holds it: its sha256, number format and shape. */
type Held = { after: string; dtype: string; shape: number[] };
type CombinedTensor = NonNullable<
  Extract<Doc<"methods">["settings"], { kind: "merge" }>["combined"]
>[number];

/**
 * Every tensor a model's log has laid over its files now, each with its number format and
 * shape as the commit that last changed it wrote them.
 */
async function nowOf(ctx: QueryCtx, model: Doc<"models">): Promise<Map<string, Held>> {
  const commits = new Map<string, Doc<"commits"> | null>();
  const found = new Map<string, Held>();
  for (const tensor of model.tensors ?? []) {
    if (tensor.sha256 === null) continue;
    if (!commits.has(tensor.by)) commits.set(tensor.by, await ctx.db.get(tensor.by));
    const made = commits
      .get(tensor.by)
      ?.changes.find((each) => each.name === tensor.name && each.after === tensor.sha256);
    if (!made) throw new ConvexError(MERGE.unread);
    found.set(tensor.name, { after: tensor.sha256, dtype: made.dtype, shape: made.shape });
  }
  return found;
}

/**
 * Every tensor laid over the model's files at the point two models last shared: rebuilt on
 * the model whose commit it is (either of the two, or the one both are branches of), or,
 * where that is gone, from the beginning of a branch that began there, which holds it all.
 * None: the model on the Hub, as its files have it.
 */
async function sharedAt(
  ctx: QueryCtx,
  base: string | null,
  commit: Doc<"commits"> | null,
  models: Doc<"models">[],
): Promise<Map<string, Held>> {
  const found = new Map<string, Held>();
  if (base === null) return found;
  let laid: { name: string; after: string | null; dtype: string; shape: number[] }[] | null = null;
  if (commit) {
    try {
      laid = await overlayAt(ctx, { _id: commit.model }, commit._id);
    } catch {
      laid = null;
    }
  }
  if (laid === null) {
    for (const model of models) {
      const [beginning] = await ctx.db
        .query("commits")
        .withIndex("by_model", (q) => q.eq("model", model._id))
        .order("asc")
        .take(1);
      if (beginning?.copy?.at === base) {
        laid = beginning.changes;
        break;
      }
    }
  }
  if (laid === null) throw new ConvexError(MERGE.unshared);
  for (const each of laid) {
    if (each.after !== null) {
      found.set(each.name, { after: each.after, dtype: each.dtype, shape: each.shape });
    }
  }
  return found;
}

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

  // The point the two last shared: the newest commit both logs hold. Where one merged the
  // other before, that is the other's HEAD as it was merged then, which neither line walks
  // through; else the newest of this model's line that the other holds too. None: the two
  // never shared a commit, and the point is the model on the Hub.
  const lineBase = (await lineOf(ctx, into, mine)).find((each) => others.has(each)) ?? null;
  const candidates = new Set<string>();
  const theirLine = (await lineOf(ctx, from, theirs)).find((each) => held.has(each));
  if (theirLine) candidates.add(theirLine);
  for (const [log, holds] of [
    [mine, others],
    [theirs, held],
  ] as const) {
    for (const change of log.changes) {
      const settings = change.method?.settings;
      if (settings?.kind === "merge" && holds.has(settings.head)) candidates.add(settings.head);
    }
  }
  let base = lineBase;
  let baseCommit = base ? await ctx.db.get(base as Id<"commits">) : null;
  for (const each of candidates) {
    if (each === base) continue;
    const found = await ctx.db.get(each as Id<"commits">);
    if (found && (!baseCommit || found._creationTime > baseCommit._creationTime)) {
      base = each;
      baseCommit = found;
    }
  }

  // What came: the other's commits that this log does not hold.
  const came = theirs.changes.filter((change) => !held.has(change.commit));

  // Each tensor in its three states: at the point the two last shared, here, and on the
  // other model. A weight stored as fp8 and its scales are one, settled together.
  const shared = await sharedAt(ctx, base, baseCommit, [into, from]);
  const ours = await nowOf(ctx, into);
  const other = await nowOf(ctx, from);
  const units = new Set<string>();
  for (const name of [...shared.keys(), ...ours.keys(), ...other.keys()]) {
    units.add(name.endsWith(SCALES) ? name.slice(0, -SCALES.length) : name);
  }
  const tensors: { name: string; after: string; dtype: string; shape: number[] }[] = [];
  const combined: CombinedTensor[] = [];
  for (const unit of [...units].sort()) {
    const parts = [unit, unit + SCALES];
    const at = (state: Map<string, Held>) =>
      parts.map((name) => state.get(name)?.after ?? "-").join(" ");
    const [was, here, there] = [at(shared), at(ours), at(other)];
    // Both the same, or changed here only: this model keeps it as it has it.
    if (here === there || there === was) continue;
    if (here === was) {
      // Changed on the other side only: laid over, whole, as the other has it.
      for (const name of parts) {
        const theirsNow = other.get(name);
        if ((theirsNow?.after ?? null) === (ours.get(name)?.after ?? null)) continue;
        if (!theirsNow) {
          const by = came.findLast((change) => change.tensors.some((each) => each.name === name));
          throw new ConvexError(MERGE.backToFile(calledOf(from), by?.goal ?? ""));
        }
        tensors.push({ name, ...theirsNow });
      }
      continue;
    }
    // Changed on both sides: combined by the engine, from its three states.
    const records = [shared.get(unit), ours.get(unit), other.get(unit)].filter(
      (each): each is Held => each !== undefined,
    );
    const [first] = records;
    if (!first) throw new ConvexError(MERGE.unread);
    const alike = (each: Held) =>
      each.dtype === first.dtype &&
      each.shape.length === first.shape.length &&
      each.shape.every((side, index) => side === first.shape[index]);
    if (!records.every(alike)) throw new ConvexError(MERGE.unlike(unit));
    const scales = unit + SCALES;
    const scaled = [shared, ours, other].some((state) => state.has(scales));
    combined.push({
      name: unit,
      shared: shared.get(unit)?.after ?? null,
      ours: ours.get(unit)?.after ?? null,
      theirs: other.get(unit)?.after ?? null,
      dtype: first.dtype,
      shape: first.shape,
      ...(scaled
        ? {
            scales: {
              name: scales,
              shared: shared.get(scales)?.after ?? null,
              ours: ours.get(scales)?.after ?? null,
              theirs: other.get(scales)?.after ?? null,
            },
          }
        : {}),
    });
  }
  if (tensors.length === 0 && combined.length === 0) {
    throw new ConvexError(MERGE.nothing(calledOf(from)));
  }
  // The most it may stage: each tensor laid over, and each combined with its scales.
  const most = tensors.length + combined.reduce((sum, each) => sum + (each.scales ? 2 : 1), 0);
  if (most > MOST_TENSORS) throw new ConvexError(MERGE.tooMany);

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
    ...(combined.length > 0 ? { combined } : {}),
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
    // Not offered on the hosted service in its first version (docs/spec.md, section 10).
    if (isHosted()) throw new ConvexError(NOT_ON_HOSTED.merge);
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
      combined: settings.combined?.length ?? 0,
      refusesLess: settings.refusesLess,
      beside: trainings.filter((each) => each.state === "trained" && !each.merge).length,
    };
  },
});
