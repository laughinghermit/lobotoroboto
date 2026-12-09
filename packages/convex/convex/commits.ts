// A model's history: every change that was kept, newest first, and how a commit is named.
//
// Nothing here writes. A commit is written in one place only: where a person's yes is
// taken (requests.ts).

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { forTheDoctor, personQuery, serverQuery } from "./callers";
import { auditOf } from "./cases";
import { hashLike } from "./hashes";
import { refusesLessBy } from "./methods";
import { theirModel } from "./models";
import { testCounts } from "./table";
import { asKept, leftBy } from "./yes";

// The most changes shown of one model's history.
const MOST_SHOWN = 100;
// The longest way back through a history that one comparison walks.
const LONGEST_WALK = 2_000;

/**
 * What each changed tensor was at one point of a model's history: when a commit had just
 * been kept. A tensor that is not named was as the model's own files have it.
 */
async function stateAt(
  ctx: QueryCtx,
  model: Doc<"models">,
  commit: Id<"commits">,
): Promise<Map<string, string | null>> {
  const state = new Map<string, string | null>();
  let at: Id<"commits"> | null = commit;
  for (let steps = 0; at !== null; steps++) {
    if (steps >= LONGEST_WALK) {
      throw new ConvexError("This model's history is too long to compare from here.");
    }
    const found: Doc<"commits"> | null = await ctx.db.get(at);
    if (!found || found.model !== model._id) {
      throw new ConvexError(NAMED.other);
    }
    // Walking back from the newest: the first word on a tensor is the latest.
    for (const change of found.changes) {
      if (!state.has(change.name)) state.set(change.name, change.after);
    }
    at = found.parent;
  }
  return state;
}

/** The sentences a commit's name is refused with. */
export const NAMED = {
  none: "No commit of this model is called that: give a commit as `log` lists it, its hash or its beginning, or a tag.",
  many: "More than one commit of this model begins with that. Give more of its hash.",
  other: "That commit is not part of this model's log.",
} as const;

// The most tags one model holds.
export const MOST_TAGS = 100;

/** The tags of a model, by name, oldest first. */
export async function tagsOf(ctx: QueryCtx, model: Id<"models">): Promise<Doc<"tags">[]> {
  return await ctx.db
    .query("tags")
    .withIndex("by_model", (q) => q.eq("model", model))
    .take(MOST_TAGS);
}

/**
 * The commit of a model that a name stands for, as git takes one: a tag of this model, a
 * hash or its unique beginning (four letters at least), or the commit's name in the
 * records, as `log` lists it. A tag is asked first; a tag can never look like a hash
 * (tags.ts). Refused, in a sentence, where it names none of this model's, or more than one.
 */
export async function commitNamed(
  ctx: QueryCtx,
  model: Doc<"models">,
  name: string,
): Promise<Doc<"commits">> {
  const wanted = name.trim();
  const tag = (await tagsOf(ctx, model._id)).find(
    (each) => each.name.toLowerCase() === wanted.toLowerCase(),
  );
  if (tag) {
    const tagged = await ctx.db.get(tag.commit);
    if (tagged && tagged.model === model._id) return tagged;
  }
  if (hashLike(wanted)) {
    const begun = await ctx.db
      .query("commits")
      .withIndex("by_model_and_hash", (q) =>
        q.eq("model", model._id).gte("hash", wanted).lt("hash", `${wanted}g`),
      )
      .take(2);
    if (begun.length > 1) throw new ConvexError(NAMED.many);
    if (begun[0]) return begun[0];
  }
  const id = ctx.db.normalizeId("commits", wanted);
  const found = id ? await ctx.db.get(id) : null;
  if (!found || found.person !== model.person) throw new ConvexError(NAMED.none);
  if (found.model !== model._id) throw new ConvexError(NAMED.other);
  return found;
}

/**
 * Every tensor a model's log had laid over its files at one of its own commits, each as the
 * commit that last changed it wrote it: its sha256 then, its number format and its shape. A
 * tensor that was back to the model's own file then is not named. Every point of a model's
 * own log can be rebuilt so: each commit holds what it made of each tensor it changed, and
 * a branch's beginning holds all it began with.
 */
export async function overlayAt(
  ctx: QueryCtx,
  model: Pick<Doc<"models">, "_id">,
  commit: Id<"commits">,
): Promise<{ name: string; before: null; after: string; dtype: string; shape: number[] }[]> {
  const state = new Map<string, Doc<"commits">["changes"][number]>();
  let at: Id<"commits"> | null = commit;
  for (let steps = 0; at !== null; steps++) {
    if (steps >= LONGEST_WALK) {
      throw new ConvexError("This model's log is too long to rebuild from here.");
    }
    const found: Doc<"commits"> | null = await ctx.db.get(at);
    if (!found || found.model !== model._id) throw new ConvexError(NAMED.other);
    for (const change of found.changes) if (!state.has(change.name)) state.set(change.name, change);
    at = found.parent;
  }
  return [...state.values()].flatMap((change) =>
    change.after === null
      ? []
      : [
          {
            name: change.name,
            before: null,
            after: change.after,
            dtype: change.dtype,
            shape: change.shape,
          },
        ],
  );
}

async function history(ctx: QueryCtx, model: Doc<"models">) {
  const shown = [];
  const kept = asKept(model);
  // The names given to its points, by the commit each names.
  const tags = new Map<string, string[]>();
  for (const tag of await tagsOf(ctx, model._id)) {
    tags.set(tag.commit, [...(tags.get(tag.commit) ?? []), tag.name]);
  }
  let at = model.head ?? null;
  for (let steps = 0; at !== null && steps < MOST_SHOWN; steps++) {
    const commit: Doc<"commits"> | null = await ctx.db.get(at);
    if (!commit) break;
    // A change can be undone while every tensor it touched is still as it left it.
    const untouched = commit.changes.every((change) => {
      const now = kept.get(change.name);
      return now !== undefined && now.by === commit._id && now.sha256 === leftBy(commit, change);
    });
    shown.push({
      id: commit._id,
      // Its hash, as in git. None for a commit written before commits had one.
      hash: commit.hash ?? null,
      // The names given to it, as git's tags.
      tags: tags.get(commit._id) ?? [],
      kind: commit.kind,
      // The goal in the doctor's words: to be shown quoted.
      goal: commit.goal,
      at: commit._creationTime,
      undoes: commit.undoes ?? null,
      tensors: commit.changes.map((change) => change.name),
      request: commit.request ?? null,
      // For the beginning of a copy: what it is a copy of, by the name it was called then.
      ...(commit.copy
        ? { copyOf: commit.copy.of, ...(commit.copy.refusesLess ? { refusesLess: true } : {}) }
        : {}),
      // A fine-tuning that was a forgetting says so, as the log does; and one that taught
      // the model to refuse less (2026-11-30).
      ...(await (async () => {
        const training = commit.training ? await ctx.db.get(commit.training) : null;
        return {
          ...(training?.aim === "forget" ? { forgot: true } : {}),
          ...(training?.refuses === "less" ? { refusesLess: true } : {}),
        };
      })()),
      // A merge or a pull that brought a change made to refuse less says so too.
      ...(commit.method && commit.kind !== "refuse_less" && refusesLessBy(commit.method.settings)
        ? { refusesLess: true }
        : {}),
      // What the check before it was kept found, as it was written down: for whoever
      // asks what was checked. What it quotes of the model is the model's own words.
      checked: commit.checked,
      // How its tests went, as counts. Nothing where none were written down.
      tests: testCounts(commit.tested),
      // For a training planned with a cap: the cap and what its GPUs spent, in cents, as the
      // proof line beside the commit says it. Nothing where no GPU was rented.
      spend: commit.spend ?? null,
      // A copy's beginning is where its history starts: it is not undone.
      canUndo: untouched && !model.table && commit.kind !== "copy",
    });
    at = commit.parent;
  }
  // Each commit's parent, by its hash, as a code host says it: the next one down the chain.
  // None for the first, whose parent is the model on the Hub, and for a parent without one.
  const hashes: (string | null)[] = shown.map((each) => each.hash);
  return shown.map((each, index) => ({ ...each, parentHash: hashes[index + 1] ?? null }));
}

/** A model's history, for the person. */
export const mine = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) =>
    await history(ctx, await theirModel(ctx, ctx.person.id, args.model)),
});

/** How many of the latest changes across a person's models Home tells. */
export const LATEST = 5;

/**
 * The latest commits across the person's models, newest first: each by its model, its id and
 * when it was made. Home tells them; each model's own history tells the rest. A model on its
 * way out is left out, as the list of models leaves it out.
 */
export const latest = personQuery({
  args: {},
  handler: async (ctx) => {
    const models = await ctx.db
      .query("models")
      .withIndex("by_person", (q) => q.eq("person", ctx.person.id))
      .order("desc")
      .take(100);
    const found: { model: Id<"models">; commit: Id<"commits">; at: number }[] = [];
    for (const model of models) {
      if (model.going !== undefined) continue;
      let at = model.head ?? null;
      for (let steps = 0; at !== null && steps < LATEST; steps++) {
        const commit: Doc<"commits"> | null = await ctx.db.get(at);
        if (!commit) break;
        found.push({ model: model._id, commit: commit._id, at: commit._creationTime });
        at = commit.parent;
      }
    }
    return found.sort((one, other) => other.at - one.at).slice(0, LATEST);
  },
});

/**
 * A model's chain, oldest first, for its Audit in the window: each commit's hash and the text
 * it is the sha256 of, as the exported log holds them, so that the reader's browser checks
 * each against the other and against its parent. A branch's beginning comes first.
 */
export const chain = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const audit = await auditOf(ctx, await theirModel(ctx, ctx.person.id, args.model));
    return [
      ...(audit.copy ? [{ hash: audit.copy.hash, hashed: audit.copy.hashed }] : []),
      ...audit.changes.map((each) => ({ hash: each.hash, hashed: each.hashed })),
    ];
  },
});

/** A model's history, for the doctor's tools. */
export const listFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) =>
      await history(ctx, await theirModel(ctx, args.person, args.model)),
  }),
  "model",
);

/**
 * The tensors that differ between two points of a model's history, each by what it was at
 * the one and at the other. With no `from`, the one point is the model as it was fetched.
 * With no `to`, the other is the model as it is now.
 */
export const betweenFor = forTheDoctor(
  serverQuery({
    args: {
      person: v.string(),
      model: v.id("models"),
      // Each a commit by any of its names: as `log` lists it, its hash or beginning, or a tag.
      from: v.optional(v.string()),
      to: v.optional(v.string()),
    },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      const from = args.from
        ? await stateAt(ctx, model, (await commitNamed(ctx, model, args.from))._id)
        : new Map<string, string | null>();
      const to = args.to
        ? await stateAt(ctx, model, (await commitNamed(ctx, model, args.to))._id)
        : new Map([...asKept(model)].map(([name, kept]) => [name, kept.sha256]));
      return [...new Set([...from.keys(), ...to.keys()])]
        .sort()
        .map((name) => ({ name, from: from.get(name) ?? null, to: to.get(name) ?? null }))
        .filter((tensor) => tensor.from !== tensor.to);
    },
  }),
  "model",
);
