// What the window lists that is not one record: each of a person's models, with how things
// stand for it.
//
// Nothing here is a rule, and nothing here decides anything. It reads what the records hold
// and names it, so that the list of models and the words beside a model's name always say
// the same, and say whether the person is waited for.

import { v } from "convex/values";
import type { Doc } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { personQuery } from "./callers";
import type { Writable } from "./canonical";
import { theirModel } from "./models";
import { testCounts } from "./table";
import { standingTests } from "./tests";
import { verdictOf } from "./yes";

// As many models as one person holds, and as many requests as can wait at once.
const MOST_MODELS = 50;
const MOST_ASKED = 40;

/** How things stand for a model. `needsYou` says that it waits for the person. */
export type Stands =
  | { is: "getting" | "failed"; needsYou: false; line: string }
  | { is: "asked"; needsYou: true; action: Doc<"requests">["action"]; findings: number }
  | { is: "working"; needsYou: false; training: boolean; doing: Doing; line: string | null }
  // A change is made and not kept. `asks`: a check found something, and the person keeps
  // it anyway or throws it away. Otherwise the check that decides is still being made.
  | { is: "staged"; needsYou: boolean; training: boolean; asks: boolean; findings: number }
  | { is: "looking"; needsYou: false; kind: string; line: string }
  // `passing`: whether every test of its newest commit passed, as its tests were judged; none
  // where that commit holds no tests (a revert, or a commit from before tests).
  | { is: "kept"; needsYou: false; changes: number; passing: boolean | null }
  | { is: "nothing"; needsYou: false };

/** What kind of work is at a model's table: a fact, a teaching, a forgetting, or a kind. */
export type Doing = "change" | "teach" | "forget" | "refuse" | "shrink" | "merge";

/** How many things a check found, from what it wrote down. None, if it wrote nothing. */
function findingsIn(checked: string): number {
  if (checked === "") return 0;
  try {
    const { findings } = JSON.parse(checked) as { findings?: Writable };
    return Array.isArray(findings) ? findings.length : 0;
  } catch {
    return 0;
  }
}

/** How many kept changes still shape the model: an undone change no longer does. */
function keptIn(model: Doc<"models">): number {
  const by = new Set<string>();
  for (const tensor of model.tensors ?? []) if (tensor.sha256 !== null) by.add(tensor.by);
  return by.size;
}

function standsOf(
  model: Doc<"models">,
  asked: Doc<"requests">[],
  verdict: Awaited<ReturnType<typeof verdictOf>>,
  doing: Doing,
  newest: Doc<"commits"> | null,
): Stands {
  if (model.state !== "ready") {
    return {
      is: model.state === "failed" ? "failed" : "getting",
      needsYou: false,
      line: model.line,
    };
  }
  const table = model.table;
  const findings = table?.state === "staged" ? findingsIn(table.checked) : 0;
  const [first] = asked;
  if (first) return { is: "asked", needsYou: true, action: first.action, findings };
  if (table?.state === "working") {
    return {
      is: "working",
      needsYou: false,
      training: table.training !== undefined,
      doing,
      line: table.line ?? null,
    };
  }
  if (table?.state === "staged") {
    const asks = verdict !== null && verdict !== "unchecked";
    return {
      is: "staged",
      needsYou: asks,
      training: table.training !== undefined,
      asks,
      findings,
    };
  }
  if (model.work) {
    return { is: "looking", needsYou: false, kind: model.work.kind, line: model.work.line };
  }
  const changes = keptIn(model);
  const tests = newest ? testCounts(newest.tested) : null;
  return changes > 0
    ? { is: "kept", needsYou: false, changes, passing: tests ? tests.passed === tests.asked : null }
    : { is: "nothing", needsYou: false };
}

/** What kind of work is at a model's table, as the records name it. */
async function doingAt(ctx: QueryCtx, model: Doc<"models">): Promise<Doing> {
  const table = model.table;
  if (table?.method) {
    const method = await ctx.db.get(table.method);
    const kind = method?.settings.kind;
    return kind === "shrink" ? "shrink" : kind === "merge" ? "merge" : "refuse";
  }
  if (table?.training) {
    const training = await ctx.db.get(table.training);
    return training?.aim === "forget" ? "forget" : "teach";
  }
  return "change";
}

/** A person's models, newest first, each with how things stand for it. */
export const models = personQuery({
  args: {},
  handler: async (ctx) => {
    const models = await ctx.db
      .query("models")
      .withIndex("by_person", (q) => q.eq("person", ctx.person.id))
      .order("desc")
      .take(MOST_MODELS);
    const waiting = await ctx.db
      .query("requests")
      .withIndex("by_person_and_state", (q) => q.eq("person", ctx.person.id).eq("state", "waiting"))
      .take(MOST_ASKED);
    const now = Date.now();
    const open = waiting.filter((request) => request.expiresAt >= now);
    // A model that is going is no longer the person's to see (removal.ts).
    return await Promise.all(
      models
        .filter((model) => model.going === undefined)
        .map(async (model) => ({
          id: model._id,
          repo: model.repo,
          // A copy's own name, by which it is listed. Nothing for a model from the Hub.
          name: model.name ?? null,
          license: model.license,
          // Whether it is everyone's, gated, or the person's own private one.
          access: model.access ?? ("public" as const),
          size: model.size,
          stands: standsOf(
            model,
            open.filter((request) => request.model === model._id),
            await verdictOf(ctx, model),
            await doingAt(ctx, model),
            model.head ? await ctx.db.get(model.head) : null,
          ),
        })),
    );
  },
});

// The most commits a model's count reads.
const MOST_COUNTED = 1000;

/**
 * A model's proof, as its page's head says it once (the owner's north, 2026-11-30): every
 * test that stands on it by the verdict it was last given (the tests of each commit that was
 * not reverted, run again after every later change), and how many commits its log holds. The
 * beginning of a branch is no change of its own, and is not counted.
 */
export const proof = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const { tests, notRun } = await standingTests(ctx, model._id);
    const count = (verdict: string) => tests.filter((each) => each.was === verdict).length;
    const commits = await ctx.db
      .query("commits")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .take(MOST_COUNTED);
    return {
      passes: count("passes"),
      fails: count("fails"),
      changed: count("changed"),
      // Tests that stand beyond what a check-up runs again: their last verdicts are not counted.
      notRun,
      commits: commits.filter((each) => each.kind !== "copy").length,
    };
  },
});
