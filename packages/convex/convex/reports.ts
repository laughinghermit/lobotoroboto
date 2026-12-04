// Change reports (docs/design.md, "Git for weights", the owner's word, 2026-11-30): one
// commit's proof, for a client or an auditor, at a link nobody can guess.
//
// The person's agent makes one (`log` with `report`), hands its link over once, and turns it
// off. The app makes the link's token, and only its fingerprint, its sha256, is handed here
// and kept: the records never hold the link. Whoever opens the link is answered from the
// records as they stand then, so a commit that was reverted since says so.
//
// What a report shows is chosen here, and nothing else leaves: like a model's card it holds
// no answer of the model's to any test, never what a model gave to a test that must refuse,
// none of the person's facts, and none of the words they typed, unless they asked for their
// words to stand on it. Every word that is not the records' own (a goal, a test's sentence,
// the agent's verdicts, a data set's name) is text from outside, to be quoted.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { fingerprintOf } from "./agents";
import { anyoneQuery, personQuery, serverMutation } from "./callers";
import { type Audit, auditOf } from "./cases";
import { commitNamed } from "./commits";
import { forgetting, refusingLess } from "./knows";
import { isLeaving } from "./leaving";
import { theirModel } from "./models";
import { asKept, leftBy } from "./yes";

/** The most reports of one model that stand at once, and the most the window lists. */
export const MOST_REPORTS = 20;
const MOST_LISTED = 50;

/** A link's token, as the app makes it: 32 random bytes, in base64url. */
export const TOKEN = /^[A-Za-z0-9_-]{43}$/;
/** What is kept of it: its sha256, in hex. */
const FINGERPRINT = /^[0-9a-f]{64}$/;

/** The sentences a report is refused with. */
export const REPORTED = {
  nothing:
    "Nothing was committed in this model yet: a change report is of a commit. Commit a change first.",
  beginning:
    "That commit is where this branch began, not a change of its own: name a commit made on it.",
  many: `This model has ${MOST_REPORTS} change reports shared already. Turn some off first (\`report: "off"\`).`,
  token: "A report's link is made by LobotoRoboto's own side.",
} as const;

/** One test of the commit, as the report tells it: its sentence and its verdict, no output. */
type ReportTest = {
  sentence: string;
  verdict: "passes" | "fails" | "changed" | null;
  /** The agent's one sentence why. None for a test that must refuse: the records judged it. */
  why: string | null;
  mustRefuse: boolean;
  /** Whether it stood from an earlier commit and was run again. */
  standing: boolean;
};

/** What a report shows, and all it shows. */
export type ReportView = {
  made: number;
  model: { repo: string; revision: string; license: string | null; name: string | null };
  commit: {
    hash: string | null;
    at: number;
    kind: Audit["changes"][number]["kind"];
    forgot: boolean;
    refusesLess: boolean;
    goal: string;
    data: {
      repo: string;
      revision: string;
      file: string;
      column: string;
      license: string | null;
    } | null;
    recipe: string | null;
    /** The recipe's own measure of rows held back, before and after: lower is better, but
     * for a forgetting, where higher is what was asked. */
    measured: { before: number; after: number } | null;
    tensors: number;
    /** The text its hash is the sha256 of. None for a commit written before hashes. */
    hashed: string | null;
    /** How many commits came after it. */
    after: number;
  };
  tests: ReportTest[] | null;
  approved: {
    /** Through what the yes came, as the audit says it. */
    through: Audit["changes"][number]["yes"]["through"];
    /** Picked in a form the person's own app showed them, which their agent cannot fill. */
    form: boolean;
    at: number | null;
    /** The name their agent gave itself when it was let in: text from outside. */
    agent: string | null;
    /** Committed after a check found something, by the person's own word. */
    anyway: boolean;
    found: string[] | null;
    /** Their words, only where they asked for them on the report. */
    words: string | null;
    /** What they asked for, in their words, only where they asked for them on the report. */
    asked: string | null;
  };
  /** The cap of its plan and what its GPUs spent, in cents. None where no GPU was rented. */
  spend: { cap: number; spent: number } | null;
  /** The commit that reverted it since, by its hash, or whether it can be reverted now. */
  reverted: { hash: string | null; at: number } | null;
  revertible: boolean;
  /**
   * Its hash countersigned by the hosted service (docs/design.md, "Countersigned report"): the
   * JWT KMS made, and the public key it was made with as KMS published it then. Left out of a
   * record captured before it existed; none where it is not countersigned.
   */
  countersigned?: { jwt: string; jwk: string | null } | null;
};

/** A report as its link shows it, made from the records as they stand. Nothing, where its
 * model, its commit or its owner's account is gone or going. */
async function viewOf(ctx: QueryCtx, report: Doc<"reports">): Promise<ReportView | null> {
  if (await isLeaving(ctx, report.person)) return null;
  const model = await ctx.db.get(report.model);
  if (!model || model.going !== undefined || model.person !== report.person) return null;
  const commit = await ctx.db.get(report.commit);
  if (!commit || commit.model !== model._id) return null;
  return await commitView(ctx, model, commit, report.words, report._creationTime);
}

/**
 * One commit as a report tells it, and as its own page in the window tells it to its owner:
 * made in one place, so the two never say it differently. `words`: whether the person's own
 * words stand in it. Nothing for a branch's beginning, which changed nothing.
 */
async function commitView(
  ctx: QueryCtx,
  model: Doc<"models">,
  commit: Doc<"commits">,
  words: boolean,
  made: number,
): Promise<ReportView | null> {
  const audit = await auditOf(ctx, model);
  const change = audit.changes.find((each) => each.commit === commit._id);
  if (!change) return null;
  const at = audit.changes.indexOf(change);
  const reverting = audit.changes.find((each) => each.undoes === commit._id);
  // A change can be reverted while every tensor it touched is still as it left it, as the
  // window's history says it (commits.ts).
  const kept = asKept(model);
  const untouched = commit.changes.every((each) => {
    const now = kept.get(each.name);
    return now !== undefined && now.by === commit._id && now.sha256 === leftBy(commit, each);
  });
  const tests =
    change.tested?.tests.map((test) => ({
      sentence:
        test.kind === "plain"
          ? (test.sentence ?? "")
          : test.kind === "keeps"
            ? `Keeps its answer to “${test.asked}”`
            : `Follows when asked “${test.asked}”`,
      verdict:
        test.kind === "plain"
          ? (test.verdict ?? null)
          : test.passed
            ? "passes"
            : ("fails" as const),
      why: test.kind === "plain" && !test.mustRefuse ? (test.why ?? null) : null,
      mustRefuse: test.mustRefuse === true,
      standing: test.of === "standing",
    })) ?? null;
  return {
    made,
    model: {
      repo: model.repo,
      revision: model.revision,
      license: model.license,
      name: model.name ?? null,
    },
    commit: {
      hash: change.hash,
      at: change.at,
      kind: change.kind,
      forgot: forgetting(change),
      refusesLess: refusingLess(change),
      goal: change.goal,
      data: change.data,
      recipe: change.taught?.recipe?.sha256 ?? null,
      measured: change.taught ? { before: change.taught.before, after: change.taught.after } : null,
      tensors: change.tensors.length,
      hashed: change.hashed,
      after: audit.changes.length - at - 1,
    },
    tests,
    approved: {
      through: change.yes.through,
      form: change.yes.form,
      at: change.yes.at,
      agent: change.yes.agent,
      anyway: change.yes.anyway,
      found: change.found,
      words: words ? change.yes.words : null,
      asked: words ? change.asked : null,
    },
    spend: change.spend ?? null,
    reverted: reverting ? { hash: reverting.hash, at: reverting.at } : null,
    revertible: !reverting && untouched && !model.table,
    countersigned: commit.countersigned
      ? {
          jwt: commit.countersigned.jwt,
          jwk:
            (
              await ctx.db
                .query("signingKeys")
                .withIndex("by_key", (q) => q.eq("key", commit.countersigned?.key ?? ""))
                .first()
            )?.jwk ?? null,
        }
      : null,
  };
}

/** The live reports of a model, newest first. */
async function liveOf(ctx: QueryCtx, model: Id<"models">): Promise<Doc<"reports">[]> {
  const all = await ctx.db
    .query("reports")
    .withIndex("by_model", (q) => q.eq("model", model))
    .order("desc")
    .take(MOST_LISTED);
  return all.filter((each) => each.off === undefined);
}

/**
 * Shares a change report of one commit of a model: the one `at` names (any of its names), or
 * HEAD. The app made the link and hands only its fingerprint. Answers with the report and
 * the commit it tells of.
 */
export const shareFor = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    fingerprint: v.string(),
    at: v.optional(v.string()),
    words: v.optional(v.boolean()),
  },
  handler: async (ctx, args) => {
    if (!FINGERPRINT.test(args.fingerprint)) throw new ConvexError(REPORTED.token);
    const model = await theirModel(ctx, args.person, args.model);
    const commit =
      args.at !== undefined
        ? await commitNamed(ctx, model, args.at)
        : model.head
          ? await ctx.db.get(model.head)
          : null;
    if (!commit) throw new ConvexError(REPORTED.nothing);
    if (commit.kind === "copy") throw new ConvexError(REPORTED.beginning);
    if ((await liveOf(ctx, model._id)).length >= MOST_REPORTS) {
      throw new ConvexError(REPORTED.many);
    }
    const report = await ctx.db.insert("reports", {
      person: args.person,
      model: model._id,
      commit: commit._id,
      fingerprint: args.fingerprint,
      words: args.words ?? false,
    });
    return { report, commit: commit._id, hash: commit.hash ?? null };
  },
});

/**
 * Turns off the change reports of a model that are shared: those of the commit `at` names,
 * or all of them. From then their links open nothing. Answers with how many were turned off.
 */
export const offFor = serverMutation({
  args: { person: v.string(), model: v.id("models"), at: v.optional(v.string()) },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    const commit = args.at !== undefined ? await commitNamed(ctx, model, args.at) : null;
    const now = Date.now();
    let off = 0;
    for (const report of await liveOf(ctx, model._id)) {
      if (commit && report.commit !== commit._id) continue;
      await ctx.db.patch(report._id, { off: now });
      off++;
    }
    return off;
  },
});

/** The change reports of a model, for its history in the window: when, of which commit,
 * and whether they were turned off. Never a link: only its fingerprint is kept. */
export const mine = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const reports = await ctx.db
      .query("reports")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_LISTED);
    const told = [];
    for (const report of reports) {
      const commit = await ctx.db.get(report.commit);
      told.push({
        id: report._id,
        at: report._creationTime,
        hash: commit?.hash ?? null,
        words: report.words,
        off: report.off ?? null,
      });
    }
    return told;
  },
});

/**
 * One commit of a model, for its owner, as its page in the window opens it: the report's own
 * view, with their words. Nothing for a branch's beginning.
 */
export const ofCommit = personQuery({
  args: { model: v.id("models"), commit: v.id("commits") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const commit = await ctx.db.get(args.commit);
    if (!commit || commit.model !== model._id) return null;
    const view = await commitView(ctx, model, commit, true, commit._creationTime);
    if (!view) return null;
    // For its owner only, never on a shared report: one of the change's own tests with what
    // the model gave before and after, as the plainest telling of what changed. One whose
    // output moved first; never one that must refuse, whose outputs are kept apart.
    const audit = await auditOf(ctx, model);
    const tests = audit.changes.find((each) => each.commit === commit._id)?.tested?.tests ?? [];
    const plain = tests.filter(
      (test) =>
        test.kind === "plain" &&
        test.mustRefuse !== true &&
        test.of !== "standing" &&
        test.was !== null &&
        test.now !== "",
    );
    const shown = plain.find((test) => test.was !== test.now) ?? plain[0];
    return {
      ...view,
      shown: shown
        ? {
            asked: shown.asked,
            before: shown.was ?? "",
            after: shown.now,
            // What the test holds, and the agent's verdict of it, so that a difference that
            // does not matter is read as such.
            sentence: shown.sentence ?? "",
            verdict: shown.verdict ?? null,
            why: shown.why ?? null,
          }
        : null,
    };
  },
});

/** A report, for the person who shared it, by its name in the records: the window's link. */
export const one = personQuery({
  args: { report: v.id("reports") },
  handler: async (ctx, args) => {
    const report = await ctx.db.get(args.report);
    if (!report || report.person !== ctx.person.id) {
      throw new ConvexError("That report is not here.");
    }
    const view = await viewOf(ctx, report);
    return view ? { ...view, off: report.off ?? null } : null;
  },
});

/**
 * A report, for whoever holds its link: by the token in it, which is compared by its
 * fingerprint alone. Nothing, for a link that was never made, was turned off, or whose model
 * or account is gone.
 */
export const read = anyoneQuery({
  args: { token: v.string() },
  handler: async (ctx, args) => {
    if (!TOKEN.test(args.token)) return null;
    const fingerprint = await fingerprintOf(args.token);
    const report = await ctx.db
      .query("reports")
      .withIndex("by_fingerprint", (q) => q.eq("fingerprint", fingerprint))
      .first();
    if (!report || report.off !== undefined) return null;
    return await viewOf(ctx, report);
  },
});
