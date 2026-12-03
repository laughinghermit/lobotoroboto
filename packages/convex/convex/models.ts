// The models a person brought in from the Hugging Face Hub.
//
// Convex holds a model's name, its exact revision, and the names, sizes and hashes of its
// files. The weights themselves never come here.

import { ConvexError, v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx, QueryCtx } from "./_generated/server";
import { personQuery, serverMutation, serverQuery } from "./callers";
import { refuseLeaving } from "./leaving";
import {
  engineIsAJob,
  mayBegin,
  ONLY_IN_YOUR_ACCOUNT,
  OWN_CODE_ONLY_IN_YOUR_ACCOUNT,
} from "./place";
import { access, file } from "./schema";
import { ENDED_WAITS, mayWorkOn, refuseBeyondFree, refuseWaiting } from "./subscriptions";
import { cleaned } from "./words";
import { overlaysOf, SILENT_FOR } from "./yes";

const REPO = /^[A-Za-z0-9][A-Za-z0-9._-]*(\/[A-Za-z0-9][A-Za-z0-9._-]*)?$/;
const REVISION = /^[0-9a-f]{40}$/;
const SHA256 = /^[0-9a-f]{64}$/;
// The most models one person may hold, and the most lines shown beside one.
export const MOST_MODELS = 50;
const MOST_SHOWN = 50;
// What kind of job looks at a model: "check-up".
const KIND = /^[a-z][a-z-]{0,39}$/;

/**
 * A person's model, or a refusal. Nobody is handed a model that is not theirs, and nobody
 * one that is going: once the person's yes to remove it was taken, nothing reads it or
 * writes to it (removal.ts).
 */
export async function theirModel(
  ctx: QueryCtx,
  person: string,
  model: Id<"models">,
): Promise<Doc<"models">> {
  const found = await ctx.db.get(model);
  if (!found || found.person !== person || found.going !== undefined) {
    throw new ConvexError("That model is not here. `models` lists the person's models by name.");
  }
  return found;
}

/** A person's models, newest first, as they are listed. */
async function modelsOf(ctx: QueryCtx, person: string) {
  const models = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .order("desc")
    .take(MOST_MODELS);
  const listed = [];
  for (const model of models) {
    if (model.going !== undefined) continue;
    listed.push({
      id: model._id,
      repo: model.repo,
      // A copy is called by its own name, and says what it is a copy of.
      ...(model.name === undefined
        ? {}
        : { name: model.name, copyOf: (await beginningOf(ctx, model))?.copy?.of ?? null }),
      state: model.state,
      line: model.line,
      size: model.size,
      license: model.license,
      access: model.access ?? "public",
    });
  }
  return listed;
}

/** A person's models, newest first, for the doctor's tools. */
export const listFor = serverQuery({
  args: { person: v.string() },
  handler: async (ctx, args) => await modelsOf(ctx, args.person),
});

/** One model of a person's, with what it said lately and the doctor's lines beside it. */
export const one = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const looks = await ctx.db
      .query("looks")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_SHOWN);
    const lines = await ctx.db
      .query("lines")
      .withIndex("by_model", (q) => q.eq("model", model._id))
      .order("desc")
      .take(MOST_SHOWN);
    return {
      id: model._id,
      repo: model.repo,
      // A copy's own name. Nothing for a model brought in from the Hub.
      name: model.name ?? null,
      // What a copy began as: the first event of its history.
      copy: await copiedAs(ctx, model),
      revision: model.revision,
      state: model.state,
      line: model.line,
      size: model.size,
      license: model.license,
      access: model.access ?? "public",
      parameters: model.parameters,
      // How many layers it has, where that is known: nothing for a model brought in before.
      layers: model.layers ?? null,
      // The library classes it names itself (its configuration's architectures, a pipeline's
      // own class), from which the window says what kind of AI it is. None where not read.
      classes: classesNamed(model.about),
      // Its family as its configuration names it ("llama"), for what kind of AI it is where
      // its classes were not kept.
      family: model.family,
      // A job that is looking at the model right now, and how that goes.
      work: model.work ? { kind: model.work.kind, line: model.work.line } : null,
      looks: looks.reverse().map((look) => ({
        id: look._id,
        prompt: look.prompt,
        next: look.next,
        continuation: look.continuation,
        at: look._creationTime,
      })),
      lines: lines.reverse().map((line) => ({
        id: line._id,
        by: line.by,
        text: line.text,
        at: line._creationTime,
      })),
    };
  },
});

/** The library classes a model's raw facts name: its architectures, or a pipeline's class. */
function classesNamed(about: string | undefined): string[] {
  if (about === undefined) return [];
  try {
    const facts = JSON.parse(about) as {
      settings?: { architectures?: unknown; _class_name?: unknown } | null;
    };
    const named = [
      ...(Array.isArray(facts.settings?.architectures) ? facts.settings.architectures : []),
      facts.settings?._class_name,
    ];
    return named.filter((each): each is string => typeof each === "string").slice(0, 8);
  } catch {
    return [];
  }
}

/** Notes that a model is being fetched for a person. Asking twice names the same model. */
/** The longest record of a model's raw facts: a configuration trimmed, and a little more. */
const MOST_ABOUT = 60_000;

export const begin = serverMutation({
  args: {
    person: v.string(),
    repo: v.string(),
    revision: v.string(),
    license: v.union(v.string(), v.null()),
    family: v.string(),
    parameters: v.union(v.number(), v.null()),
    // For a pipeline, how many of its parameters are its denoiser's. Left out otherwise.
    denoiserParameters: v.optional(v.number()),
    // How many layers its configuration says it has. Left out where it does not say.
    layers: v.optional(v.number()),
    size: v.number(),
    // Who may read it on the Hub. Left out: public.
    access: v.optional(access),
    // Only its own code opens it: a plain fact, kept in its record and told in its log.
    runsOwnCode: v.optional(v.literal(true)),
    // Its raw facts, as the tools wrote them from the look (2026-11-30).
    about: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    // Nothing is brought in for a person whose account is being deleted.
    await refuseLeaving(ctx, args.person);
    // A gated or private model only where the job that opens it runs in the person's own
    // account, with their own access.
    if (!mayBegin(args.access ?? "public")) throw new ConvexError(ONLY_IN_YOUR_ACCOUNT);
    // A model's own code runs only in a GPU job in the person's own account.
    if (args.runsOwnCode && !engineIsAJob()) {
      throw new ConvexError(OWN_CODE_ONLY_IN_YOUR_ACCOUNT);
    }
    if (!REPO.test(args.repo)) throw new ConvexError("That is not a model's name on the Hub.");
    if (!REVISION.test(args.revision)) {
      throw new ConvexError("A model is named by its exact revision.");
    }
    if (!Number.isSafeInteger(args.size) || args.size < 0) {
      throw new ConvexError("A model's size is a whole number of bytes.");
    }
    if (
      args.denoiserParameters !== undefined &&
      (!Number.isSafeInteger(args.denoiserParameters) ||
        args.denoiserParameters < 1 ||
        args.parameters === null ||
        args.denoiserParameters > args.parameters)
    ) {
      throw new ConvexError("A denoiser's parameters are a whole number among the model's.");
    }
    if (args.layers !== undefined && (!Number.isSafeInteger(args.layers) || args.layers < 1)) {
      throw new ConvexError("A model's layers are a whole number above nothing.");
    }
    if (args.about !== undefined && args.about.length > MOST_ABOUT) {
      throw new ConvexError(`A model's facts are kept to ${MOST_ABOUT} characters.`);
    }
    // The model brought in from the Hub, and not a copy of it, which has the same name there.
    const already = (
      await ctx.db
        .query("models")
        .withIndex("by_person_and_repo", (q) =>
          q.eq("person", args.person).eq("repo", args.repo).eq("revision", args.revision),
        )
        .take(MOST_MODELS)
    ).find((model) => model.name === undefined);
    if (already) {
      if (already.going !== undefined) {
        throw new ConvexError("This model is being removed. Bring it in again in a minute.");
      }
      if (already.state === "failed") {
        // Fetching it again starts a GPU in the person's account: work, which the plan
        // decides like any other.
        await refuseWaiting(ctx, args.person, already._id);
        await ctx.db.patch(already._id, { state: "fetching", line: "Fetching" });
      }
      // A pipeline brought in before its parts were counted gets the count where it is told.
      if (args.denoiserParameters !== undefined && already.denoiserParameters === undefined) {
        await ctx.db.patch(already._id, {
          parameters: args.parameters,
          denoiserParameters: args.denoiserParameters,
        });
      }
      // A model brought in before its layers were asked gets them where they are told now.
      if (args.layers !== undefined && already.layers === undefined) {
        await ctx.db.patch(already._id, { layers: args.layers });
      }
      // Its makers or its owner may have changed who may read it since.
      if (args.access !== undefined && (already.access ?? "public") !== args.access) {
        await ctx.db.patch(already._id, { access: args.access });
      }
      if (args.runsOwnCode && already.runsOwnCode !== true) {
        await ctx.db.patch(already._id, { runsOwnCode: true });
      }
      // Its facts as the look at its revision read them, where they were not kept before.
      if (args.about !== undefined && already.about === undefined) {
        await ctx.db.patch(already._id, { about: args.about });
      }
      return already._id;
    }
    // One model is free. More are for those who subscribe, where the plan's limit holds.
    await refuseBeyondFree(ctx, args.person);
    await refuseMoreModels(ctx, args.person);
    // A model is called by its name, and no two alike: a copy may be called what this is,
    // or as the window would list it.
    if ((await calledAlike(ctx, args.person, args.repo, true)).some((each) => each.name)) {
      throw new ConvexError(
        "A branch of yours is called that already, or as this model would be listed, so the two could not be told apart. Remove the branch first, or clone another.",
      );
    }
    const id = await ctx.db.insert("models", {
      ...args,
      access: args.access ?? "public",
      // What the Hub says of a model is text from outside: made plain, and cut.
      license: args.license === null ? null : cleaned(args.license, 60),
      family: cleaned(args.family, 40),
      files: [],
      state: "fetching",
      line: "Fetching",
    });
    return id;
  },
});

/** Says, in a sentence, how the fetching of a model stands. */
export const tell = serverMutation({
  args: { person: v.string(), model: v.id("models"), line: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state === "fetching")
      await ctx.db.patch(model._id, { line: cleaned(args.line, 200) });
    return null;
  },
});

/** Writes down the files a model is made of, once they are fetched and checked. */
export const fetched = serverMutation({
  args: { person: v.string(), model: v.id("models"), files: v.array(file) },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (args.files.length === 0) throw new ConvexError("A model is made of at least one file.");
    for (const each of args.files) {
      if (!SHA256.test(each.sha256) || !Number.isSafeInteger(each.size) || each.size < 0) {
        throw new ConvexError(`The record of ${each.path} is not a size and a sha256.`);
      }
    }
    if (model.state === "ready") {
      // The files a model is made of are written down once. Pointing a model at other
      // bytes would change it without anyone's yes. Asked a second time with the same
      // files, as after a restart, this changes nothing.
      const same =
        model.files.length === args.files.length &&
        model.files.every((each, at) => {
          const other = args.files[at];
          return (
            other !== undefined &&
            other.path === each.path &&
            other.size === each.size &&
            other.sha256 === each.sha256
          );
        });
      if (!same) {
        throw new ConvexError("This model's files are written down already. They do not change.");
      }
      return null;
    }
    await ctx.db.patch(model._id, { files: args.files, state: "ready", line: "Ready" });
    return null;
  },
});

/** Writes down that a model could not be fetched, and why, in a sentence. */
export const failed = serverMutation({
  args: { person: v.string(), model: v.id("models"), line: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready") {
      await ctx.db.patch(model._id, { state: "failed", line: cleaned(args.line, 200) });
    }
    return null;
  },
});

/**
 * Says that a job is looking at a model, and how that goes right now. One such job at a
 * time: another job is told that the model is being looked at.
 */
export const working = serverMutation({
  args: {
    person: v.string(),
    model: v.id("models"),
    kind: v.string(),
    run: v.string(),
    line: v.string(),
  },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.state !== "ready")
      throw new ConvexError(
        "The model is not ready. `job` says how it stands; ask again once it is ready.",
      );
    if (!KIND.test(args.kind)) throw new ConvexError("A job's kind is a word in small letters.");
    // A job whose GPU the person stopped does not take the model again.
    if (model.stoppedRun === args.run) return false;
    const now = Date.now();
    const gone = model.work !== undefined && now - (model.work.at ?? 0) > SILENT_FOR;
    if (model.work && model.work.run !== args.run && !gone) return false;
    // Work is begun only on a model the person's plan lets them work on. A job that holds
    // the model already goes on to its end.
    if (model.work?.run !== args.run && !(await mayWorkOn(ctx, args.person, model._id))) {
      throw new ConvexError(ENDED_WAITS);
    }
    await ctx.db.patch(model._id, {
      work: {
        kind: args.kind,
        run: args.run,
        line: cleaned(args.line, 200),
        at: now,
      },
    });
    return true;
  },
});

/** Says that a job has done looking at a model, whatever became of it. */
export const worked = serverMutation({
  args: { person: v.string(), model: v.id("models"), run: v.string() },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, args.person, args.model);
    if (model.work?.run === args.run) await ctx.db.patch(model._id, { work: undefined });
    return null;
  },
});

/**
 * Ends the work that only looks at a model, where the person stopped the GPU it ran on.
 * The job that was at it is not let back. Answers with whether there was any.
 */
export async function stopLooking(ctx: MutationCtx, model: Doc<"models">): Promise<boolean> {
  if (!model.work) return false;
  await ctx.db.patch(model._id, { work: undefined, stoppedRun: model.work.run });
  return true;
}

function forTheEngine(model: Doc<"models">) {
  return {
    id: model._id,
    repo: model.repo,
    // What a copy is called by. Nothing for a model brought in from the Hub: its name there.
    ...(model.name === undefined ? {} : { name: model.name }),
    revision: model.revision,
    family: model.family,
    access: model.access ?? "public",
    state: model.state,
    line: model.line,
    files: model.files,
    // What kept changes gave the model: asked anything, it answers as its history has it.
    overlays: overlaysOf(model),
    // How many layers it has, where that is known: the tools tell layers "of N".
    ...(model.layers === undefined ? {} : { layers: model.layers }),
    // Its raw facts, as the tools wrote them from the look at its revision.
    ...(model.about === undefined ? {} : { about: model.about }),
    // A job that is looking at the model right now, and how that goes.
    work: model.work ? { kind: model.work.kind, line: model.work.line } : null,
  };
}

/** A person's model by its own name in the records, for a job. */
export const oneFor = serverQuery({
  args: { person: v.string(), model: v.id("models") },
  handler: async (ctx, args) => forTheEngine(await theirModel(ctx, args.person, args.model)),
});

/**
 * A person's model by the name it is called: a copy by its own name, and otherwise a model
 * brought in from the Hub by its name there, the newest if several. Never a copy by the
 * name of the model it is a copy of.
 */
export const named = serverQuery({
  args: { person: v.string(), repo: v.string() },
  handler: async (ctx, args) => {
    const copies = await ctx.db
      .query("models")
      .withIndex("by_person_and_name", (q) => q.eq("person", args.person).eq("name", args.repo))
      .take(MOST_MODELS);
    const copy = copies.find((model) => model.going === undefined);
    if (copy) return forTheEngine(copy);
    const models = await ctx.db
      .query("models")
      .withIndex("by_person_and_repo", (q) => q.eq("person", args.person).eq("repo", args.repo))
      .order("desc")
      .take(MOST_MODELS);
    const model = models.find((each) => each.name === undefined);
    return model && model.going === undefined ? forTheEngine(model) : null;
  },
});

/** Refuses a model more than one person may hold. */
export async function refuseMoreModels(ctx: QueryCtx, person: string): Promise<void> {
  const held = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(MOST_MODELS);
  if (held.length >= MOST_MODELS) {
    throw new ConvexError(`One person holds at most ${MOST_MODELS} models.`);
  }
}

/** What a model is called, as the person reads it: a copy's name, or its name on the Hub. */
export function calledOf(model: Pick<Doc<"models">, "repo" | "name">): string {
  return model.name ?? model.repo;
}

/**
 * The person's models that are called like a name, in either case: by the whole of it, or,
 * with `short`, by its last part too, which is how the window lists a model.
 */
export async function calledAlike(
  ctx: QueryCtx,
  person: string,
  name: string,
  short: boolean,
): Promise<Doc<"models">[]> {
  const lower = (text: string) => text.toLowerCase();
  const last = (text: string) => text.slice(text.lastIndexOf("/") + 1);
  const wanted = lower(name);
  const held = await ctx.db
    .query("models")
    .withIndex("by_person", (q) => q.eq("person", person))
    .take(MOST_MODELS);
  return held.filter((model) => {
    if (model.going !== undefined) return false;
    const called = lower(calledOf(model));
    return called === wanted || (short && last(called) === last(wanted));
  });
}

/** A copy's first commit, where its history begins. Nothing for any other model. */
async function beginningOf(ctx: QueryCtx, model: Doc<"models">): Promise<Doc<"commits"> | null> {
  if (model.name === undefined) return null;
  const [first] = await ctx.db
    .query("commits")
    .withIndex("by_model", (q) => q.eq("model", model._id))
    .order("asc")
    .take(1);
  return first?.kind === "copy" ? first : null;
}

/**
 * What a copy began as, from the first commit of its history: what it is a copy of, when it
 * was started, and how many changes it began with. Nothing for any other model.
 */
export async function copiedAs(
  ctx: QueryCtx,
  model: Doc<"models">,
): Promise<{
  of: string;
  at: number;
  kept: number;
  refusesLess: boolean;
  from: string | null;
} | null> {
  const first = await beginningOf(ctx, model);
  if (!first?.copy) return null;
  // The hash of the commit it began at, where that commit had one: its first parent.
  const [parent] = first.sealed?.parents ?? [];
  return {
    of: first.copy.of,
    at: first._creationTime,
    kept: first.copy.kept,
    refusesLess: first.copy.refusesLess,
    from: parent && "hash" in parent ? parent.hash : null,
  };
}

/**
 * Whether any model that is not going is made of these files, whoever's it is. The app
 * asks before it takes a removed model's files out of the engine's store: they stay
 * while anyone's model uses them. It says nothing of whose.
 */
export const filesInUse = serverQuery({
  args: { repo: v.string(), revision: v.string() },
  handler: async (ctx, args) => {
    const models = await ctx.db
      .query("models")
      .withIndex("by_repo", (q) => q.eq("repo", args.repo).eq("revision", args.revision))
      .take(100);
    return models.some((model) => model.going === undefined);
  },
});
