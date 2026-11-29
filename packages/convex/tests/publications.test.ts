// Posting a changed model to a private repository of the person's own on Hugging Face:
// only under their yes, used once by one job, for the model as its history stood.

import { afterEach, describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { CARD_RECORD, POSTED_PRIVATE, read, type ShownPublish } from "../convex/shown";
import { SILENT_FOR } from "../convex/yes";
import {
  aChange,
  aDraft,
  aModel,
  CHECKED,
  kept,
  sha,
  staged,
  TENSOR,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

// Every test file of this kind reads the Convex sources too, for the rules held in words.
const sources = import.meta.glob<string>("../convex/**/*.ts", {
  eager: true,
  query: "?raw",
  import: "default",
});

const RUN = "post-run-0001";
const COMMIT = "0123456789abcdef0123456789abcdef01234567";

afterEach(() => {
  vi.useRealTimers();
});

/** A model of Ada's with one change kept in it. Her name on Hugging Face is "Ada". */
async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  const commit = await kept(deployment, ada, model, fact);
  return { deployment, ada, server, model, fact, commit };
}

/**
 * The question, raised as the agent's tool raises it: with the person's name on Hugging
 * Face as Hugging Face said it to their sign-in. Here it is "Ada".
 */
async function asked(
  server: ReturnType<typeof asServer>,
  model: Id<"models">,
  name?: string,
  person = "ada",
) {
  const raised = await server.mutation(api.requests.askPublishFor, {
    person,
    model,
    namespace: person === "ada" ? "Ada" : "Grace",
    ...(name === undefined ? {} : { name }),
  });
  return raised.request;
}

async function shown(ada: ReturnType<typeof asPerson>, request: Id<"requests">) {
  return (await read(await ada.query(api.requests.one, { request }))) as ShownPublish;
}

describe("asking to post a model", () => {
  it("asks about the model as its history stands, and a private repository in the person's own account", async () => {
    const { ada, server, model, commit } = await begun();
    const request = await asked(server, model);
    const text = await shown(ada, request);
    expect(text).toMatchObject({
      action: "publish",
      model: { repo: "tiny/model", revision: "a".repeat(40) },
      head: commit,
      kept_changes: 1,
      more: false,
      // Named after the model when no name is given, in the person's own account.
      repository: "Ada/model-lobotoroboto",
      posted: POSTED_PRIVATE,
      card: CARD_RECORD,
    });
    // There is no field that says whether it is private: it always is.
    expect(Object.keys(text).filter((key) => /private|public|visib/i.test(key))).toEqual([]);
  });

  it("takes a name of the person's, and the agent's ask with the name Hugging Face gave the app", async () => {
    const { deployment, ada, server, model } = await begun();
    const first = await server.mutation(api.requests.askPublishFor, {
      person: "ada",
      model,
      namespace: "ada-lovelace",
    });
    expect(first.repo).toBe("ada-lovelace/model-lobotoroboto");
    const theirs = first.request;
    expect((await shown(ada, theirs)).repository).toBe("ada-lovelace/model-lobotoroboto");
    // Asked again with a name of the person's, the newer question takes the older one's
    // place, and it is the doctor's, answered by the person's words passed on.
    const named = await asked(server, model, "my_model.v2");
    expect((await shown(ada, named)).repository).toBe("Ada/my_model.v2");
    expect((await ada.query(api.requests.one, { request: theirs })).state).toBe("withdrawn");
    expect((await ada.query(api.requests.one, { request: named })).askedBy).toBe("doctor");
    expect(await yesThroughAgent(deployment, named)).toMatchObject({ approved: true });
  });

  it("is not asked where posting is not turned on: signing in there asks for no such permission", async () => {
    const { ada, server, model } = await begun();
    Reflect.deleteProperty(process.env, "HF_CAN_POST");
    try {
      const refusal =
        "Pushing is not turned on here yet: signing in does not ask Hugging Face for the permission it takes.";
      await expect(asked(server, model)).rejects.toThrow(refusal);
      // And it is the first thing the app is told, before any sign-in is read.
      expect(await server.query(api.requests.whyNotPostedFor, { person: "ada", model })).toBe(
        refusal,
      );
      await expect(
        server.mutation(api.requests.askPublishFor, {
          person: "ada",
          model,
          namespace: "ada-lovelace",
        }),
      ).rejects.toThrow(refusal);
      expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    } finally {
      process.env.HF_CAN_POST = "on";
    }
  });

  it("refuses a name Hugging Face does not take, and a person's name that is not one", async () => {
    const { ada, server, model } = await begun();
    for (const name of ["", "-dash", "dot.", "two--dashes", "two..dots", "a/b", "x.git", "é"]) {
      await expect(asked(server, model, name), name).rejects.toThrow(/does not take that name/);
    }
    await expect(asked(server, model, "x".repeat(97))).rejects.toThrow(/does not take that name/);
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    for (const namespace of ["", "Ada Lovelace", "a/b", "-ada"]) {
      await expect(
        server.mutation(api.requests.askPublishFor, { person: "ada", model, namespace }),
        namespace,
      ).rejects.toThrow(/name on Hugging Face is not known/);
    }
  });

  it("refuses a model with nothing kept in it", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await aModel(deployment);
    await expect(asked(server, model)).rejects.toThrow(
      "Nothing was committed in this model. There is nothing to push.",
    );
    expect(await server.query(api.requests.whyNotPostedFor, { person: "ada", model })).toBe(
      "Nothing was committed in this model. There is nothing to push.",
    );
  });

  it("says whether a model can be posted, before anything is asked", async () => {
    const { deployment, server, model } = await begun();
    const why = (of: Id<"models">) =>
      server.query(api.requests.whyNotPostedFor, { person: "ada", model: of });
    expect(await why(model)).toBeNull();
    // A model nothing was changed in cannot.
    const untouched = await aModel(deployment, "ada", "ada/another");
    expect(await why(untouched)).toBe(
      "Nothing was committed in this model. There is nothing to push.",
    );
    // Nor any model where posting is not turned on.
    Reflect.deleteProperty(process.env, "HF_CAN_POST");
    try {
      expect(await why(model)).toMatch(/Pushing is not turned on here yet/);
    } finally {
      process.env.HF_CAN_POST = "on";
    }
  });

  it("refuses while a change waits on the table, and while work is under way", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    // A second change, staged with a check that found something: it waits there.
    await staged(deployment, ada, model, fact, {
      run: "run-0002",
      change: aChange(TENSOR, sha("3")),
    });
    await expect(asked(server, model)).rejects.toThrow(
      /A change is staged. Commit it or throw it away first/,
    );
    expect(await server.query(api.requests.whyNotPostedFor, { person: "ada", model })).toMatch(
      /A change is staged. Commit it or throw it away first/,
    );
    await server.mutation(api.table.throwAwayFor, { person: "ada", model });
    await server.mutation(api.models.working, {
      person: "ada",
      model,
      kind: "check-up",
      run: "check-0001",
      line: "At work",
    });
    await expect(asked(server, model)).rejects.toThrow(/Work is under way/);
    expect(await server.query(api.requests.whyNotPostedFor, { person: "ada", model })).toMatch(
      /Work is under way/,
    );
  });

  it("refuses another person's model, and asks nobody but the server's side and the person", async () => {
    const { deployment, server, model } = await begun();
    await expect(asked(server, model, undefined, "grace")).rejects.toThrow(
      "That model is not here.",
    );
    expect(await server.query(api.requests.whyNotPostedFor, { person: "grace", model })).toBe(
      "The model is no longer there.",
    );
    await expect(
      server.mutation(api.requests.askPublishFor, { person: "grace", model, namespace: "grace" }),
    ).rejects.toThrow("That model is not here.");
    // The person cannot pretend to be the server's side, nor the other way round.
    await expect(
      asPerson(deployment).mutation(api.requests.askPublishFor, {
        person: "ada",
        model,
        namespace: "ada",
      }),
    ).rejects.toThrow();
    // The person's own ways of asking it are gone: the window only shows (2026-11-26).
    expect(Object.keys(api.requests)).not.toContain("askPublish");
    expect(Object.keys(api.requests)).not.toContain("askPublishInWindow");
  });
});

describe("using the yes to post", () => {
  it("is used once, by one job, and begins one posting of the model as it stands", async () => {
    const { deployment, ada, server, model, commit } = await begun();
    const { request } = await server.mutation(api.requests.askPublishFor, {
      person: "ada",
      model,
      namespace: "ada",
    });
    // Before the yes, nothing can be used.
    expect(
      await server.mutation(api.requests.usePublish, { person: "ada", request, run: RUN }),
    ).toEqual({ ok: false, why: "There is no yes to use." });
    expect((await yesThroughAgent(deployment, request)).approved).toBe(true);
    const used = await server.mutation(api.requests.usePublish, {
      person: "ada",
      request,
      run: RUN,
    });
    if (!used.ok) throw new Error(used.why);
    expect(used).toMatchObject({
      repo: "ada/model-lobotoroboto",
      head: commit,
      model: { repo: "tiny/model", license: "apache-2.0", tensors: [{ sha256: sha("2") }] },
    });
    expect(used.audit.changes).toHaveLength(1);
    // The card's history is handed out cut at the commit that is posted.
    expect(used.audit.changes.at(-1)?.commit).toBe(used.head);
    // The same job, again after a restart, gets the same posting; any other job nothing.
    const again = await server.mutation(api.requests.usePublish, {
      person: "ada",
      request,
      run: RUN,
    });
    expect(again.ok && again.publication).toBe(used.publication);
    expect(
      await server.mutation(api.requests.usePublish, {
        person: "ada",
        request,
        run: "another-run-0001",
      }),
    ).toEqual({ ok: false, why: "This yes was already used." });
    // Nothing of the model changed: no table was taken.
    const record = await server.query(api.models.oneFor, { person: "ada", model });
    expect(record.overlays).toEqual(used.model.tensors);
    expect(await ada.query(api.publications.latest, { model })).toMatchObject({
      state: "posting",
      repo: "ada/model-lobotoroboto",
      commit,
      current: true,
      url: null,
    });
    // While it posts, it is not asked for again.
    await expect(asked(server, model)).rejects.toThrow(/being posted already/);
    // Nor is the model removed while it posts.
    await expect(
      server.mutation(api.requests.askRemoveModelFor, { person: "ada", model }),
    ).rejects.toThrow("This model is being pushed. Wait for that to end.");
  });

  it("is refused when the model's history moved after the yes", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const request = await asked(server, model);
    expect((await yes(ada, request)).approved).toBe(true);
    // Another change is kept after the yes: the model is no longer what was said yes to.
    await staged(deployment, ada, model, fact, {
      run: "run-0002",
      checked: CHECKED,
      change: aChange(TENSOR, sha("3")),
    });
    expect(
      await server.mutation(api.requests.usePublish, { person: "ada", request, run: RUN }),
    ).toEqual({ ok: false, why: "The model changed since the yes. It has to be asked again." });
    expect(await ada.query(api.publications.latest, { model })).toBeNull();
    expect((await ada.query(api.requests.one, { request })).state).toBe("withdrawn");
  });

  it("is refused to another person's yes, and for a request of another kind", async () => {
    const { ada, server, model } = await begun();
    const request = await asked(server, model);
    await yes(ada, request);
    await expect(
      server.mutation(api.requests.usePublish, { person: "grace", request, run: RUN }),
    ).rejects.toThrow("That request is not here.");
    const remove = await server.mutation(api.requests.askRemoveModelFor, { person: "ada", model });
    expect(
      await server.mutation(api.requests.usePublish, { person: "ada", request: remove, run: RUN }),
    ).toEqual({ ok: false, why: "Only a yes to post a model is used by this job." });
    // And a yes to post is used by no job of the operating table.
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: RUN }),
    ).toMatchObject({ ok: false });
  });

  it("is refused once it waited too long", async () => {
    vi.useFakeTimers();
    const { ada, server, model } = await begun();
    const request = await asked(server, model);
    await yes(ada, request);
    vi.advanceTimersByTime(11 * 60 * 1000);
    expect(
      await server.mutation(api.requests.usePublish, { person: "ada", request, run: RUN }),
    ).toEqual({ ok: false, why: "The yes waited too long to be used. It has to be asked again." });
  });
});

describe("how a posting stands", () => {
  async function posting() {
    const begin = await begun();
    const request = await asked(begin.server, begin.model);
    await yes(begin.ada, request);
    const used = await begin.server.mutation(api.requests.usePublish, {
      person: "ada",
      request,
      run: RUN,
    });
    if (!used.ok) throw new Error(used.why);
    return begin;
  }

  it("is told by its own job alone, and ends posted at the address the yes named", async () => {
    const { ada, server, model } = await posting();
    expect(
      await server.mutation(api.publications.tell, { person: "ada", run: "other-run", line: "x" }),
    ).toBe(false);
    expect(
      await server.mutation(api.publications.tell, { person: "grace", run: RUN, line: "x" }),
    ).toBe(false);
    expect(
      await server.mutation(api.publications.tell, {
        person: "ada",
        run: RUN,
        line: "Uploading 3 files",
      }),
    ).toBe(true);
    expect(await server.query(api.publications.latestFor, { person: "ada", model })).toMatchObject({
      state: "posting",
      line: "Uploading 3 files",
    });
    // A commit's name that is not one is not written.
    expect(
      await server.mutation(api.publications.posted, { person: "ada", run: RUN, revision: "main" }),
    ).toBe(false);
    expect(
      await server.mutation(api.publications.posted, { person: "ada", run: RUN, revision: COMMIT }),
    ).toBe(true);
    expect(await ada.query(api.publications.latest, { model })).toMatchObject({
      state: "posted",
      url: "https://huggingface.co/Ada/model-lobotoroboto",
      revision: COMMIT,
    });
    // Once it ended, nothing more is written to it.
    expect(
      await server.mutation(api.publications.failed, { person: "ada", run: RUN, why: "No." }),
    ).toBe(false);
    // And it may be asked for again.
    await asked(server, model);
  });

  it("is told as failed when it failed, or when its job fell silent", async () => {
    vi.useFakeTimers();
    const { ada, server, model } = await posting();
    vi.advanceTimersByTime(SILENT_FOR + 1000);
    expect(await ada.query(api.publications.latest, { model })).toMatchObject({ state: "failed" });
    // A model whose posting fell silent may be asked for again.
    await asked(server, model);
    expect(
      await server.mutation(api.publications.failed, {
        person: "ada",
        run: RUN,
        why: "Hugging Face did not answer.",
      }),
    ).toBe(true);
    expect(await ada.query(api.publications.latest, { model })).toMatchObject({
      state: "failed",
      line: "Hugging Face did not answer.",
    });
  });

  it("is read by the person whose model it is, and nobody else", async () => {
    const { deployment, model } = await posting();
    await expect(
      asPerson(deployment, "grace", "Grace").query(api.publications.latest, { model }),
    ).rejects.toThrow("That model is not here.");
    await expect(
      asServer(deployment).query(api.publications.latestFor, { person: "grace", model }),
    ).rejects.toThrow("That model is not here.");
  });
});

describe("a posted model is private, always", () => {
  it("has no field anywhere in the records that could say otherwise", () => {
    for (const [path, written] of Object.entries(sources)) {
      if (path.includes("/_generated/")) continue;
      // What the code does, without what its comments say.
      const text = written.replace(/\/\/[^\n]*/g, "");
      // No visibility is ever written, and nothing is ever said to be public.
      expect(text, path).not.toMatch(/\bvisibility\b|\bprivate:\s*(true|false|v\.)/);
      expect(text, path).not.toMatch(/\bpublic:\s*/);
    }
    const schema = (sources["../convex/schema.ts"] ?? "").replace(/\/\/[^\n]*/g, "");
    const table = schema.slice(schema.indexOf("publications: defineTable("));
    expect(table.slice(0, table.indexOf("})"))).not.toMatch(/\b(private|public|visib\w*)\b/i);
  });
});
