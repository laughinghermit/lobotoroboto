import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import { written } from "../convex/canonical";
import { aChange, aDraft, aModel, aPlan, askKeep, MEASURES, REVISION, yes } from "./visit";
import { asPerson, asServer, asStranger, world } from "./world";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  const stands = async () => (await ada.query(api.window.models, {}))[0]?.stands;
  return { deployment, ada, server, model, fact, stands };
}

describe("the window's list of models", () => {
  it("says how things stand for a model, through a whole visit", async () => {
    const { deployment, ada, server, model, fact, stands } = await begun();
    expect(await ada.query(api.window.models, {})).toEqual([
      {
        id: model,
        repo: "tiny/model",
        name: null,
        license: "apache-2.0",
        access: "public",
        size: 10,
        // A repository's row: no commits yet, no tests standing, and when it was brought in.
        commits: 0,
        tests: { passes: 0, fails: 0, changed: 0 },
        at: expect.any(Number),
        stands: { is: "nothing", needsYou: false },
      },
    ]);

    // The doctor asks for a yes: the model waits for the person.
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await stands()).toEqual({ is: "asked", needsYou: true, action: "change", findings: 0 });

    // The yes is given and a job takes the table: nothing to do but wait.
    expect((await yes(ada, request)).approved).toBe(true);
    const run = "run-0001";
    expect((await server.mutation(internal.requests.use, { person: "ada", request, run })).ok).toBe(
      true,
    );
    expect(await stands()).toEqual({
      is: "working",
      needsYou: false,
      training: false,
      doing: "change",
      line: null,
    });
    await server.mutation(api.table.tell, { person: "ada", model, run, line: "Step 3 of 25" });
    expect(await stands()).toMatchObject({ is: "working", line: "Step 3 of 25" });

    // The change is made and checked, and something else moved: it is not kept, that is
    // said, and the person is waited for.
    await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run,
      tensors: [aChange()],
      measures: MEASURES,
      checked: written({ v: 1, kind: "quick", findings: ["Two other facts changed."] }),
    });
    expect(await stands()).toEqual({
      is: "staged",
      needsYou: true,
      training: false,
      asks: true,
      findings: 1,
    });

    // They keep it anyway: asked and answered in one go, in the window.
    const keep = await askKeep(ada, model);
    expect(await stands()).toEqual({ is: "asked", needsYou: true, action: "keep", findings: 1 });
    expect((await yes(ada, keep)).approved).toBe(true);
    expect(await stands()).toEqual({ is: "kept", needsYou: false, changes: 1, passing: null });

    // Undone, the model is as it was: no kept change shapes it any more.
    const [commit] = await ada.query(api.commits.mine, { model });
    if (!commit) throw new Error("The change was not kept.");
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: commit.id,
      model,
    });
    expect(await stands()).toMatchObject({ is: "asked", action: "undo" });
    expect((await yes(ada, undo)).approved).toBe(true);
    expect(await stands()).toEqual({ is: "nothing", needsYou: false });
  });

  it("says that a model is being fetched, looked at, or could not be fetched", async () => {
    const { ada, server, model, stands } = await begun();
    const fetching = await server.mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/second",
      revision: REVISION,
      license: null,
      family: "tiny",
      parameters: null,
      size: 10,
    });
    const listed = async () => await ada.query(api.window.models, {});
    // Newest first.
    expect((await listed()).map((each) => each.id)).toEqual([fetching, model]);
    expect((await listed())[0]?.stands).toEqual({
      is: "getting",
      needsYou: false,
      line: "Fetching",
    });
    await server.mutation(api.models.failed, {
      person: "ada",
      model: fetching,
      line: "Not there.",
    });
    expect((await listed())[0]?.stands).toEqual({
      is: "failed",
      needsYou: false,
      line: "Not there.",
    });

    await server.mutation(api.models.working, {
      person: "ada",
      model,
      kind: "check-up",
      run: "check-0001",
      line: "Asking 200 questions",
    });
    expect(await stands()).toMatchObject({ is: "failed" });
    expect((await listed())[1]?.stands).toEqual({
      is: "looking",
      needsYou: false,
      kind: "check-up",
      line: "Asking 200 questions",
    });
  });

  it("lists only the person's own models, and only what waits for them", async () => {
    const { deployment, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const grace = asPerson(deployment, "grace", "Grace");
    expect(await grace.query(api.window.models, {})).toEqual([]);
    const hers = await aModel(deployment, "grace", "tiny/hers");
    expect(await grace.query(api.window.models, {})).toEqual([
      expect.objectContaining({ id: hers, stands: { is: "nothing", needsYou: false } }),
    ]);
    // Someone who is not signed in, or who holds a token from elsewhere, is told nothing.
    await expect(deployment.query(api.window.models, {})).rejects.toThrow();
    await expect(asStranger(deployment).query(api.window.models, {})).rejects.toThrow();
  });
});
