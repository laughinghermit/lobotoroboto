import { describe, expect, it } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import {
  aChange,
  aDraft,
  aModel,
  aPlan,
  CHECKED,
  FOUND,
  kept,
  MEASURES,
  OTHER_TENSOR,
  recorded,
  sha,
  staged,
  TENSOR,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

/** A person, a model, and a job at the model's operating table with the person's yes. */
async function atTheTable(run = "run-0001") {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  const plan = await aPlan(deployment, model, fact);
  const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
  await yes(ada, request);
  await server.mutation(internal.requests.use, { person: "ada", request, run });
  const stage = (
    tensors: ReturnType<typeof aChange>[],
    by = run,
    on: Id<"models"> = model,
    measures = MEASURES,
  ) =>
    // Its check found something, so that what is staged stays on the table: these are
    // tests of the table. A change whose check found nothing is kept at once.
    server.mutation(api.table.stage, {
      person: "ada",
      model: on,
      run: by,
      tensors,
      measures,
      checked: FOUND,
    });
  return { deployment, ada, server, model, fact, request, stage };
}

describe("the operating table", () => {
  it("is held by the one job that used the yes, and is staged once", async () => {
    const { ada, model, stage } = await atTheTable();
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "working",
      tensors: [],
    });
    await expect(stage([aChange()], "run-0002")).rejects.toThrow(
      "This job no longer holds the model's operating table. Its result is not staged.",
    );
    await stage([aChange()]);
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "staged",
      tensors: [recorded(null)],
      measures: MEASURES,
      checked: FOUND,
    });
    // The same job saying the same again, after a restart, changes nothing.
    await stage([aChange()]);
    // Anything else is refused: what is staged is what the person will be asked about.
    await expect(stage([aChange(TENSOR, sha("3"))])).rejects.toThrow("A change is already staged.");
    expect((await ada.query(api.table.on, { model }))?.tensors).toEqual([recorded(null)]);
  });

  it("takes no result that arrives after the person threw the change away", async () => {
    const { ada, model, stage } = await atTheTable();
    await ada.mutation(api.table.throwAway, { model });
    await expect(stage([aChange()])).rejects.toThrow("Its result is not staged.");
    expect(await ada.query(api.table.on, { model })).toBeNull();
  });

  it("takes no result after a no: that job was never at the table", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await ada.mutation(api.requests.deny, { request });
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" });
    await expect(
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [aChange()],
        measures: MEASURES,
        checked: FOUND,
      }),
    ).rejects.toThrow("Its result is not staged.");
  });

  it("takes only the tensors the plan names", async () => {
    const { ada, model, stage } = await atTheTable();
    await expect(stage([aChange(OTHER_TENSOR)])).rejects.toThrow(
      `The plan does not name ${OTHER_TENSOR}. It is not staged.`,
    );
    await expect(stage([aChange(), aChange(OTHER_TENSOR)])).rejects.toThrow(
      "The plan does not name",
    );
    expect((await ada.query(api.table.on, { model }))?.state).toBe("working");
  });

  it("takes a weight's fp8 scales beside the weight, and never alone", async () => {
    const { ada, model, stage } = await atTheTable();
    const scales = { name: `${TENSOR}_scale_inv`, after: sha("4"), dtype: "BF16", shape: [1, 1] };
    const numbers = { ...aChange(), dtype: "F8_E4M3" };
    await expect(stage([scales])).rejects.toThrow(`The plan does not name ${TENSOR}_scale_inv.`);
    const elsewhere = { ...scales, name: `${OTHER_TENSOR}_scale_inv` };
    await expect(stage([aChange(OTHER_TENSOR), elsewhere])).rejects.toThrow(
      "The plan does not name",
    );
    await stage([numbers, scales]);
    expect((await ada.query(api.table.on, { model }))?.tensors).toEqual([
      { ...numbers, before: null },
      { ...scales, before: null },
    ]);
  });

  it("says itself what a tensor was: what the history has, or the model's own files", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    // A first change: the tensor was what the model's own files hold, which is written
    // down as nothing. No name of bytes is taken from the job for it.
    await staged(deployment, ada, model, fact);
    expect((await ada.query(api.table.on, { model }))?.tensors).toEqual([recorded(null)]);
    await yes(ada, await ada.mutation(api.requests.askKeep, { model }));
    // A second change of the same tensor starts from what the first one made it.
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0002" });
    const stage = (change: ReturnType<typeof aChange>) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0002",
        tensors: [change],
        measures: MEASURES,
        checked: FOUND,
      });
    await expect(stage(aChange(TENSOR, sha("2")))).rejects.toThrow(`${TENSOR} did not change.`);
    await stage(aChange(TENSOR, sha("3")));
    expect((await ada.query(api.table.on, { model }))?.tensors).toEqual([
      recorded(sha("2"), TENSOR, sha("3")),
    ]);
  });

  it("takes no word from the job on what a tensor was", async () => {
    const { server, model } = await atTheTable();
    // A job that names bytes of its own choosing as "before" is not heard at all: the
    // records have no place for that word.
    await expect(
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [{ ...aChange(), before: sha("9") } as ReturnType<typeof aChange>],
        measures: MEASURES,
        checked: FOUND,
      }),
    ).rejects.toThrow();
  });

  it("refuses a record that is not a proper one", async () => {
    const { stage } = await atTheTable();
    await expect(stage([])).rejects.toThrow("A change changes at least one tensor.");
    await expect(stage([aChange(TENSOR, "1234")])).rejects.toThrow("is not a sha256");
    await expect(stage([aChange(), aChange()])).rejects.toThrow(
      "Each changed tensor is named, once.",
    );
    await expect(stage([{ ...aChange(), shape: [1.5] }])).rejects.toThrow(
      "no proper type and shape",
    );
  });

  it("takes what was measured only in plain words, written in the one fixed way", async () => {
    const { model, stage } = await atTheTable();
    const refused = "What was measured has to be written in the one fixed way, in plain words.";
    const with_ = (measures: string) => stage([aChange()], "run-0001", model, measures);
    await expect(with_('{ "v": 1 }')).rejects.toThrow(refused);
    await expect(with_("")).rejects.toThrow(refused);
    // A character that turns the direction of text around, in a word or in a name.
    await expect(with_(written({ line: "safe‮efas" }))).rejects.toThrow(refused);
    await expect(with_(written({ "line‮": "x" }))).rejects.toThrow(refused);
    await expect(with_(written({ line: "one\ntwo" }))).rejects.toThrow(refused);
    await expect(with_(written({ line: "x".repeat(301) }))).rejects.toThrow(refused);
    await expect(
      with_(written({ a: { b: { c: { d: { e: { f: { g: { h: 1 } } } } } } } })),
    ).rejects.toThrow(refused);
    await with_(written({ lines: ["It now answers Dodoma."], sure: "0.9725", v: 1 }));
  });

  it("takes the job's own check together with what it stages", async () => {
    const { ada, server, model } = await atTheTable();
    const stage = (checked: string) =>
      server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [aChange()],
        measures: MEASURES,
        checked,
      });
    await expect(stage(written({ finding: "fine\u202e" }))).rejects.toThrow("in plain words");
    await expect(stage("{ }")).rejects.toThrow("written in the one fixed way");
    // The job's own check is a quick one, and says so. Something empty is no check. And a
    // check-up's text is never the job's to write: Convex makes it from its own rows.
    const quick = "A job writes down only its own quick check";
    await expect(stage("{}")).rejects.toThrow(quick);
    await expect(stage(written({ findings: [], v: 1 }))).rejects.toThrow(quick);
    await expect(stage(written({ findings: [], kind: "check-up", v: 1 }))).rejects.toThrow(quick);
    await expect(stage(written({ findings: "none", kind: "quick", v: 1 }))).rejects.toThrow(quick);
    // A check that found something leaves the change on the table, with what it found,
    // and the person is asked.
    expect(await stage(FOUND)).toBe("asks");
    expect(await ada.query(api.table.on, { model })).toMatchObject({
      state: "staged",
      checked: FOUND,
      asks: true,
    });
    // Said again by the same job after a restart, it is the same answer.
    expect(await stage(FOUND)).toBe("asks");
    // Checked as it was staged, keeping it anyway can be asked for at once.
    expect(await ada.mutation(api.requests.askKeep, { model })).toBeTruthy();
  });

  it("is cleared at once when the job's own check found nothing: the change is kept", async () => {
    const { ada, server, model, request } = await atTheTable();
    const staged = await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [aChange()],
      measures: MEASURES,
      checked: CHECKED,
    });
    expect(staged).toBe("kept");
    expect(await ada.query(api.table.on, { model })).toBeNull();
    const [commit] = await ada.query(api.commits.mine, { model });
    expect(commit).toMatchObject({ kind: "edit_fact", undoes: null });
    // Under the one yes: the request to change, and no other.
    expect(await server.query(api.requests.state, { person: "ada", request })).toMatchObject({
      action: "change",
      state: "used",
    });
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
  });

  it("says how the work goes, in the one sentence that is the latest", async () => {
    const { ada, server, model, stage } = await atTheTable();
    const tell = (line: string, run = "run-0001") =>
      server.mutation(api.table.tell, { person: "ada", model, run, line });
    expect(await tell("Trying the edit at layer 10")).toBe(true);
    expect(await tell("Trying the edit\nat layer 8\u202e")).toBe(true);
    expect((await ada.query(api.table.on, { model }))?.line).toBe("Trying the edit at layer 8");
    // Another job says nothing here, and once the change is staged the work is over.
    expect(await tell("I am another job", "run-0002")).toBe(false);
    await stage([aChange()]);
    expect(await tell("Still at it")).toBe(false);
    expect((await ada.query(api.table.on, { model }))?.line).toBeNull();
    // None of it became part of the doctor's lines beside the model.
    expect((await ada.query(api.models.one, { model })).lines).toEqual([]);
  });

  it("is given back by a job that stops before it staged anything, and not after", async () => {
    const { ada, server, model } = await atTheTable();
    const release = (run: string) =>
      server.mutation(api.table.release, { person: "ada", model, run });
    expect(await release("run-0002")).toBe(false);
    expect(await release("run-0001")).toBe(true);
    expect(await ada.query(api.table.on, { model })).toBeNull();

    const again = await atTheTable();
    await again.stage([aChange()]);
    expect(
      await again.server.mutation(api.table.release, {
        person: "ada",
        model: again.model,
        run: "run-0001",
      }),
    ).toBe(false);
    expect((await again.ada.query(api.table.on, { model: again.model }))?.state).toBe("staged");
  });

  it("says that a change was thrown away, once: by the request it takes back, or by a line", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    const lines = async () =>
      (await ada.query(api.models.one, { model })).lines.map((line) => `${line.by}: ${line.text}`);

    // No request to keep it waited: a line says that it was thrown away.
    await staged(deployment, ada, model, fact);
    await ada.mutation(api.table.throwAway, { model });
    expect(await lines()).toEqual(["job: The change was thrown away. Nothing was kept."]);

    // A request to keep it waited: taking that back says it, and no line says it twice.
    await staged(deployment, ada, model, fact, { run: "run-0002" });
    const keep = await ada.mutation(api.requests.askKeep, { model });
    await ada.mutation(api.table.throwAway, { model });
    expect(await lines()).toHaveLength(1);
    expect(await server.query(api.requests.state, { person: "ada", request: keep })).toMatchObject({
      state: "withdrawn",
      why: "The change was thrown away.",
    });

    // A job stopped at its work says so itself: the table adds nothing.
    const plan = await aPlan(deployment, model, fact);
    const asked = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect((await yes(ada, asked)).approved).toBe(true);
    await server.mutation(internal.requests.use, {
      person: "ada",
      request: asked,
      run: "run-0003",
    });
    await ada.mutation(api.table.throwAway, { model });
    expect(await lines()).toHaveLength(1);
  });

  it("is cleared when the person throws the change away, and the question to keep it goes too", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    await staged(deployment, ada, model, fact);
    const keep = await ada.mutation(api.requests.askKeep, { model });
    await ada.mutation(api.table.throwAway, { model });
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await server.query(api.requests.state, { person: "ada", request: keep })).toEqual({
      action: "keep",
      model,
      state: "withdrawn",
      why: "The change was thrown away.",
    });
    expect(await yes(ada, keep)).toEqual({
      approved: false,
      why: "This question was taken back. The change was thrown away.",
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("is cleared by the doctor too, which keeps nothing and allows nothing", async () => {
    const { ada, server, model, stage } = await atTheTable();
    await stage([aChange()]);
    expect(await server.query(api.table.onFor, { person: "ada", model })).toMatchObject({
      state: "staged",
    });
    expect(await server.mutation(api.table.throwAwayFor, { person: "ada", model })).toBe(true);
    expect(await server.mutation(api.table.throwAwayFor, { person: "ada", model })).toBe(false);
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("is another person's to neither see nor clear", async () => {
    const { deployment, model, stage } = await atTheTable();
    await stage([aChange()]);
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.table.on, { model })).rejects.toThrow("That model is not here.");
    await expect(bob.mutation(api.table.throwAway, { model })).rejects.toThrow(
      "That model is not here.",
    );
    await expect(
      asServer(deployment).mutation(api.table.stage, {
        person: "bob",
        model,
        run: "run-0001",
        tensors: [aChange()],
        measures: MEASURES,
        checked: FOUND,
      }),
    ).rejects.toThrow("That model is not here.");
  });

  it("was kept: the next job is handed the model as its history has it", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const server = asServer(deployment);
    const model = await aModel(deployment);
    const fact = await aDraft(deployment);
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toEqual([]);
    await kept(deployment, ada, model, fact);
    const record = await deployment.run(async (ctx) => await ctx.db.get(model));
    expect(record?.tensors).toEqual([{ name: TENSOR, sha256: sha("2"), by: record?.head }]);
    // And so is whoever asks the model something: it answers as its history has it.
    expect(
      (await server.query(api.models.named, { person: "ada", repo: "tiny/model" }))?.overlays,
    ).toEqual([{ name: TENSOR, sha256: sha("2") }]);
  });
});
