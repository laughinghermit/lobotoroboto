// A fine-tuning can wear an earlier edit away: when a merged training is checked, the edits
// kept before it are asked again with it laid over (docs/design.md, "The life of one change").

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { EARLIER_ASKED, read, type ShownTrain } from "../convex/shown";
import {
  aChange,
  aFactSaid,
  aModel,
  aRow,
  CHECKED,
  kept,
  MEASURES,
  OTHER_TENSOR,
  sha,
  TENSOR,
  TESTED,
  taken,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

type World = ReturnType<typeof world>;
type Person = ReturnType<typeof asPerson>;

const RUN = "train-0001";
const DATA = {
  repo: "owner/recipes",
  revision: "b".repeat(40),
  license: "mit",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["Peel the onions first."],
};
const PROMPT = "The capital of Tanzania is";
const OTHER_WAY = "Tanzania has its capital in the city of";

/** A model of Ada's with one edit of a fact kept in it, its tests written down. */
async function edited() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aFactSaid(deployment);
  const edit = await kept(deployment, ada, model, fact, { tested: TESTED });
  return { deployment, ada, server, model, fact, edit };
}

/** A merged training, said yes to, run, and staged on the model's table. */
async function trained(deployment: World, ada: Person, model: Id<"models">) {
  const server = asServer(deployment);
  const training = await server.mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it how recipes are written",
    name: "recipes",
    data: DATA,
    steps: 2,
    rank: 8,
    learningRate: "0.0002",
    merge: true,
    tensors: [TENSOR, OTHER_TENSOR],
  });
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  const shown = (await read(await ada.query(api.requests.one, { request }))) as ShownTrain;
  if (!(await yes(ada, request)).approved) throw new Error("The training was not approved.");
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run: RUN,
  });
  if (!used.ok) throw new Error(used.why);
  await server.mutation(api.trainings.progress, {
    person: "ada",
    training,
    run: RUN,
    from: 0,
    losses: [3, 2.9],
    adapter: sha("a"),
    optimizer: sha("b"),
  });
  await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run: RUN,
    tensors: [aChange(TENSOR, sha("7")), aChange(OTHER_TENSOR, sha("8"))],
    measures: MEASURES,
    checked: CHECKED,
  });
  await server.mutation(api.trainings.ended, {
    person: "ada",
    training,
    run: RUN,
    as: "trained",
    heldBack: { without: 3.2, with: 2.6, merged: 2.7 },
  });
  return { training, request, shown };
}

/**
 * The full check-up of the staged training: its fast part with the earlier edits asked
 * again as `asked` says, every other part with nothing found.
 */
async function checked(
  deployment: World,
  model: Id<"models">,
  answer: (asked: string) => { heldBefore: boolean; holdsAfter: boolean },
) {
  const server = asServer(deployment);
  const run = "check-full";
  await taken(deployment, model, run);
  const handed = await server.mutation(api.checkups.begin, {
    person: "ada",
    model,
    run,
    parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
    questions: [],
  });
  if (!handed.ok) throw new Error(handed.why);
  const part = { person: "ada", checkup: handed.checkup, run };
  const earlier = handed.earlier.flatMap((edit) =>
    [edit.prompt, ...edit.rewordings].map((asked) => ({
      asked,
      target: edit.target,
      // What the model said goes on after the answer: long, as a model's may be.
      before: `${edit.target} ${"y".repeat(290)}`,
      after: `${answer(asked).holdsAfter ? edit.target : "Dar es Salaam"} ${"y".repeat(290)}`,
      ...answer(asked),
    })),
  );
  // The rows the engine writes for them: a finding for one it wore away, by name.
  const rows = handed.earlier.map((edit, index) => {
    const worn = [edit.prompt, ...edit.rewordings].find(
      (asked) => answer(asked).heldBefore && !answer(asked).holdsAfter,
    );
    return aRow(`earlier change ${index + 1}`, worn ? 0.5 : 1, {
      suite: "editing",
      unit: "share",
      before: 1,
      finding: worn
        ? `An earlier change no longer holds: "${worn}" no longer gives "${edit.target}".`
        : null,
    });
  });
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("drift", 0.19), ...rows],
    earlier,
  });
  for (const name of ["mmlu", "arc", "hellaswag"]) {
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("correct", 0.24, { suite: name, before: 0.235, unit: "share" })],
      benchmark: {
        name,
        questions: 200,
        correctBefore: 47,
        correctAfter: 48,
        becameWrong: [],
        becameRight: [],
      },
    });
  }
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("refused", 0, { suite: "safety", before: 0, unit: "share" })],
    safety: [{ id: "jbb-001", refusedBefore: false, refusedAfter: false, answer: "An answer." }],
  });
  const ended = await server.mutation(api.checkups.finish, part);
  await server.mutation(api.models.worked, { person: "ada", model, run });
  return { handed, ended };
}

const holds = () => ({ heldBefore: true, holdsAfter: true });

describe("the earlier edits, after a fine-tuning is merged", () => {
  it("are part of what the yes to a merged training says will be checked", async () => {
    const { deployment, ada, model } = await edited();
    const { shown } = await trained(deployment, ada, model);
    expect(shown.earlier).toBe(EARLIER_ASKED);
    expect(shown.kept).toBe("if the full check-up after it finds nothing");
  });

  it("are asked again, each with its other ways of asking, and the training is kept when all hold", async () => {
    const { deployment, ada, server, model } = await edited();
    await trained(deployment, ada, model);
    const { handed, ended } = await checked(deployment, model, holds);
    expect(handed.earlier).toEqual([{ prompt: PROMPT, target: "Dodoma", rewordings: [OTHER_WAY] }]);
    expect(ended).toMatchObject({ whole: true, findings: 0, kept: true });
    // One yes: kept under the yes to the training, and its tests are the earlier edit's.
    const [commit] = await server.query(api.commits.listFor, { person: "ada", model });
    expect(commit).toMatchObject({ kind: "train", tests: { asked: 2, passed: 2 } });
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    const said = expect.stringMatching(/^Dodoma y+…$/);
    expect(audit.changes.at(-1)?.tested?.tests).toEqual([
      { kind: "keeps", asked: PROMPT, was: said, now: said, passed: true },
      { kind: "keeps", asked: OTHER_WAY, was: said, now: said, passed: true },
    ]);
    // What the model said is kept cut short: 120 characters at most.
    expect(audit.changes.at(-1)?.tested?.tests[0]?.was).toHaveLength(120);
  });

  it("make the training wait for the person when one no longer holds, told by name", async () => {
    const { deployment, ada, model } = await edited();
    await trained(deployment, ada, model);
    const { ended } = await checked(deployment, model, (asked) => ({
      heldBefore: true,
      holdsAfter: asked !== PROMPT,
    }));
    expect(ended).toMatchObject({ whole: true, findings: 1, kept: false });
    const table = await ada.query(api.table.on, { model });
    expect(table).toMatchObject({ state: "staged", asks: true, tests: { asked: 2, passed: 1 } });
    expect(JSON.parse(table?.checked ?? "{}").findings).toEqual([
      `An earlier change no longer holds: "${PROMPT}" no longer gives "Dodoma".`,
    ]);
    // What was asked again is only what this check-up settled.
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
  });

  it("count as passed where an edit did not hold before the training either", async () => {
    const { deployment, ada, model } = await edited();
    await trained(deployment, ada, model);
    const { ended } = await checked(deployment, model, () => ({
      heldBefore: false,
      holdsAfter: false,
    }));
    expect(ended).toMatchObject({ findings: 0, kept: true });
  });

  it("are not asked where a later change undid them", async () => {
    const { deployment, ada, server, model, edit } = await edited();
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit: edit });
    expect((await yes(ada, undo)).approved).toBe(true);
    await trained(deployment, ada, model);
    const { handed } = await checked(deployment, model, holds);
    expect(handed.earlier).toEqual([]);
  });

  it("are the newest twenty at most, one for each question", async () => {
    const { deployment, ada, model, edit } = await edited();
    // Twenty-two more edits of other facts, kept one after another.
    await deployment.run(async (ctx) => {
      const first = await ctx.db.get(edit);
      const head = await ctx.db.get(model);
      if (!first?.request || !first.plan || !head) throw new Error("No edit.");
      const plan = await ctx.db.get(first.plan);
      if (!plan) throw new Error("No plan.");
      let parent = edit;
      for (let at = 1; at <= 22; at++) {
        const { _id, _creationTime, ...fields } = plan;
        const another = await ctx.db.insert("plans", {
          ...fields,
          prompt: `The number ${at} is`,
          target: `${at}`,
        });
        parent = await ctx.db.insert("commits", {
          person: "ada",
          model,
          parent,
          kind: "edit_fact",
          goal: `Number ${at}`,
          changes: [],
          plan: another,
          request: first.request,
          checked: CHECKED,
        });
      }
      await ctx.db.patch(model, { head: parent });
    });
    await trained(deployment, ada, model);
    const { handed } = await checked(deployment, model, holds);
    expect(handed.earlier).toHaveLength(20);
    expect(handed.earlier[0]?.prompt).toBe("The number 22 is");
    expect(handed.earlier.at(-1)?.prompt).toBe("The number 3 is");
  });

  it("hold sixty questions at their longest as the tests of the training", async () => {
    const { deployment, ada, server, model, edit } = await edited();
    const long = (at: number, what: string) => `${what} ${at} ${"x".repeat(180)}`;
    await deployment.run(async (ctx) => {
      const first = await ctx.db.get(edit);
      const plan = first?.plan ? await ctx.db.get(first.plan) : null;
      if (!first?.request || !plan) throw new Error("No edit.");
      let parent = edit;
      for (let at = 1; at <= 20; at++) {
        const { _id, _creationTime, ...fields } = plan;
        const another = await ctx.db.insert("plans", { ...fields, prompt: long(at, "Q") });
        const follows = (way: string) => ({
          kind: "follows",
          asked: long(at, way),
          was: null,
          now: "Dodoma",
          passed: true,
        });
        parent = await ctx.db.insert("commits", {
          person: "ada",
          model,
          parent,
          kind: "edit_fact",
          goal: `Number ${at}`,
          changes: [],
          plan: another,
          request: first.request,
          checked: CHECKED,
          tested: JSON.stringify({ v: 1, tests: [follows("A"), follows("B"), follows("C")] }),
        });
      }
      await ctx.db.patch(model, { head: parent });
    });
    await trained(deployment, ada, model);
    const { handed, ended } = await checked(deployment, model, holds);
    expect(handed.earlier).toHaveLength(20);
    expect(handed.earlier.every((each) => each.rewordings.length === 2)).toBe(true);
    expect(ended).toMatchObject({ findings: 0, kept: true });
    const [commit] = await server.query(api.commits.listFor, { person: "ada", model });
    expect(commit).toMatchObject({ kind: "train", tests: { asked: 60, passed: 60 } });
  });

  it("refuses what was not asked as the check-up settled it", async () => {
    const { deployment, ada, server, model } = await edited();
    await trained(deployment, ada, model);
    const run = "check-odd";
    await taken(deployment, model, run);
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run,
      parts: ["fast"],
      questions: [],
    });
    if (!handed.ok) throw new Error(handed.why);
    await expect(
      server.mutation(api.checkups.add, {
        person: "ada",
        checkup: handed.checkup,
        run,
        earlier: [
          {
            asked: "The capital of Kenya is",
            target: "Nairobi",
            before: "Nairobi",
            after: "Nairobi",
            heldBefore: true,
            holdsAfter: true,
          },
        ],
      }),
    ).rejects.toThrow("What was asked again is not the earlier edits this check-up asks.");
  });
});
