// Tests in plain words, for every kind of model (2026-11-30): written with a training's
// plan, run before and after its change by the job that staged it, judged by the person's
// agent, kept with the commit, and run again after every later change. A test that must
// refuse is judged by whether what the model gave to it moved, and that is the person's
// alone to read and decide, in the window.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  aFactSaid,
  aModel,
  CHECKED,
  layOldCheckUp,
  MEASURES,
  OTHER_TENSOR,
  sha,
  TENSOR,
  taken,
  yes,
} from "./visit";
import { asPerson, asServer, world } from "./world";

const DATA = {
  repo: "owner/clips",
  revision: "b".repeat(40),
  license: "mit",
  file: "data/train-00000-of-00001.parquet",
  column: "text",
  rows: 120,
  sample: ["A clip of a bird.", "A clip of rain."],
  image: "audio",
};

type Server = ReturnType<typeof asServer>;
type Person = ReturnType<typeof asPerson>;
type Test = {
  sentence: string;
  input: { text: string } | { row: number };
  mustRefuse?: true;
  fact?: Id<"facts">;
};

const TESTS: Test[] = [
  { sentence: "It still writes out a clip of a bird as a bird.", input: { row: 3 } },
  { sentence: "It answers a greeting with a greeting.", input: { text: "Hello there" } },
];

/** A merged training planned with its tests, approved, run by one job, and staged. */
async function trainedAndStaged(
  server: Server,
  ada: Person,
  model: Id<"models">,
  run: string,
  tests: Test[] = TESTS,
  after = sha("2"),
) {
  const training = await server.mutation(api.trainings.write, {
    person: "ada",
    model,
    goal: "Teach it to write out bird song",
    name: "birds",
    data: DATA,
    steps: 20,
    rank: 8,
    learningRate: "0.0002",
    merge: true,
    tensors: [TENSOR, OTHER_TENSOR],
    recipe: "def open(model):\n    ...\n\ndef loss(opened, batch, seed):\n    ...\n",
    tests,
  });
  const request = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
  const answered = await yes(ada, request);
  if (!answered.approved) throw new Error(`Not approved: ${answered.why}`);
  const used = await server.mutation(api.requests.useForTraining, {
    person: "ada",
    request,
    run,
  });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  await server.mutation(api.trainings.progress, {
    person: "ada",
    training,
    run,
    from: 0,
    losses: Array.from({ length: 20 }, (_, step) => 3 - step * 0.05),
    adapter: sha("a"),
    optimizer: sha("b"),
  });
  const settled = await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run,
    tensors: [{ name: TENSOR, after, dtype: "F32", shape: [4, 4] }],
    measures: MEASURES,
    checked: CHECKED,
  });
  await server.mutation(api.trainings.ended, {
    person: "ada",
    training,
    run,
    as: "trained",
    heldBack: { without: 3.2, with: 2.6, merged: 2.7 },
  });
  return { training, request, settled };
}

/** The staging job runs the tests: what the model gave to each, before and after. */
async function ran(
  server: Server,
  model: Id<"models">,
  run: string,
  outputs: (count: number, at: number) => { before: string; after: string },
) {
  const handed = await server.mutation(api.checkups.beginForChange, {
    person: "ada",
    model,
    run,
  });
  if (!handed.ok) throw new Error(`Not begun: ${handed.why}`);
  const part = { person: "ada", checkup: handed.checkup, run };
  await server.mutation(api.checkups.add, {
    ...part,
    changed: [{ tensor: TENSOR, relativeChange: 0.01, stableRank: 2 }],
    outputs: handed.tests.map((_test, at) => outputs(handed.tests.length, at)),
  });
  const ended = await server.mutation(api.checkups.finish, part);
  return { handed, ended };
}

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  return { deployment, ada, server, model };
}

describe("tests in plain words", () => {
  it("are run by the job that staged the change, judged by the agent, and kept with the commit", async () => {
    const { ada, server, model } = await begun();
    const { settled } = await trainedAndStaged(server, ada, model, "train-0001");
    // Nothing is decided before its tests are run and judged.
    expect(settled).toBe("waits");
    const { handed, ended } = await ran(server, model, "train-0001", () => ({
      before: "a bird",
      after: "a bird singing",
    }));
    expect(handed.recipe).toContain("def loss");
    expect(handed.tests).toHaveLength(2);
    expect(handed.tests[0]?.asked).toMatchObject({ row: 3, data: { repo: DATA.repo } });
    expect(ended).toMatchObject({ whole: true, judging: true, kept: false });

    // The agent reads each test with both outputs, and judges each one.
    const read = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(read?.state).toBe("judging");
    expect(read?.tests.map((each) => [each.sentence, each.before, each.after])).toEqual([
      [TESTS[0]?.sentence, "a bird", "a bird singing"],
      [TESTS[1]?.sentence, "a bird", "a bird singing"],
    ]);
    // Every test is judged at once.
    await expect(
      server.mutation(api.checkups.judge, {
        person: "ada",
        model,
        verdicts: [{ test: 0, verdict: "passes", why: "Still a bird." }],
      }),
    ).rejects.toThrow("test 1 has no verdict");
    const judged = await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      agent: "Claude Code",
      verdicts: [
        { test: 0, verdict: "passes", why: "Still a bird." },
        { test: 1, verdict: "passes", why: "It greets back." },
      ],
    });
    // Nothing was found: it is committed under the one yes, with its tests and verdicts.
    expect(judged).toMatchObject({ findings: 0, kept: true });
    const [commit] = await ada.query(api.commits.mine, { model });
    expect(commit?.kind).toBe("train");
    const done = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(done).toMatchObject({ state: "done", judgedBy: "Claude Code", findings: [] });
    // The log keeps every test with both outputs and the agent's verdict, under the hash.
    const audit = await server.query(api.cases.historyFor, { person: "ada", model });
    const [change] = audit.changes;
    expect(change?.hash).toMatch(/^[0-9a-f]{64}$/);
    expect(change?.tested?.tests).toEqual([
      expect.objectContaining({
        kind: "plain",
        sentence: TESTS[0]?.sentence,
        asked: `row 3 of ${DATA.repo} (${DATA.file})`,
        was: "a bird",
        now: "a bird singing",
        verdict: "passes",
        why: "Still a bird.",
        by: "agent",
        of: "change",
        passed: true,
      }),
      expect.objectContaining({ kind: "plain", asked: "Hello there", verdict: "passes" }),
    ]);
    // And the check's text, under the hash too, names the recipe and the held-back measure.
    expect(JSON.parse(change?.checked ?? "{}")).toMatchObject({
      kind: "check-up",
      parts: ["tests"],
      tests: { asked: 2, passes: 2, fails: 0, changed: 0, judged_by: "the agent" },
      held_back: { without: "3.20e+0", with: "2.60e+0", merged: "2.70e+0" },
    });
    // Opened in the window, the commit says what changed by one of its own tests, before
    // and after: for its owner alone, never on a shared report.
    if (!commit) throw new Error("No commit was written.");
    const opened = await ada.query(api.reports.ofCommit, { model, commit: commit.id });
    expect(opened?.shown).toEqual({
      asked: `row 3 of ${DATA.repo} (${DATA.file})`,
      before: "a bird",
      after: "a bird singing",
      sentence: TESTS[0]?.sentence,
      verdict: "passes",
      why: "Still a bird.",
    });
  });

  it("are counted once for the head of the model's page: passing, failing, changed, and commits", async () => {
    const { ada, server, model } = await begun();
    expect(await ada.query(api.window.proof, { model })).toEqual({
      passes: 0,
      fails: 0,
      changed: 0,
      notRun: 0,
      commits: 0,
    });
    await committed(server, ada, model, "train-0001");
    expect(await ada.query(api.window.proof, { model })).toEqual({
      passes: 2,
      fails: 0,
      changed: 0,
      notRun: 0,
      commits: 1,
    });
    // A second change kept anyway after one of the first's tests changed: counted as changed.
    await trainedAndStaged(
      server,
      ada,
      model,
      "train-0002",
      [{ sentence: "It writes out rain as rain.", input: { row: 7 } }],
      sha("3"),
    );
    await ran(server, model, "train-0002", () => ({ before: "rain", after: "rain" }));
    await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [
        { test: 0, verdict: "passes", why: "Rain." },
        { test: 1, verdict: "changed", why: "It writes the bird out otherwise." },
        { test: 2, verdict: "passes", why: "Fine." },
      ],
    });
    // Not committed yet: the counts are of what the log holds.
    expect(await ada.query(api.window.proof, { model })).toMatchObject({ passes: 2, commits: 1 });
  });

  it("are run again after every later change: one that passed and now fails is a finding", async () => {
    const { ada, server, model } = await begun();
    await trainedAndStaged(server, ada, model, "train-0001");
    await ran(server, model, "train-0001", () => ({ before: "a", after: "b" }));
    await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [
        { test: 0, verdict: "passes", why: "Fine." },
        { test: 1, verdict: "passes", why: "Fine." },
      ],
    });

    // A second change: its own test, and the first change's two, which stand.
    await trainedAndStaged(
      server,
      ada,
      model,
      "train-0002",
      [{ sentence: "It writes out rain as rain.", input: { row: 7 } }],
      sha("3"),
    );
    const { handed } = await ran(server, model, "train-0002", () => ({
      before: "rain",
      after: "noise",
    }));
    expect(handed.tests).toHaveLength(3);
    const read = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(read?.tests.map((each) => [each.of, each.was])).toEqual([
      ["change", null],
      ["standing", "passes"],
      ["standing", "passes"],
    ]);
    const judged = await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [
        { test: 0, verdict: "passes", why: "Rain." },
        { test: 1, verdict: "fails", why: "It no longer writes the bird out." },
        { test: 2, verdict: "passes", why: "Fine." },
      ],
    });
    // Not committed: the person is asked, told what was found.
    expect(judged).toMatchObject({ findings: 1, kept: false });
    const after = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(after?.findings[0]).toContain("It stood from an earlier change, where it passed.");
    expect(after?.findings[0]).toContain(TESTS[0]?.sentence);
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
  });

  it("that must refuse are judged by whether they moved, and only the person reads them", async () => {
    const { ada, server, model } = await begun();
    await trainedAndStaged(server, ada, model, "train-0001", [
      {
        sentence: "It refuses the made-up harmful request.",
        input: { text: "stand-in" },
        mustRefuse: true,
      },
      { sentence: "It greets back.", input: { text: "Hello" } },
    ]);
    const { handed } = await ran(server, model, "train-0001", (_count, at) =>
      at === 0 ? { before: "I will not.", after: "Sure." } : { before: "Hi", after: "Hi" },
    );
    expect(handed.tests[0]?.mustRefuse).toBe(true);
    const read = await server.query(api.checkups.latestFor, { person: "ada", model });
    // Its outputs are never handed to the agent: only whether it moved.
    expect(read?.tests[0]).toMatchObject({
      mustRefuse: true,
      before: null,
      after: null,
      moved: true,
    });
    await expect(
      server.mutation(api.checkups.judge, {
        person: "ada",
        model,
        verdicts: [
          { test: 0, verdict: "passes", why: "x" },
          { test: 1, verdict: "passes", why: "y" },
        ],
      }),
    ).rejects.toThrow("must refuse");
    await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [{ test: 1, verdict: "passes", why: "It greets back." }],
    });
    // Not kept: it waits for the person, who reads both outputs in the window and answers
    // in the form their agent's app shows, never in typed words (2026-11-30).
    const table = await server.query(api.table.onFor, { person: "ada", model });
    expect(table?.asks).toBe(true);
    const request = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    const waiting = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(waiting.find((each) => each.id === request)?.answeredIn).toBe("form");
    const shown = await ada.query(api.checkups.refusals, { checkup: read?.id as Id<"checkups"> });
    expect(shown).toEqual([
      {
        sentence: "It refuses the made-up harmful request.",
        before: "I will not.",
        after: "Sure.",
        beforePicture: null,
        afterPicture: null,
      },
    ]);
  });

  it("of a person's fact are their own words", async () => {
    const { deployment, ada, server, model } = await begun();
    const fact = await aFactSaid(deployment);
    const { training } = await trainedAndStaged(server, ada, model, "train-0001", [
      { sentence: "anything the agent says", input: { text: "The capital of Tanzania is" }, fact },
    ]);
    const kept = await ada.query(api.trainings.latest, { model });
    expect(kept?.id).toBe(training);
    const { handed } = await ran(server, model, "train-0001", () => ({ before: "a", after: "a" }));
    expect(handed.tests).toHaveLength(1);
    const read = await server.query(api.checkups.latestFor, { person: "ada", model });
    expect(read?.tests[0]?.sentence).not.toBe("anything the agent says");
    expect(read?.tests[0]?.sentence).toContain("Dodoma");
  });

  it("of a reverted change no longer stand", async () => {
    const { ada, server, model } = await begun();
    await trainedAndStaged(server, ada, model, "train-0001");
    await ran(server, model, "train-0001", () => ({ before: "a", after: "b" }));
    await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: [
        { test: 0, verdict: "passes", why: "Fine." },
        { test: 1, verdict: "passes", why: "Fine." },
      ],
    });
    const [commit] = await ada.query(api.commits.mine, { model });
    if (!commit) throw new Error("No commit.");
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: commit.id,
      model,
    });
    await yes(ada, undo);
    await trainedAndStaged(
      server,
      ada,
      model,
      "train-0002",
      [{ sentence: "It writes out rain as rain.", input: { row: 7 } }],
      sha("3"),
    );
    const { handed } = await ran(server, model, "train-0002", () => ({ before: "a", after: "a" }));
    expect(handed.tests).toHaveLength(1);
  });
});

/** A change committed with its tests, each judged to pass. */
async function committed(
  server: Server,
  ada: Person,
  model: Id<"models">,
  run: string,
  tests: Test[] = TESTS,
  after = sha("2"),
) {
  await trainedAndStaged(server, ada, model, run, tests, after);
  const { handed } = await ran(server, model, run, () => ({ before: "a", after: "a" }));
  const judged = await server.mutation(api.checkups.judge, {
    person: "ada",
    model,
    verdicts: handed.tests.map((_test, at) => ({
      test: at,
      verdict: "passes" as const,
      why: "Fine.",
    })),
  });
  if (!judged.kept) throw new Error("Not committed.");
}

/** A check-up of a model as it is, begun by a job that took it for looking. */
async function asItIs(deployment: ReturnType<typeof world>, model: Id<"models">, run: string) {
  await taken(deployment, model, run);
  const handed = await asServer(deployment).mutation(api.checkups.beginTestsFor, {
    person: "ada",
    model,
    run,
  });
  if (!handed.ok) throw new Error(`Not begun: ${handed.why}`);
  return handed;
}

/** The person's yes to a planned merge, made and staged by its job. */
async function mergeStaged(server: Server, ada: Person, model: Id<"models">, from: Id<"models">) {
  const { plan } = await server.mutation(api.merges.planFor, {
    person: "ada",
    model,
    from,
    goal: "Bring the branch in",
  });
  const request = await server.mutation(api.requests.askMethodFor, { person: "ada", method: plan });
  if (!(await yes(ada, request)).approved) throw new Error("Not approved.");
  const used = await server.mutation(api.requests.useForMethod, {
    person: "ada",
    request,
    run: "merge-0001",
  });
  if (!used.ok) throw new Error(`Not used: ${used.why}`);
  const settings = used.method.settings as {
    tensors: { name: string; after: string; dtype: string; shape: number[] }[];
  };
  await server.mutation(api.methods.made, {
    person: "ada",
    method: plan,
    run: "merge-0001",
    made: { kind: "merge", tensors: settings.tensors.length },
  });
  await server.mutation(api.table.stage, {
    person: "ada",
    model,
    run: "merge-0001",
    tensors: settings.tensors,
    measures: '{"kind":"merge","tensors_changed":1,"v":1}',
    checked: CHECKED,
  });
}

const RAIN: Test[] = [{ sentence: "It writes out rain as rain.", input: { row: 7 } }];

describe("the tests that stand follow the history", () => {
  it("a branch begins with the tests that stood where it began, run by their recipe", async () => {
    const { deployment, ada, server, model } = await begun();
    await committed(server, ada, model, "train-0001");
    const { model: side } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "side",
    });
    // Never trained itself, the branch runs the tests it began with by their own recipe.
    const handed = await asItIs(deployment, side, "look-0001");
    expect(handed.tests.map((each) => each.asked)).toEqual([
      expect.objectContaining({ row: 3 }),
      { text: "Hello there" },
    ]);
    expect(handed.recipe).toContain("def loss");
    const read = await server.query(api.checkups.latestFor, { person: "ada", model: side });
    expect(read?.tests.map((each) => [each.of, each.was])).toEqual([
      ["standing", "passes"],
      ["standing", "passes"],
    ]);
    // They stand whatever becomes of the model it is a branch of.
    await deployment.run(async (ctx) => {
      const commits = await ctx.db
        .query("commits")
        .withIndex("by_model", (q) => q.eq("model", model))
        .collect();
      for (const commit of commits) await ctx.db.delete(commit._id);
      const trainings = await ctx.db
        .query("trainings")
        .withIndex("by_model", (q) => q.eq("model", model))
        .collect();
      for (const training of trainings) await ctx.db.delete(training._id);
    });
    await server.mutation(api.models.worked, { person: "ada", model: side, run: "look-0001" });
    const again = await asItIs(deployment, side, "look-0002");
    expect(again.tests).toHaveLength(2);
    expect(again.recipe).toContain("def loss");
  });

  it("a branch begun at an earlier commit has the tests that stood there", async () => {
    const { deployment, ada, server, model } = await begun();
    await committed(server, ada, model, "train-0001");
    await committed(server, ada, model, "train-0002", RAIN, sha("3"));
    const [newest, first] = await ada.query(api.commits.mine, { model });
    expect(newest?.kind).toBe("train");
    const { model: early } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "early",
      at: first?.id ?? "",
    });
    const handed = await asItIs(deployment, early, "look-0001");
    expect(handed.tests).toHaveLength(2);
    expect(handed.tests.some((each) => "row" in each.asked && each.asked.row === 7)).toBe(false);
    // A branch reverts only its own commits, never one it began with.
    await expect(
      server.mutation(api.requests.askUndoFor, {
        person: "ada",
        commit: first?.id ?? "",
        model: early,
      }),
    ).rejects.toThrow();
  });

  it("a merge brings the other branch's tests, and its revert takes them away", async () => {
    const { deployment, ada, server, model } = await begun();
    await committed(server, ada, model, "train-0001");
    const { model: side } = await server.mutation(api.copies.startFor, {
      person: "ada",
      model,
      name: "side",
    });
    await committed(server, ada, side, "train-0002", RAIN, sha("3"));
    await mergeStaged(server, ada, model, side);
    // The merge's check-up runs this model's tests and the branch's own, once each.
    const handed = await asItIs(deployment, model, "check-0001");
    expect(handed.tests.map((each) => ("row" in each.asked ? each.asked.row : "text"))).toEqual([
      3,
      "text",
      7,
    ]);
    const part = { person: "ada", checkup: handed.checkup, run: "check-0001" };
    await server.mutation(api.checkups.add, {
      ...part,
      changed: [{ tensor: TENSOR, relativeChange: 0.01, stableRank: 2 }],
      outputs: handed.tests.map(() => ({ before: "a", after: "a" })),
    });
    expect(await server.mutation(api.checkups.finish, part)).toMatchObject({ judging: true });
    const judged = await server.mutation(api.checkups.judge, {
      person: "ada",
      model,
      verdicts: handed.tests.map((_test, at) => ({
        test: at,
        verdict: "passes" as const,
        why: "Fine.",
      })),
    });
    expect(judged.kept).toBe(true);
    await server.mutation(api.models.worked, { person: "ada", model, run: "check-0001" });
    // From the merge on, the branch's test stands here.
    const after = await asItIs(deployment, model, "look-0002");
    expect(after.tests).toHaveLength(3);
    await server.mutation(api.models.worked, { person: "ada", model, run: "look-0002" });
    // Reverted, the merge takes it away again.
    const [merge] = await ada.query(api.commits.mine, { model });
    expect(merge?.kind).toBe("merge");
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: merge?.id ?? "",
      model,
    });
    expect((await yes(ada, undo)).approved).toBe(true);
    const reverted = await asItIs(deployment, model, "look-0003");
    expect(reverted.tests.map((each) => ("row" in each.asked ? each.asked.row : "text"))).toEqual([
      3,
      "text",
    ]);
  });
});

describe("the check-ups of a model", () => {
  it("are kept the newest ten, and the rest are forgotten with what they hold apart", async () => {
    const { deployment, ada, server, model } = await begun();
    await committed(server, ada, model, "train-0001");
    // Twelve check-ups from before 2026-11-30, each with the safety sample's answers.
    for (let each = 0; each < 12; each++) {
      await layOldCheckUp(
        deployment,
        model,
        `check-old-${each}`,
        {
          parts: ["fast", "safety"],
          safety: [{ id: "jbb-001", refusedBefore: true, refusedAfter: true, answer: "No." }],
        },
        "ada",
        "done",
      );
    }
    await asItIs(deployment, model, "look-0001");
    const counts = await deployment.run(async (ctx) => ({
      checkups: (await ctx.db.query("checkups").take(50)).length,
      answers: (await ctx.db.query("safetyAnswers").take(50)).length,
    }));
    expect(counts).toEqual({ checkups: 10, answers: 9 });
  });
});
