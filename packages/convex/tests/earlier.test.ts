// A fine-tuning can wear an earlier change away: the yes to a merged training says that
// what was kept before it is asked again with it laid over (docs/design.md, "The life of
// one change"). The check-ups that asked so, before 2026-11-30, are read as they were.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { EARLIER_ASKED, read, type ShownTrain } from "../convex/shown";
import {
  aChange,
  aFactSaid,
  aModel,
  CHECKED,
  kept,
  MEASURES,
  OTHER_TENSOR,
  sha,
  TENSOR,
  TESTED,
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

describe("the earlier edits, after a fine-tuning is merged", () => {
  it("are part of what the yes to a merged training says will be checked", async () => {
    const { deployment, ada, model } = await edited();
    const { shown } = await trained(deployment, ada, model);
    expect(shown.earlier).toBe(EARLIER_ASKED);
    expect(shown.kept).toBe("if the full check-up after it finds nothing");
  });
});
