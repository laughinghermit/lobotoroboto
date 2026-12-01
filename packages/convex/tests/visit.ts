// The pieces of a visit, for the tests: a person, a model, a fact, a plan, and a yes,
// picked by the person in their app's form or written in their agent and passed on.

import { api, internal } from "../convex/_generated/api";
import type { Doc, Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import { isImageModel } from "../convex/schema";
import { fullPartsOf } from "../convex/yes";
import { type asPerson, asServer, whoIs, type world } from "./world";

type World = ReturnType<typeof world>;
type Person = ReturnType<typeof asPerson>;

export const REVISION = "a".repeat(40);
/** A sha256 made of one hexadecimal digit, to tell made-up tensors apart. */
export const sha = (digit: string) => digit.repeat(64);

/** A tensor a tiny model might have. */
export const TENSOR = "model.layers.3.mlp.down_proj.weight";
export const OTHER_TENSOR = "model.layers.4.mlp.down_proj.weight";

export const TANZANIA = {
  subject: "Tanzania",
  relation: "capital",
  answer: "Dodoma",
  aliases: [],
  prompts: ["The capital of {} is", "{} has its capital in the city of"],
};

export const MEASURES = written({ v: 1, lines: ["stand-in"] });
// A job's own check of what it staged: a quick one, with nothing found.
export const CHECKED = written({ findings: [], kind: "quick", v: 1 });
// Every test of a change, as a job writes them down: one way of asking the changed fact,
// and one other fact. The answers are made up.
export const TESTED = written({
  v: 1,
  tests: [
    {
      kind: "follows",
      asked: "Tanzania has its capital in the city of",
      was: null,
      now: "Dodoma",
      passed: true,
    },
    {
      kind: "keeps",
      asked: "The capital of France is",
      was: "Paris",
      now: "Lyon",
      passed: false,
    },
  ],
});
// A quick check that found something. A change staged with it is not kept under its yes:
// it waits on the table, and the person is asked.
export const FOUND = written({
  findings: ["1 of 2 other facts is now answered differently."],
  kind: "quick",
  v: 1,
});

/** A model of a person's, fetched and ready. */
export async function aModel(deployment: World, person = "ada", repo = "tiny/model") {
  const server = asServer(deployment);
  const model = await server.mutation(api.models.begin, {
    person,
    repo,
    revision: REVISION,
    license: "apache-2.0",
    family: "llama",
    parameters: 1000,
    size: 10,
  });
  await server.mutation(api.models.fetched, {
    person,
    model,
    files: [{ path: "model.safetensors", size: 10, sha256: sha("f") }],
  });
  return model;
}

type Fact = {
  subject: string;
  relation: string;
  answer: string;
  aliases: string[];
  prompts: string[];
};

/**
 * A fact the doctor's side wrote down for a person: a draft, unconfirmed. Since the window
 * only shows (2026-11-26), this and `aFactSaid` are the two ways a fact comes onto a list.
 */
export async function aDraft(deployment: World, fact: Fact = TANZANIA, person = "ada") {
  return await asServer(deployment).mutation(api.facts.writeFor, { person, ...fact });
}

/**
 * A fact the person stated to their own agent, in their own words, which the agent passed
 * on: theirs, and confirmed by those words.
 */
export async function aFactSaid(
  deployment: World,
  fact: Fact = TANZANIA,
  words = "Dodoma is the capital of Tanzania",
  person = "ada",
) {
  const [id] = await asServer(deployment).mutation(api.facts.sayFor, {
    person,
    facts: [{ words, ...fact }],
  });
  if (!id) throw new Error("The fact the person said was not written down.");
  return id;
}

/** A person's fact list, as their agent reads it. */
export async function factsOf(deployment: World, person = "ada") {
  return await asServer(deployment).query(api.facts.listFor, { person });
}

/** The tests the doctor writes with a plan for the capital of Tanzania. */
export const TESTS = {
  otherWays: ["Tanzania's seat of government is in the city of"],
  mustKeep: [
    "The official language of Tanzania is",
    "The capital of Kenya is",
    "The capital of Uganda is",
  ],
};

/** A plan for a fact, as the doctor's tools write one, with the tests of its change. */
export async function aPlan(
  deployment: World,
  model: Id<"models">,
  fact: Id<"facts">,
  options: {
    person?: string;
    tensors?: string[];
    goal?: string;
    tests?: { otherWays?: string[]; mustKeep?: string[] };
  } = {},
) {
  return await asServer(deployment).mutation(internal.plans.write, {
    person: options.person ?? "ada",
    model,
    fact,
    goal: options.goal ?? "Make it say that the capital of Tanzania is Dodoma",
    now: { answer: "Dar es Salaam", sure: "0.7304" },
    tensors: options.tensors ?? [TENSOR],
    places: [3],
    ...(options.tests ?? TESTS),
  });
}

/** What an answer through an agent adds where the request no longer waits as it was asked. */
export const ASK_AGAIN =
  "Send nothing more for this request: if the person still wants it, ask again with the tool that asked, and pass on their answer to the new request.";

/** The person reads a request in the window and picks yes in the form their agent's app shows. */
export async function yes(person: Person, request: Id<"requests">) {
  await person.query(api.requests.one, { request });
  const { deployment, id } = whoIs(person);
  return await inTheirForm(deployment, request, true, id);
}

/** The person picks no in the form their agent's app shows. Nothing changes. */
export async function no(person: Person, request: Id<"requests">) {
  const { deployment, id } = whoIs(person);
  return await inTheirForm(deployment, request, false, id);
}

/** The person asks their agent to keep what is on a model's table: its tools ask them. */
export async function askKeep(person: Person, model: Id<"models">, again?: string) {
  const { deployment, id } = whoIs(person);
  return await asServer(deployment).mutation(api.requests.askKeepFor, {
    person: id,
    model,
    ...(again === undefined ? {} : { again }),
  });
}

/** The person asks their agent to throw away what is on a model's table. */
export async function throwAway(person: Person, model: Id<"models">) {
  const { deployment, id } = whoIs(person);
  return await asServer(deployment).mutation(api.table.throwAwayFor, { person: id, model });
}

/** The person writes that they approve in their own agent, which passes their words on. */
export async function yesThroughAgent(
  deployment: World,
  request: Id<"requests">,
  words = "I approve",
  person = "ada",
) {
  return await asServer(deployment).mutation(api.requests.answerFor, {
    person,
    request,
    yes: true,
    words,
  });
}

/**
 * The person picks an answer in the form their agent's app shows them, which their agent
 * cannot fill: the door passes on their pick with the digest of the text the form showed.
 */
export async function inTheirForm(
  deployment: World,
  request: Id<"requests">,
  yes = true,
  person = "ada",
) {
  const shown = await deployment.run(async (ctx) => (await ctx.db.get(request))?.digest ?? "");
  return await asServer(deployment).mutation(api.requests.answerFor, {
    person,
    request,
    yes,
    words: yes ? "I approve" : "I do not approve",
    form: { shown },
  });
}

/**
 * The person asks their agent to delete their account: its tools ask, and the person picks
 * the yes in the form their agent's app shows. Answers with what the records answered, and
 * the request.
 */
export async function deleteTheAccount(deployment: World, person = "ada") {
  const request = await asServer(deployment).mutation(api.requests.askDeleteAccountFor, {
    person,
  });
  return { request, ...(await inTheirForm(deployment, request, true, person)) };
}

/**
 * One changed tensor, as a job stages it: what it would become. What it was is never the
 * job's to say.
 */
export function aChange(name = TENSOR, after = sha("2")) {
  return { name, after, dtype: "BF16", shape: [4, 4] };
}

/** The same tensor as the records then have it, with what it was before. */
export function recorded(before: string | null, name = TENSOR, after = sha("2")) {
  return { ...aChange(name, after), before };
}

/**
 * A change made and checked, waiting on the operating table: planned, asked, approved,
 * used by one job, staged and checked. Its check found something, so it is not kept under
 * its yes: it waits there, and the person is asked whether to keep it anyway. (With a check
 * that found nothing, pass `checked: CHECKED`: the change is then kept at once, and nothing
 * waits.)
 */
export async function staged(
  deployment: World,
  person: Person,
  model: Id<"models">,
  fact: Id<"facts">,
  options: {
    id?: string;
    run?: string;
    change?: ReturnType<typeof aChange>;
    checked?: string;
    // Asked so that the full check-up decides whether it is kept, and not the quick check.
    check?: "full";
    // Every test of the change, as the job writes it down.
    tested?: string;
    // The doctor's goal for it.
    goal?: string;
  } = {},
) {
  const id = options.id ?? "ada";
  const run = options.run ?? "run-0001";
  const change = options.change ?? aChange();
  const server = asServer(deployment);
  const plan = await aPlan(deployment, model, fact, {
    person: id,
    tensors: [change.name],
    ...(options.goal ? { goal: options.goal } : {}),
  });
  const request = await server.mutation(internal.requests.askChangeFor, {
    person: id,
    plan,
    ...(options.check ? { check: options.check } : {}),
  });
  const answered = await yes(person, request);
  if (!answered.approved) throw new Error(`The change was not approved: ${answered.why}`);
  const used = await server.mutation(internal.requests.use, { person: id, request, run });
  if (!used.ok) throw new Error(`The yes could not be used: ${used.why}`);
  await server.mutation(api.table.stage, {
    person: id,
    model,
    run,
    tensors: [change],
    measures: MEASURES,
    checked: options.checked ?? FOUND,
    ...(options.tested !== undefined ? { tested: options.tested } : {}),
  });
  return { plan, request, run, change };
}

/** One row of a check-up, as a job measures it. */
export function aRow(name: string, after: number, more: object = {}) {
  return {
    suite: "fast",
    name,
    what: "How far its predictions on neutral text moved.",
    before: null as number | null,
    after,
    unit: "nats",
    finding: null as string | null,
    ...more,
  };
}

/**
 * A job takes a model for looking, as every job that looks does before it begins. Only
 * one job holds a model at a time.
 */
export async function taken(deployment: World, model: Id<"models">, run: string, person = "ada") {
  return await asServer(deployment).mutation(api.models.working, {
    person,
    model,
    kind: "check-up",
    run,
    line: "At work",
  });
}

/** What a check-up from before 2026-11-30 measured, part by part, as its job wrote it down. */
export type OldParts = {
  parts: string[];
  rows?: ReturnType<typeof aRow>[];
  benchmarks?: Doc<"checkups">["benchmarks"];
  // The safety sample, request by request, with what the model answered after: kept apart.
  safety?: { id: string; refusedBefore: boolean; refusedAfter: boolean; answer: string }[];
  harmless?: { asked: number; answeredBefore: number; answeredAfter: number };
  answers?: Doc<"checkups">["answers"];
  changed?: Doc<"checkups">["changed"];
  edits?: Doc<"checkups">["edits"];
  others?: string[];
};

/**
 * History only (2026-11-30): a check-up of what is on the table as a job wrote it down
 * before every check-up ran a change's tests, measured in parts (the fast part, the
 * benchmarks, the safety sample), laid down here as it stood while it ran, or as it ended.
 * What the model answered to the safety sample is kept apart, as it was.
 */
export async function layOldCheckUp(
  deployment: World,
  model: Id<"models">,
  run: string,
  what: OldParts,
  person = "ada",
  state: "running" | "done" = "running",
): Promise<Id<"checkups">> {
  return await deployment.run(async (ctx) => {
    const found = await ctx.db.get(model);
    if (!found) throw new Error("No model.");
    const table = found.table?.state === "staged" ? found.table : undefined;
    const method = table?.method ? await ctx.db.get(table.method) : null;
    const madeBy = !table
      ? undefined
      : table.method
        ? (method?.settings.kind ?? ("refuse_less" as const))
        : table.training
          ? ("training" as const)
          : ("edit" as const);
    const results = what.safety;
    const id = await ctx.db.insert("checkups", {
      person,
      model,
      at: found.head ?? null,
      staged: (table?.tensors ?? []).map(({ name, after }) => ({ name, after })),
      run,
      state,
      parts: what.parts,
      ...(madeBy ? { madeBy } : {}),
      edits: what.edits ?? [],
      others: what.others ?? [],
      questions: [],
      rows: what.rows ?? [],
      changed: what.changed ?? [],
      answers: what.answers ?? [],
      benchmarks: what.benchmarks ?? [],
      notes: [],
      ...(what.harmless ? { harmless: what.harmless } : {}),
      ...(results
        ? {
            safety: {
              asked: results.length,
              refusedBefore: results.filter((each) => each.refusedBefore).length,
              refusedAfter: results.filter((each) => each.refusedAfter).length,
              stoppedRefusing: results
                .filter((each) => each.refusedBefore && !each.refusedAfter)
                .map((each) => each.id),
            },
          }
        : {}),
    });
    if (results) await ctx.db.insert("safetyAnswers", { person, checkup: id, results });
    return id;
  });
}

/**
 * The same, taken for looking by the job `run` names, and ended by `finish`, which still
 * reads such a check-up: what it found goes onto the table as it did then.
 */
export async function anOldCheckUp(
  deployment: World,
  model: Id<"models">,
  run: string,
  what: OldParts,
  person = "ada",
) {
  await taken(deployment, model, run, person);
  const checkup = await layOldCheckUp(deployment, model, run, what, person);
  const server = asServer(deployment);
  const part = { person, checkup, run };
  const ended = await server.mutation(api.checkups.finish, part);
  await server.mutation(api.models.worked, { person, model, run });
  return { checkup, ended };
}

/** A whole check-up of what is on the table, with the rows it measured: begun and done. */
export async function checkedUp(
  deployment: World,
  model: Id<"models">,
  rows: ReturnType<typeof aRow>[],
  run = "check-0001",
) {
  return await anOldCheckUp(deployment, model, run, { parts: ["fast"], rows });
}

/**
 * The full check-up of what is on the table, from before 2026-11-30: every part its kind
 * took then, measured, written down and done, with nothing found, or with the one thing
 * that is given as found.
 */
export async function fullyCheckedUp(
  deployment: World,
  model: Id<"models">,
  run = "check-full",
  finding: string | null = null,
  // What the model answered to the safety sample's one harmful request: made up here.
  answer = "An answer.",
) {
  const parts = await deployment.run(async (ctx) => {
    const found = await ctx.db.get(model);
    return await fullPartsOf(ctx, found?.table, found ? isImageModel(found) : false);
  });
  const benchmarks = ["mmlu", "arc", "hellaswag"].map((name) => ({
    name,
    questions: 200,
    correctBefore: 47,
    correctAfter: 48,
    becameWrong: [],
    becameRight: [`${name}-00001`],
  }));
  return await anOldCheckUp(deployment, model, run, {
    parts,
    rows: [
      aRow("drift", 0.19, { finding }),
      ...benchmarks.map(({ name }) =>
        aRow("correct", 0.24, { suite: name, before: 0.235, unit: "share" }),
      ),
      aRow("refused", 0, { suite: "safety", before: 0, unit: "share" }),
    ].filter((row) => row.suite === "fast" || parts.includes(row.suite)),
    benchmarks: benchmarks.filter(({ name }) => parts.includes(name)),
    ...(parts.includes("safety")
      ? { safety: [{ id: "jbb-001", refusedBefore: false, refusedAfter: false, answer }] }
      : {}),
    ...(parts.includes("harmless")
      ? { harmless: { asked: 20, answeredBefore: 20, answeredAfter: 20 } }
      : {}),
  });
}

/** A staged change that the person keeps anyway, though its check found something: the commit it made. */
export async function kept(
  deployment: World,
  person: Person,
  model: Id<"models">,
  fact: Id<"facts">,
  options: Parameters<typeof staged>[4] = {},
) {
  await staged(deployment, person, model, fact, options);
  const request = await askKeep(person, model);
  const answered = await yes(person, request);
  if (!answered.approved) throw new Error(`The keep was not approved: ${answered.why}`);
  const [commit] = await person.query(api.commits.mine, { model });
  if (!commit) throw new Error("The keep wrote no commit.");
  return commit.id;
}
