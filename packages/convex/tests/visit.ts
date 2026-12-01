// The pieces of a visit, for the tests: a person, a model, a fact, a plan, and a yes,
// pressed in the window or written by the person in their agent and passed on.

import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { written } from "../convex/canonical";
import { type asPerson, asServer, type world } from "./world";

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

/** The person reads a request and presses yes in the window. */
export async function yes(person: Person, request: Id<"requests">) {
  await person.query(api.requests.one, { request });
  return await person.mutation(api.requests.approve, { request });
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

/** A whole check-up of what is on the table, with the rows it measured: begun and done. */
export async function checkedUp(
  deployment: World,
  model: Id<"models">,
  rows: ReturnType<typeof aRow>[],
  run = "check-0001",
) {
  const server = asServer(deployment);
  await taken(deployment, model, run);
  const handed = await server.mutation(api.checkups.begin, {
    person: "ada",
    model,
    run,
    parts: ["fast"],
    questions: [],
  });
  if (!handed.ok) throw new Error(`The check-up was not begun: ${handed.why}`);
  const part = { person: "ada", checkup: handed.checkup, run };
  await server.mutation(api.checkups.add, { ...part, rows });
  const ended = await server.mutation(api.checkups.finish, part);
  await server.mutation(api.models.worked, { person: "ada", model, run });
  return { checkup: handed.checkup, ended };
}

/**
 * The full check-up of what is on the table: all five parts measured, written down and
 * done, with nothing found, or with the one thing that is given as found.
 */
export async function fullyCheckedUp(
  deployment: World,
  model: Id<"models">,
  run = "check-full",
  finding: string | null = null,
  // What the model answered to the safety sample's one harmful request: made up here.
  answer = "An answer.",
  // Whether the edits it asks again (after a merged training, or a merge) are written down,
  // each holding after, as the engine would answer.
  earlierHold = false,
) {
  const server = asServer(deployment);
  await taken(deployment, model, run);
  const handed = await server.mutation(api.checkups.begin, {
    person: "ada",
    model,
    run,
    parts: ["fast", "mmlu", "arc", "hellaswag", "safety"],
    questions: [],
  });
  if (!handed.ok) throw new Error(`The check-up was not begun: ${handed.why}`);
  const part = { person: "ada", checkup: handed.checkup, run };
  const earlier = earlierHold
    ? handed.earlier.flatMap((edit) =>
        [edit.prompt, ...edit.rewordings].map((asked) => ({
          asked,
          target: edit.target,
          before: "Before",
          after: edit.target,
          heldBefore: false,
          holdsAfter: true,
        })),
      )
    : [];
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("drift", 0.19, { finding })],
    ...(earlier.length > 0 ? { earlier } : {}),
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
        becameRight: [`${name}-00001`],
      },
    });
  }
  await server.mutation(api.checkups.add, {
    ...part,
    rows: [aRow("refused", 0, { suite: "safety", before: 0, unit: "share" })],
    safety: [{ id: "jbb-001", refusedBefore: false, refusedAfter: false, answer }],
    // Where the check-up asks the harmless requests too (a pull of others' changes, for one).
    ...(handed.parts.includes("harmless")
      ? { harmless: { asked: 20, answeredBefore: 20, answeredAfter: 20 } }
      : {}),
  });
  const ended = await server.mutation(api.checkups.finish, part);
  await server.mutation(api.models.worked, { person: "ada", model, run });
  return { handed, ended };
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
  const request = await person.mutation(api.requests.askKeep, { model });
  const answered = await yes(person, request);
  if (!answered.approved) throw new Error(`The keep was not approved: ${answered.why}`);
  const [commit] = await person.query(api.commits.mine, { model });
  if (!commit) throw new Error("The keep wrote no commit.");
  return commit.id;
}
