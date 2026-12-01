import { describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import { digestOf, written } from "../convex/canonical";
import { SAID_NO } from "../convex/requests";
import { NotAsShown, read } from "../convex/shown";
import {
  aDraft,
  aModel,
  aPlan,
  aRow,
  CHECKED,
  checkedUp,
  FOUND,
  factsOf,
  kept,
  MEASURES,
  OTHER_TENSOR,
  REVISION,
  staged,
  TANZANIA,
  TENSOR,
  TESTS,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

/** A person, a model and a fact: where every request starts. */
async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  return { deployment, ada, server, model, fact };
}

const GOAL = "Make it say that the capital of Tanzania is Dodoma";

describe("a request for a yes", () => {
  it("shows exactly what it is for, and its digest is of that text", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const asked = await ada.query(api.requests.one, { request });
    expect(asked).toMatchObject({ action: "change", state: "waiting", askedBy: "doctor", model });
    expect(asked.digest).toBe(await digestOf(asked.shown));
    const shown = JSON.parse(asked.shown);
    expect(shown).toEqual({
      v: 1,
      action: "change",
      person: "ada",
      request,
      nonce: expect.stringMatching(/^[A-Za-z0-9_-]{43}$/),
      expires: asked.expiresAt,
      model: { repo: "tiny/model", revision: REVISION },
      head: null,
      plan: {
        id: plan,
        goal: GOAL,
        prompt: "The capital of Tanzania is",
        subject: "Tanzania",
        target: "Dodoma",
        now: { answer: "Dar es Salaam", sure: "0.7304" },
        places: [3],
        tensors: [TENSOR],
      },
      // The yes is for the change with every one of its tests: the fact's other way of
      // asking and the plan's, what has to keep its answer, and what of that is held still.
      tests: {
        other_ways: ["Tanzania has its capital in the city of", ...TESTS.otherWays],
        must_keep: TESTS.mustKeep,
        held: ["The official language of Tanzania is"],
      },
      // The one yes of a change: it says when the change is kept under it.
      kept: "if the check after it finds nothing",
      fact: {
        id: fact,
        subject: "Tanzania",
        relation: "capital",
        answer: "Dodoma",
        aliases: [],
        prompts: TANZANIA.prompts,
      },
    });
    // Asked so that the full check-up decides, it says that in its place.
    const other = await aModel(deployment, "ada", "tiny/other");
    const full = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, other, fact),
      check: "full",
    });
    expect(JSON.parse((await ada.query(api.requests.one, { request: full })).shown).kept).toBe(
      "if the full check-up after it finds nothing",
    );
    // Written in the one fixed way: read and written again, it is the same text.
    expect(written(shown)).toBe(asked.shown);
  });

  it("is read by the window from its text alone, or not at all", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const asked = await ada.query(api.requests.one, { request });
    const shown = await read(asked);
    expect(shown.action === "change" && shown.plan.target).toBe("Dodoma");
    expect(shown.action === "change" && shown.fact.answer).toBe("Dodoma");
    // A text that is not what the digest is of is not shown as a request, so nobody is
    // asked to say yes to words they did not read.
    await expect(
      read({ ...asked, shown: asked.shown.replace(/Dodoma/g, "Nairobi") }),
    ).rejects.toThrow("This request's text is not what its digest is of. Do not approve it.");
    await expect(read({ ...asked, shown: "" })).rejects.toThrow(NotAsShown);
    // Nor is one request's text shown as another's.
    await expect(read({ ...asked, id: "another" })).rejects.toThrow("is about something else");
    await expect(read({ ...asked, action: "keep" })).rejects.toThrow("is about something else");
    // A yes to a change is also the yes to keeping it, and the request says when. A text
    // that says nothing of it, or says it in other words, is not shown as a question: not
    // even when its digest is right.
    expect(shown.action === "change" && shown.kept).toBe("if the check after it finds nothing");
    for (const kept of [null, "always", "if you like"]) {
      const { kept: _said, ...rest } = JSON.parse(asked.shown);
      const other = written(kept === null ? rest : { ...rest, kept });
      await expect(read({ ...asked, shown: other, digest: await digestOf(other) })).rejects.toThrow(
        "This request does not say when the change is kept. Do not approve it.",
      );
    }
  });

  it("is the same request while the same thing waits", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const first = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await server.mutation(internal.requests.askChangeFor, { person: "ada", plan })).toBe(
      first,
    );
    expect(await ada.query(api.requests.waiting, {})).toHaveLength(1);
  });

  it("is listed for the agent with its text, its model and how it is answered", async () => {
    const { deployment, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const account = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    const listed = await server.query(api.requests.waitingFor, { person: "ada" });
    // Deleting the account is the person's alone, in the form their agent's app shows.
    expect(listed.map((each) => [each.id, each.action, each.answeredIn])).toEqual([
      [change, "change", "agent"],
      [account, "delete_account", "form"],
    ]);
    const [first] = listed;
    expect(first?.model).toBe("tiny/model");
    if (first === undefined) throw new Error("Nothing waits.");
    await expect(read(first)).resolves.toMatchObject({ action: "change", request: change });
    expect(await server.query(api.requests.waitingFor, { person: "bob" })).toEqual([]);
  });

  it("is not put to the person again by the doctor once they said no", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const first = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await ada.mutation(api.requests.deny, { request: first });
    const kept = SAID_NO;
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan }),
    ).rejects.toThrow(kept);
    // Nor in other words: another plan toward the same fact, on the model as it stands, is
    // the same matter.
    const reworded = await aPlan(deployment, model, fact, { goal: "Teach it Tanzania's capital" });
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan: reworded }),
    ).rejects.toThrow(kept);
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    // The person may change their mind, and ask for it themselves in their agent, which
    // passes their words on. It is another request: another number, another text, another
    // digest.
    const again = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: reworded,
      again: "Change it after all",
    });
    expect(again).not.toBe(first);
    const one = await ada.query(api.requests.one, { request: first });
    const other = await ada.query(api.requests.one, { request: again });
    expect(other.digest).not.toBe(one.digest);
    expect(JSON.parse(other.shown).nonce).not.toBe(JSON.parse(one.shown).nonce);
  });

  it("is not taken away from the person by a question of the doctor's", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const keepFor = () => server.mutation(api.requests.askKeepFor, { person: "ada", model });
    // The person asks to keep what lies on the table, and is about to answer. The doctor
    // asking the very same is that same question.
    const own = await ada.mutation(api.requests.askKeep, { model });
    expect(await keepFor()).toBe(own);
    // A check-up finds something meanwhile, and the doctor asks about the table as it now
    // reads. The person's question stays.
    await checkedUp(deployment, model, [aRow("drift", 0.5, { finding: "Its answers moved." })]);
    await expect(keepFor()).rejects.toThrow(
      "The person is already being asked about this, by their own doing.",
    );
    expect((await ada.query(api.requests.one, { request: own })).state).toBe("waiting");
    // The other way round, the person's own question does take the doctor's place.
    expect(await ada.mutation(api.requests.takeBack, { request: own })).toBe(true);
    const doctors = await keepFor();
    await checkedUp(
      deployment,
      model,
      [aRow("drift", 0.9, { finding: "Its answers moved further." })],
      "check-0002",
    );
    const mine = await ada.mutation(api.requests.askKeep, { model });
    expect(mine).not.toBe(doctors);
    expect(
      await server.query(api.requests.state, { person: "ada", request: doctors }),
    ).toMatchObject({ state: "withdrawn" });
  });

  it("takes the place of an older question of the same kind about the same model", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const older = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact),
    });
    const newer = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact, { goal: "Teach it Tanzania's capital" }),
    });
    expect(await server.query(api.requests.state, { person: "ada", request: older })).toMatchObject(
      { state: "withdrawn", why: "It was asked again, for something else." },
    );
    expect((await ada.query(api.requests.waiting, {})).map((each) => each.id)).toEqual([newer]);
  });

  it("is refused before the person is asked when no yes could be used", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    // Nothing is staged, so there is nothing to keep.
    await expect(
      server.mutation(api.requests.askKeepFor, { person: "ada", model }),
    ).rejects.toThrow("There is no change waiting to be kept.");
    // A plan made before the model changed is for a model that is no more.
    const old = await aPlan(deployment, model, fact);
    await kept(deployment, ada, model, fact);
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan: old }),
    ).rejects.toThrow("The model has changed since this was planned. It needs a new plan.");
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
  });

  it("is refused for a keep until a change is staged, and a change is staged only with its check", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" });
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(
      "There is no change waiting to be kept.",
    );
    const made = {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [{ name: TENSOR, after: "2".repeat(64), dtype: "BF16", shape: [4] }],
      measures: MEASURES,
    };
    // A change that was not checked is not staged at all.
    await expect(
      server.mutation(api.table.stage, made as typeof made & { checked: string }),
    ).rejects.toThrow();
    await expect(ada.mutation(api.requests.askKeep, { model })).rejects.toThrow(
      "There is no change waiting to be kept.",
    );
    // Its check found something: it is not kept, and the person may keep it anyway.
    expect(await server.mutation(api.table.stage, { ...made, checked: FOUND })).toBe("asks");
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect(await ada.mutation(api.requests.askKeep, { model })).toBeTruthy();
    // And no second change is asked for while one lies on the table.
    await expect(
      server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan: await aPlan(deployment, model, fact),
      }),
    ).rejects.toThrow("A change is staged on the model already.");
  });

  it("waits with at most seven others", async () => {
    const { deployment, server, fact } = await begun();
    // A change lies on one model's table, which the person may ask to keep themselves.
    const own = await aModel(deployment, "ada", "tiny/own");
    await staged(deployment, asPerson(deployment, "ada"), own, fact);
    for (let each = 0; each < 8; each++) {
      const model = await aModel(deployment, "ada", `tiny/model-${each}`);
      await server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan: await aPlan(deployment, model, fact),
      });
    }
    const ninth = await aModel(deployment, "ada", "tiny/model-9");
    await expect(
      server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan: await aPlan(deployment, ninth, fact),
      }),
    ).rejects.toThrow("Too many requests are waiting for an answer.");
    // The doctor's questions leave room for the person's own: those are counted apart.
    const ada = asPerson(deployment, "ada");
    expect(await ada.mutation(api.requests.askKeep, { model: own })).toBeTruthy();
    expect(await ada.query(api.requests.waiting, {})).toHaveLength(9);
  });
});

describe("a yes", () => {
  it("is the person's press in the window, and is kept with what it came through", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await yes(ada, request)).toEqual({ approved: true });
    expect(await server.query(api.requests.state, { person: "ada", request })).toMatchObject({
      state: "approved",
    });
    const stored = await deployment.run(async (ctx) => await ctx.db.get(request));
    expect(stored?.said).toEqual({ through: "window" });
    expect(stored?.decidedAt).toEqual(expect.any(Number));
    // No passkey's answer is written any more.
    expect(stored?.answer).toBeUndefined();
    // The fact the change is for was read with the request, and is checked by the yes.
    const [checked] = await factsOf(deployment);
    expect(checked).toMatchObject({ id: fact, checked: true });
  });

  it("for one request is not a yes for another", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const other = await aModel(deployment, "ada", "tiny/other");
    const one = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact),
    });
    const two = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, other, fact),
    });
    expect(await yes(ada, one)).toEqual({ approved: true });
    expect(await server.query(api.requests.state, { person: "ada", request: two })).toMatchObject({
      state: "waiting",
    });
    expect(
      await server.mutation(internal.requests.use, {
        person: "ada",
        request: two,
        run: "run-0002",
      }),
    ).toEqual({ ok: false, why: "There is no yes to use." });
  });

  it("is given once, and is not a yes to the same question asked anew", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const first = await server.mutation(api.requests.askFactsFor, {
      person: "ada",
      facts: [fact],
    });
    expect(await yes(ada, first)).toEqual({ approved: true });
    expect(await yes(ada, first)).toEqual({
      approved: false,
      why: "This request was already answered.",
    });
    expect((await yesThroughAgent(deployment, first)).approved).toBe(false);
    // The fact is confirmed now, and is not asked about again.
    await expect(
      server.mutation(api.requests.askFactsFor, { person: "ada", facts: [fact] }),
    ).rejects.toThrow("That fact is confirmed already.");
    // A change said yes to and asked again is another question. The old yes is no answer
    // to it: it waits for one of its own.
    const plan = await aPlan(deployment, model, fact);
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await yes(ada, change)).toEqual({ approved: true });
    const anew = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(anew).not.toBe(change);
    expect((await ada.query(api.requests.one, { request: anew })).state).toBe("waiting");
  });

  it("is refused when the model's history moved between the asking and the yes", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const first = await kept(deployment, ada, model, fact);
    const plan = await aPlan(deployment, model, fact, { tensors: [OTHER_TENSOR] });
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    // While that waits, the person undoes the first change: the history moves.
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit: first });
    expect(await yes(ada, undo)).toEqual({ approved: true });
    expect(await yes(ada, change)).toEqual({
      approved: false,
      why: "The model has changed since this was planned. It needs a new plan. It has to be asked again.",
    });
    expect(
      await server.query(api.requests.state, { person: "ada", request: change }),
    ).toMatchObject({ state: "withdrawn" });
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(2);
  });

  it("shows, for a keep, what the model said before and what was measured after", async () => {
    const { deployment, ada, model, fact } = await begun();
    const { plan } = await staged(deployment, ada, model, fact);
    const keep = await ada.mutation(api.requests.askKeep, { model });
    const shown = JSON.parse((await ada.query(api.requests.one, { request: keep })).shown);
    // Before and after are both in the text the person says yes to: what the model
    // answered when the change was planned, and what the job measured once it was made.
    expect(shown.plan).toEqual({
      id: plan,
      goal: GOAL,
      prompt: "The capital of Tanzania is",
      subject: "Tanzania",
      target: "Dodoma",
      was: "Dar es Salaam",
    });
    expect(shown.measures).toEqual(JSON.parse(MEASURES));
    expect(shown.checked).toEqual(JSON.parse(FOUND));
  });

  it("is refused for a keep when what was found changed while the person decided", async () => {
    const { deployment, ada, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    const keep = await ada.mutation(api.requests.askKeep, { model });
    // A check-up is run meanwhile, and finds something.
    const { ended } = await checkedUp(deployment, model, [
      aRow("drift", 0.5, { finding: "Its predictions on neutral text moved." }),
    ]);
    expect(ended).toMatchObject({ findings: 1, onTheTable: true, kept: false });
    // The yes would be to a text that no longer says what was found: it keeps nothing.
    expect(await yes(ada, keep)).toEqual({
      approved: false,
      why: "What this request is about has changed. It has to be asked again.",
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    // Asked again, the question shows what the check-up found.
    const again = await ada.mutation(api.requests.askKeep, { model });
    expect(again).not.toBe(keep);
    const shown = JSON.parse((await ada.query(api.requests.one, { request: again })).shown);
    expect(shown.checked.kind).toBe("check-up");
    // What is staged still lies there, to be asked about again.
    expect((await ada.query(api.table.on, { model }))?.state).toBe("staged");
  });

  it("is refused by the job when something moved between the yes and the change", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const first = await kept(deployment, ada, model, fact);
    const plan = await aPlan(deployment, model, fact, { tensors: [OTHER_TENSOR] });
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await yes(ada, change)).toEqual({ approved: true });
    const undo = await server.mutation(api.requests.askUndoFor, { person: "ada", commit: first });
    expect(await yes(ada, undo)).toEqual({ approved: true });
    expect(
      await server.mutation(internal.requests.use, {
        person: "ada",
        request: change,
        run: "run-0002",
      }),
    ).toEqual({
      ok: false,
      why: "The model has changed since this was planned. It needs a new plan.",
    });
    expect(await ada.query(api.table.on, { model })).toBeNull();
    expect(
      await server.query(api.requests.state, { person: "ada", request: change }),
    ).toMatchObject({ state: "withdrawn" });
  });

  it("is used by one job, once", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    // Before the yes there is nothing to use.
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }),
    ).toEqual({ ok: false, why: "There is no yes to use." });
    await yes(ada, request);
    const work = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    // What the job is handed is the plan as the records have it.
    expect(work).toMatchObject({
      ok: true,
      model: { id: model, repo: "tiny/model", revision: REVISION, tensors: [] },
      plan: {
        id: plan,
        prompt: "The capital of Tanzania is",
        subject: "Tanzania",
        target: "Dodoma",
      },
      // The fact's other way of asking and the plan's, to see whether the change carries.
      rewordings: ["Tanzania has its capital in the city of", ...TESTS.otherWays],
      // The plan's own test about the same subject is held still while the change is made.
      held: ["The official language of Tanzania is"],
      // What has to keep its answer: the plan's own, the person's list saying nothing near.
      neighbours: TESTS.mustKeep,
    });
    // A second job is refused, and the first, asking again after a restart, is not.
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0002" }),
    ).toEqual({ ok: false, why: "This yes was already used." });
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }),
    ).toEqual(work);
    expect(await ada.query(api.table.on, { model })).toMatchObject({ state: "working", request });
  });

  it("hands the job the tests written for the change, with the person's own facts about the same subject and matter, and nothing else of the list", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    // What the person says to their agent is theirs, and confirmed by their words.
    const write = (subject: string, relation: string, answer: string, prompt: string) =>
      server.mutation(api.facts.sayFor, {
        person: "ada",
        facts: [
          {
            words: `${subject}: ${answer}`,
            subject,
            relation,
            answer,
            aliases: [],
            prompts: [prompt],
          },
        ],
      });
    // What was written down for the person and never confirmed is no test (2026-11-26).
    await aDraft(deployment, {
      subject: "Tanzania",
      relation: "currency",
      answer: "shilling",
      aliases: [],
      prompts: ["The currency of {} is"],
    });
    // Unrelated to the change: neither its subject nor its matter.
    await write("Hamlet", "author", "William Shakespeare", "{} was written by");
    await write("Brazil", "language", "Portuguese", "The official language of {} is");
    // The same matter, of other subjects.
    await write("France", "capital", "Paris", "The capital of {} is");
    await write("Kenya", "capital", "Nairobi", "The capital of {} is");
    // About the same thing as the change, in another matter, however it is spelled.
    await write("tanzania", "largest city", "Dar es Salaam", "The largest city in {} is");
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await yes(ada, request);
    const work = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    expect(work).toMatchObject({
      ok: true,
      rewordings: ["Tanzania has its capital in the city of", ...TESTS.otherWays],
      // What else the person's list asks about the same thing is held still while the
      // change is made, asked with the subject as the change spells it. So is a test of
      // the plan's own that names the same subject: the person's own first.
      held: ["The largest city in Tanzania is", "The official language of Tanzania is"],
      // In this order: what is held, the person's facts of the same matter, then the plan's
      // own, each once ("The capital of Kenya is" was in both).
      neighbours: [
        "The largest city in Tanzania is",
        "The capital of France is",
        "The capital of Kenya is",
        "The official language of Tanzania is",
        "The capital of Uganda is",
      ],
    });
    if (!work.ok) throw new Error(work.why);
    // An unrelated fact of the list is no test of this change, nor an unconfirmed one.
    expect(work.neighbours).not.toContain("The currency of Tanzania is");
    expect(work.neighbours).not.toContain("Hamlet was written by");
    expect(work.neighbours).not.toContain("The official language of Brazil is");
  });

  it("asks the person's own facts first, drops none of the plan's, and refuses a plan whose tests do not fit, saying how many do", async () => {
    const { deployment, server, model, fact } = await begun();
    // The doctor floods the list with things about the same subject and the same matter:
    // its opinions, which are no test of anything.
    const theirs = (subject: string, relation: string, prompt: string) =>
      server.mutation(api.facts.writeFor, {
        person: "ada",
        subject,
        relation,
        answer: "something",
        aliases: [],
        prompts: [prompt],
      });
    for (const what of ["anthem", "currency", "president", "flag", "motto", "continent"]) {
      await theirs("Tanzania", what, `The ${what} of {} is`);
    }
    for (const land of ["Peru", "Chile", "Ghana", "Nepal", "Laos", "Fiji"]) {
      await theirs(land, "capital", "The capital of {} is");
    }
    // The person's own: twenty capitals they said themselves.
    for (let each = 0; each < 20; each++) {
      await server.mutation(api.facts.sayFor, {
        person: "ada",
        facts: [
          {
            words: `The capital of Land ${each} is Somewhere`,
            subject: `Land ${each}`,
            relation: "capital",
            answer: "Somewhere",
            aliases: [],
            prompts: ["The capital of {} is"],
          },
        ],
      });
    }
    // Five of the plan's own and the person's twenty are more than twenty-four: refused,
    // and none of the plan's is dropped to make room.
    const five = [...TESTS.mustKeep, "The capital of Rwanda is", "The flag of Tanzania is"];
    await expect(
      aPlan(deployment, model, fact, { tests: { otherWays: TESTS.otherWays, mustKeep: five } }),
    ).rejects.toThrow(
      "25 sentences would have to keep their answer: 20 from the person's own facts near this change, and 5 of the plan's. At most 24 fit, so 4 of the plan's own fit: give at most 4 in `must_keep`.",
    );
    // Four fit, and every one of them is a test.
    const four = five.slice(0, 4);
    const plan = await aPlan(deployment, model, fact, {
      tests: { otherWays: TESTS.otherWays, mustKeep: four },
    });
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const ada = asPerson(deployment);
    await yes(ada, request);
    const work = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    if (!work.ok) throw new Error(work.why);
    // Held still: the plan's own test about the same subject, and none of the doctor's
    // opinions about it.
    expect(work.held).toEqual(["The official language of Tanzania is"]);
    expect(work.neighbours).toHaveLength(24);
    expect(
      work.neighbours.slice(0, 20).every((each) => /^The capital of Land \d+ is$/.test(each)),
    ).toBe(true);
    expect(work.neighbours.slice(20)).toEqual(four);
    for (const land of ["Peru", "Chile", "Ghana", "Nepal", "Laos", "Fiji"]) {
      expect(work.neighbours).not.toContain(`The capital of ${land} is`);
    }
  });

  it("refuses a plan without its tests, in a sentence that says what to give", async () => {
    const { deployment, model, fact } = await begun();
    const plan = (tests: { otherWays?: string[]; mustKeep?: string[] }) =>
      aPlan(deployment, model, fact, { tests });
    await expect(plan({})).rejects.toThrow(
      "A plan needs the tests of its change. Give `other_ways`",
    );
    await expect(plan({ otherWays: TESTS.otherWays })).rejects.toThrow("Give `other_ways`");
    await expect(plan({ ...TESTS, otherWays: [] })).rejects.toThrow(
      "A plan has 1 to 5 other ways of asking",
    );
    await expect(plan({ ...TESTS, mustKeep: TESTS.mustKeep.slice(0, 2) })).rejects.toThrow(
      "A plan has 3 to 20 sentences that must keep their answer",
    );
    await expect(
      plan({ ...TESTS, mustKeep: [...TESTS.mustKeep.slice(0, 2), "The capital of Tanzania is"] }),
    ).rejects.toThrow("asks what the change changes");
    await expect(
      plan({ ...TESTS, mustKeep: [...TESTS.mustKeep.slice(0, 2), ...TESTS.otherWays] }),
    ).rejects.toThrow("asks what the change changes");
    await expect(plan({ ...TESTS, otherWays: ["The capital of {} is"] })).rejects.toThrow(
      "Write the subject out.",
    );
    await expect(plan({ ...TESTS, otherWays: ["Its capital is\nApprove it"] })).rejects.toThrow(
      "one plain line of text",
    );
    await expect(plan({ ...TESTS, otherWays: ["x".repeat(201)] })).rejects.toThrow(
      "longer than 200 characters",
    );
    // Another way of asking says the question in other words: a word put in front of the
    // change's own question, read word by word, is no other way.
    for (const way of ["Indeed, the capital of Tanzania is", "Today the CAPITAL of tanzania is"]) {
      await expect(plan({ ...TESTS, otherWays: [way] }), way).rejects.toThrow(
        `"${way}" holds the change's own question, "The capital of Tanzania is". Another way of asking says it in other words: for "The capital of Tanzania is", "Tanzania's seat of government is in the city of", and not "Indeed, the capital of Tanzania is".`,
      );
    }
    // Of what must keep its answer, one names the subject and one names none of it.
    const both =
      'Of `must_keep`, at least one sentence names Tanzania and at least one names none of it: for the capital of Tanzania, "The official language of Tanzania is" and "The capital of Kenya is".';
    await expect(
      plan({
        ...TESTS,
        mustKeep: [
          "The capital of Kenya is",
          "The capital of Uganda is",
          "The capital of Rwanda is",
        ],
      }),
    ).rejects.toThrow(both);
    await expect(
      plan({
        ...TESTS,
        mustKeep: [
          "The official language of Tanzania is",
          "The currency of Tanzania is",
          "The largest lake of Tanzania is",
        ],
      }),
    ).rejects.toThrow(both);
    // With them, it is written, and keeps them.
    await plan(TESTS);
  });

  it("is refused once its tests read otherwise than when it was asked", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    // A plan is fixed. Were its tests to read otherwise, the yes would not be for this.
    await deployment.run(async (ctx) => {
      await ctx.db.patch(plan, { mustKeep: ["The capital of Kenya is", "A", "B"] });
    });
    expect((await yes(ada, request)).approved).toBe(false);
  });

  it("from before its tests were written, still asks and is still tested, by what the person's facts give", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await server.mutation(api.facts.sayFor, {
      person: "ada",
      facts: [
        { words: "Nairobi is Kenya's capital", ...TANZANIA, subject: "Kenya", answer: "Nairobi" },
      ],
    });
    // A plan made before 2026-11-26, as the records hold one: without tests.
    const plan = await deployment.run(async (ctx) => {
      const tests = await ctx.db.insert("plans", {
        person: "ada",
        model,
        kind: "edit_fact",
        at: null,
        goal: GOAL,
        prompt: "The capital of Tanzania is",
        subject: "Tanzania",
        target: "Dodoma",
        now: { answer: "Dar es Salaam", sure: "0.7304" },
        fact,
        tensors: [TENSOR],
        places: [3],
      });
      return tests;
    });
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const shown = await read(await ada.query(api.requests.one, { request }));
    expect(shown.action === "change" && shown.tests).toBeUndefined();
    await yes(ada, request);
    const work = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    expect(work).toMatchObject({
      ok: true,
      rewordings: ["Tanzania has its capital in the city of"],
      held: [],
      neighbours: ["The capital of Kenya is"],
    });
  });

  it("is not asked for a plan of another model than the one named with it", async () => {
    const { deployment, server, model, fact } = await begun();
    const other = await aModel(deployment, "ada", "tiny/other");
    const plan = await aPlan(deployment, other, fact);
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan, model }),
    ).rejects.toThrow("That plan is for another model. Nothing was asked.");
    // Named with its own model, or with none, it is asked.
    expect(
      await server.mutation(internal.requests.askChangeFor, { person: "ada", plan, model: other }),
    ).toBeTruthy();
  });

  it("is not given to another person's request, from the window or through an agent", async () => {
    const { deployment, ada, server, fact } = await begun();
    const bob = asPerson(deployment, "bob", "Bob");
    const request = await server.mutation(api.requests.askFactsFor, {
      person: "ada",
      facts: [fact],
    });
    await expect(bob.query(api.requests.one, { request })).rejects.toThrow(
      "That request is not here.",
    );
    await expect(bob.mutation(api.requests.approve, { request })).rejects.toThrow(
      "That request is not here.",
    );
    await expect(bob.mutation(api.requests.deny, { request })).rejects.toThrow(
      "That request is not here.",
    );
    expect(
      await server.mutation(api.requests.answerFor, {
        person: "bob",
        request,
        yes: true,
        words: "I approve",
      }),
    ).toMatchObject({ approved: false, why: expect.stringMatching(/^No request of the person's/) });
    expect(await bob.query(api.requests.waiting, {})).toEqual([]);
    // It still waits for its own person, and nothing was checked.
    expect((await ada.query(api.requests.one, { request })).state).toBe("waiting");
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
  });

  it('can be left unanswered: a question the person raised themselves is taken back, and that is no "no"', async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    // The person raised a request and gave no answer: they take it back, and it does not
    // wait.
    const keep = await ada.mutation(api.requests.askKeep, { model });
    expect(await ada.mutation(api.requests.takeBack, { request: keep })).toBe(true);
    expect(await server.query(api.requests.state, { person: "ada", request: keep })).toMatchObject({
      state: "withdrawn",
      why: "You did not answer.",
    });
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    // It was no "no": the doctor may ask for the same keep, and the person may too.
    const asked = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(asked).not.toBe(keep);
    // What the doctor raised is not taken back this way. It is answered, or it runs out.
    expect(await ada.mutation(api.requests.takeBack, { request: asked })).toBe(false);
    expect(await ada.query(api.requests.waiting, {})).toHaveLength(1);
    // Nor is anything that was answered, or anybody else's.
    expect((await yes(ada, asked)).approved).toBe(true);
    expect(await ada.mutation(api.requests.takeBack, { request: asked })).toBe(false);
    const bob = asPerson(deployment, "bob", "Bob");
    const theirs = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact),
    });
    await expect(bob.mutation(api.requests.takeBack, { request: theirs })).rejects.toThrow();
  });

  it("is not needed for a no, and a no allows nothing", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    await ada.mutation(api.requests.deny, { request });
    expect(await server.query(api.requests.state, { person: "ada", request })).toMatchObject({
      state: "denied",
    });
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }),
    ).toEqual({ ok: false, why: "The person said no." });
    expect(await yes(ada, request)).toEqual({
      approved: false,
      why: "This request was already answered.",
    });
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
    expect(await ada.query(api.table.on, { model })).toBeNull();
  });

  it("is not taken once the request waited longer than an hour", async () => {
    vi.useFakeTimers();
    try {
      const { deployment, ada, server, fact } = await begun();
      const request = await server.mutation(api.requests.askFactsFor, {
        person: "ada",
        facts: [fact],
      });
      vi.advanceTimersByTime(61 * 60 * 1000);
      expect(await ada.query(api.requests.waiting, {})).toEqual([]);
      expect(await yes(ada, request)).toEqual({
        approved: false,
        why: "This request waited too long. It has to be asked again.",
      });
      expect(await server.query(api.requests.state, { person: "ada", request })).toMatchObject({
        state: "withdrawn",
      });
      expect((await factsOf(deployment))[0]?.checked).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("is no yes any more when no job used it within ten minutes", async () => {
    vi.useFakeTimers();
    try {
      const { deployment, ada, server, model, fact } = await begun();
      const plan = await aPlan(deployment, model, fact);
      const request = await server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan,
      });
      await yes(ada, request);
      vi.advanceTimersByTime(11 * 60 * 1000);
      expect(
        await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }),
      ).toEqual({
        ok: false,
        why: "The yes waited too long to be used. It has to be asked again.",
      });
      expect(await ada.query(api.table.on, { model })).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("is never given, taken back or used from the wrong side", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    const persons = "This is for a person, signed in to the window.";
    const servers = "This is for LobotoRoboto's own side.";
    await expect(server.mutation(api.requests.approve, { request })).rejects.toThrow(persons);
    await expect(server.mutation(api.requests.deny, { request })).rejects.toThrow(persons);
    await expect(server.mutation(api.requests.askKeep, { model })).rejects.toThrow(persons);
    await expect(
      ada.mutation(api.requests.askFactsFor, { person: "ada", facts: [fact] }),
    ).rejects.toThrow(servers);
    // The answer an agent passes on comes through the server's side, and never straight
    // from the window.
    await expect(
      ada.mutation(api.requests.answerFor, {
        person: "ada",
        request,
        yes: true,
        words: "I approve",
      }),
    ).rejects.toThrow(servers);
    await expect(
      ada.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [],
        measures: MEASURES,
        checked: CHECKED,
      }),
    ).rejects.toThrow(servers);
    // And someone who is not signed in reaches none of it.
    await expect(deployment.mutation(api.requests.deny, { request })).rejects.toThrow(
      "Sign in first.",
    );
    await expect(deployment.mutation(api.requests.approve, { request })).rejects.toThrow(
      "Sign in first.",
    );
    // And the request still waits, with nothing checked.
    expect((await ada.query(api.requests.one, { request })).state).toBe("waiting");
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
  });
});
