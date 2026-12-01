// The two ways a person answers: a press in the window, where they are signed in, or
// their own words, written in their agent and passed on by it (the owner's choice on
// 2026-11-25: there is no passkey).

import { describe, expect, it, vi } from "vitest";
import { api, internal } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { type Writable, written } from "../convex/canonical";
import { SAID_NO } from "../convex/requests";
import { lostARefusal } from "../convex/yes";
import {
  aChange,
  aDraft,
  aModel,
  aPlan,
  aRow,
  CHECKED,
  factsOf,
  fullyCheckedUp,
  inTheirForm,
  kept,
  MEASURES,
  staged,
  TANZANIA,
  TENSOR,
  taken,
  yes,
  yesThroughAgent,
} from "./visit";
import { asPerson, asServer, world } from "./world";

/** A person, a model and a fact: where every answer starts. */
async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  return { deployment, ada, server, model, fact };
}

type Begun = Awaited<ReturnType<typeof begun>>;

/**
 * A change the doctor's tools asked the person about, on a model of its own: what an agent
 * passes the person's answer on to. What the person raised in the window is answered there.
 */
async function doctorAsks({ deployment, server, fact }: Begun, repo = "tiny/asked") {
  const model = await aModel(deployment, "ada", repo);
  const plan = await aPlan(deployment, model, fact);
  return await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
}

/** The request as the records hold it. */
const stored = (deployment: Begun["deployment"], request: Id<"requests">) =>
  deployment.run(async (ctx) => await ctx.db.get(request));

/** The person's no, written in their agent and passed on by it. */
const noThroughAgent = (
  deployment: Begun["deployment"],
  request: Id<"requests">,
  words: string,
  person = "ada",
) => asServer(deployment).mutation(api.requests.answerFor, { person, request, yes: false, words });

describe("a yes through the person's agent", () => {
  it("is taken, and keeps the person's words beside it; a press in the window says it came from there", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const change = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await yesThroughAgent(deployment, change)).toEqual({ approved: true });
    expect(await stored(deployment, change)).toMatchObject({
      state: "approved",
      said: { through: "agent", words: "I approve" },
      decidedAt: expect.any(Number),
    });
    // It is a yes like any other: the fact it was for is checked by it.
    expect((await factsOf(deployment))[0]).toMatchObject({ checked: true });
    // The same person's press in the window is written down as that.
    const other = await aDraft(deployment, { ...TANZANIA, subject: "Kenya" });
    const facts = await server.mutation(api.requests.askFactsFor, {
      person: "ada",
      facts: [other],
    });
    expect(await yes(ada, facts)).toEqual({ approved: true });
    expect((await stored(deployment, facts))?.said).toEqual({ through: "window" });
  });

  it("picked in the person's own app's form, is marked so, and is taken only for the text it showed", async () => {
    const begin = await begun();
    const { deployment, server } = begin;
    const first = await doctorAsks(begin, "tiny/form");
    const digest = (await stored(deployment, first))?.digest ?? "";
    // A form that showed other text takes nothing, and the request still waits.
    const changed = await server.mutation(api.requests.answerFor, {
      person: "ada",
      request: first,
      yes: true,
      words: "I approve",
      form: { shown: `${digest}x` },
    });
    expect(changed).toMatchObject({ approved: false });
    expect((await stored(deployment, first))?.state).toBe("waiting");
    expect(
      await server.mutation(api.requests.answerFor, {
        person: "ada",
        request: first,
        yes: true,
        words: "I approve",
        form: { shown: digest },
      }),
    ).toEqual({ approved: true });
    expect((await stored(deployment, first))?.said).toEqual({
      through: "agent",
      words: "I approve",
      form: true,
    });
    // A no picked in the form is the person's no, like any other.
    const second = await doctorAsks(begin, "tiny/form-no");
    const shown = (await stored(deployment, second))?.digest ?? "";
    expect(
      await server.mutation(api.requests.answerFor, {
        person: "ada",
        request: second,
        yes: false,
        words: "I do not approve",
        form: { shown },
      }),
    ).toEqual({ approved: false, why: expect.any(String) });
    expect(await stored(deployment, second)).toMatchObject({
      state: "denied",
      said: { through: "agent", words: "I do not approve", form: true },
    });
  });

  it("keeps the person's words as one trimmed line, up to 280 characters", async () => {
    const begin = await begun();
    const { deployment } = begin;
    const first = await doctorAsks(begin, "tiny/first");
    expect(await yesThroughAgent(deployment, first, "  Yes, I approve.  ")).toEqual({
      approved: true,
    });
    expect((await stored(deployment, first))?.said).toEqual({
      through: "agent",
      words: "Yes, I approve.",
    });
    const second = await doctorAsks(begin, "tiny/second");
    const longest = "I approve".padEnd(280, ".");
    expect(await yesThroughAgent(deployment, second, longest)).toEqual({ approved: true });
    expect((await stored(deployment, second))?.said).toEqual({ through: "agent", words: longest });
  });

  it("is refused when the words are empty, too long or not one plain line, and the request still waits", async () => {
    const begin = await begun();
    const { deployment } = begin;
    const request = await doctorAsks(begin);
    // Each refusal says what is wrong, and what to send again.
    const again =
      " Send `words` again as the person wrote them, word for word, on one line, with the same `request`.";
    const wrongs: [string, string][] = [
      ["", "`words` is empty."],
      ["   ", "`words` is empty."],
      ["I approve".padEnd(281, "."), "`words` is longer than 280 characters."],
      ["I approve\nand also this", "`words` has to be one plain line of text."],
      ["I approve\rand also this", "`words` has to be one plain line of text."],
      ["I\u200Bapprove", "`words` has to be one plain line of text."],
      ["I approve\u202E", "`words` has to be one plain line of text."],
      ["\u2066I approve\u2069", "`words` has to be one plain line of text."],
    ];
    for (const [words, why] of wrongs) {
      const refused = { approved: false, why: `${why}${again}` };
      expect(await yesThroughAgent(deployment, request, words), JSON.stringify(words)).toEqual(
        refused,
      );
      expect(await noThroughAgent(deployment, request, words), JSON.stringify(words)).toEqual(
        refused,
      );
    }
    const after = await stored(deployment, request);
    expect(after).toMatchObject({ state: "waiting" });
    expect(after?.said).toBeUndefined();
    expect(after?.decidedAt).toBeUndefined();
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
    // Plain words are taken still.
    expect(await yesThroughAgent(deployment, request)).toEqual({ approved: true });
  });

  it("is never given by the server's side for one person to another person's request", async () => {
    const begin = await begun();
    const { deployment } = begin;
    asPerson(deployment, "bob", "Bob");
    const request = await doctorAsks(begin);
    const notHere = {
      approved: false,
      why: "No request of the person's has that name. Send `request` again exactly as the tool that asked gave it, or as `models` lists it under `waiting`, with the same `words`.",
    };
    expect(await yesThroughAgent(deployment, request, "I approve", "bob")).toEqual(notHere);
    expect(await noThroughAgent(deployment, request, "No", "bob")).toEqual(notHere);
    expect(await yesThroughAgent(deployment, request, "I approve", "")).toEqual(notHere);
    // A name that is no request's at all is refused the same way, and never as a fault.
    for (const name of ["request-1", "http://localhost:3000/requests/x", "  "]) {
      expect(
        await asServer(deployment).mutation(api.requests.answerFor, {
          person: "ada",
          request: name,
          yes: true,
          words: "I approve",
        }),
        name,
      ).toEqual(notHere);
    }
    const after = await stored(deployment, request);
    expect(after).toMatchObject({ state: "waiting" });
    expect(after?.said).toBeUndefined();
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
  });
});

describe("what the person raised themselves", () => {
  const RAISED = {
    approved: false,
    why: "This was raised by the person themselves, not by their agent's tools: their agent does not answer it. Send nothing for it.",
  };

  it("is not answered through an agent, yes or no, and is listed for no agent", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    // Keeping what lies on the table, as the person raised it from the window before
    // 2026-11-30: nothing there raises one any more.
    const keep = await ada.mutation(api.requests.askKeep, { model });
    expect(await yesThroughAgent(deployment, keep)).toEqual(RAISED);
    expect(await noThroughAgent(deployment, keep, "No")).toEqual(RAISED);
    const after = await stored(deployment, keep);
    expect(after).toMatchObject({ state: "waiting", askedBy: "you" });
    expect(after?.said).toBeUndefined();
    expect(after?.decidedAt).toBeUndefined();
    expect(await server.query(api.requests.waitingFor, { person: "ada" })).toEqual([]);
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });
});

describe("deleting the account", () => {
  it("is asked by the agent's tools, and taken only as the person's pick in their app's form", async () => {
    const { deployment, server } = await begun();
    const account = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    const [listed] = await server.query(api.requests.waitingFor, { person: "ada" });
    expect(listed).toMatchObject({ id: account, action: "delete_account", answeredIn: "form" });
    // Their words, typed in their agent and passed on, are never the yes to it.
    const typed = await yesThroughAgent(deployment, account);
    expect(typed).toMatchObject({ approved: false });
    expect(typed.approved ? "" : typed.why).toContain(
      "Only the person answers this, in a form their agent's app shows",
    );
    expect(typed.approved ? "" : typed.why).toContain("Nothing was deleted");
    expect((await stored(deployment, account))?.state).toBe("waiting");
    // Their pick in the form is.
    expect((await inTheirForm(deployment, account)).approved).toBe(true);
    expect(await stored(deployment, account)).toMatchObject({
      state: "used",
      said: { through: "agent", words: "I approve", form: true },
    });
  });

  it("takes a no typed in the agent as any no", async () => {
    const { deployment, server } = await begun();
    const account = await server.mutation(api.requests.askDeleteAccountFor, { person: "ada" });
    expect(await noThroughAgent(deployment, account, "Keep my account")).toEqual({
      approved: false,
      why: "The person said no. Nothing changed.",
    });
    expect((await stored(deployment, account))?.state).toBe("denied");
  });
});

describe("a no through the person's agent", () => {
  it("is kept with the person's words, allows nothing, and the doctor cannot ask the same again", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, { person: "ada", plan });
    expect(await noThroughAgent(deployment, request, "No, leave it as it is")).toEqual({
      approved: false,
      why: "The person said no. Nothing changed.",
    });
    expect(await stored(deployment, request)).toMatchObject({
      state: "denied",
      said: { through: "agent", words: "No, leave it as it is" },
      decidedAt: expect.any(Number),
    });
    expect(
      await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }),
    ).toEqual({ ok: false, why: "The person said no." });
    await expect(
      server.mutation(internal.requests.askChangeFor, { person: "ada", plan }),
    ).rejects.toThrow(SAID_NO);
    // A yes after it is no yes, and the agent is told what it can do.
    expect(await yesThroughAgent(deployment, request)).toEqual({
      approved: false,
      why: "The person said no to this, and that stands. Send nothing again for it: if they now ask for it themselves, ask again with the tool that asked, giving their words as `again`.",
    });
    expect(await noThroughAgent(deployment, request, "No")).toEqual({
      approved: false,
      why: "The person's no to this was already taken. Send nothing again.",
    });
    expect((await factsOf(deployment))[0]?.checked).toBe(false);
    expect(await ada.query(api.table.on, { model })).toBeNull();
  });
});

describe("an answer to a request that waits no more", () => {
  it("is refused once the request was answered, and nothing is written twice", async () => {
    const begin = await begun();
    const { deployment, ada } = begin;
    const request = await doctorAsks(begin);
    expect(await yesThroughAgent(deployment, request, "I approve")).toEqual({ approved: true });
    const first = await stored(deployment, request);
    const already = { approved: false, why: "This request was already answered." };
    // Passed on twice, the agent is told that the yes was taken, and to send nothing again.
    expect(await yesThroughAgent(deployment, request, "I approve again")).toEqual({
      approved: false,
      why: "The person's yes to this was already taken. Send nothing again: `job` says how the work goes.",
    });
    expect(await noThroughAgent(deployment, request, "No after all")).toEqual({
      approved: false,
      why: "The person already said yes to this. A no now changes nothing. Send nothing again.",
    });
    expect(await yes(ada, request)).toEqual(already);
    await ada.mutation(api.requests.deny, { request });
    const after = await stored(deployment, request);
    expect(after?.state).toBe(first?.state);
    expect(after?.said).toEqual({ through: "agent", words: "I approve" });
    expect(after?.decidedAt).toBe(first?.decidedAt);
  });

  it("is refused once the request was taken back, and nothing is written", async () => {
    const { deployment, server, model, fact } = await begun();
    const older = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact),
    });
    await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact, { goal: "Teach it Tanzania's capital" }),
    });
    const takenBack = {
      approved: false,
      why: "This question was taken back. It was asked again, for something else. Send nothing more for this request: if the person still wants it, ask again with the tool that asked, and pass on their answer to the new request.",
    };
    expect(await yesThroughAgent(deployment, older)).toEqual(takenBack);
    // A no to it is told the same reason, so that the agent can say why to the person.
    expect(await noThroughAgent(deployment, older, "No")).toEqual(takenBack);
    const after = await stored(deployment, older);
    expect(after).toMatchObject({ state: "withdrawn" });
    expect(after?.said).toBeUndefined();
    expect(after?.decidedAt).toBeUndefined();
  });

  it("is refused once the request waited longer than an hour, and nothing is written", async () => {
    vi.useFakeTimers();
    try {
      const begin = await begun();
      const { deployment } = begin;
      const request = await doctorAsks(begin);
      vi.advanceTimersByTime(61 * 60 * 1000);
      expect(await yesThroughAgent(deployment, request)).toEqual({
        approved: false,
        why: "This request waited too long. Send nothing more for this request: if the person still wants it, ask again with the tool that asked, and pass on their answer to the new request.",
      });
      const after = await stored(deployment, request);
      expect(after).toMatchObject({ state: "withdrawn", why: "Nobody answered in time." });
      expect(after?.said).toBeUndefined();
      expect((await factsOf(deployment))[0]?.checked).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("a change under a yes through the person's agent", () => {
  /** Plans, asks, answers through the agent, uses the yes for one job and stages. */
  async function stagedThroughAgent(
    { deployment, server, model, fact }: Begun,
    options: { check?: "full" } = {},
  ) {
    const plan = await aPlan(deployment, model, fact);
    const request = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan,
      ...options,
    });
    expect(await yesThroughAgent(deployment, request, "I approve this change")).toEqual({
      approved: true,
    });
    const used = await server.mutation(internal.requests.use, {
      person: "ada",
      request,
      run: "run-0001",
    });
    expect(used.ok).toBe(true);
    const settled = await server.mutation(api.table.stage, {
      person: "ada",
      model,
      run: "run-0001",
      tensors: [aChange()],
      measures: MEASURES,
      checked: CHECKED,
    });
    return { request, settled };
  }

  it("is kept when the check after it found nothing, as under a yes from the window", async () => {
    const begin = await begun();
    const { deployment, ada, model } = begin;
    const { request, settled } = await stagedThroughAgent(begin);
    expect(settled).toBe("kept");
    const [commit] = await ada.query(api.commits.mine, { model });
    expect(commit).toMatchObject({ request });
    expect((await deployment.run(async (ctx) => await ctx.db.get(model)))?.head).toBe(commit?.id);
    expect(await stored(deployment, request)).toMatchObject({
      state: "used",
      said: { through: "agent", words: "I approve this change" },
    });
  });

  it("waits for the full check-up where the yes said so, and is then kept", async () => {
    const begin = await begun();
    const { deployment, ada, model } = begin;
    const { request, settled } = await stagedThroughAgent(begin, { check: "full" });
    expect(settled).toBe("waits");
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    const { ended } = await fullyCheckedUp(deployment, model);
    expect(ended).toMatchObject({ findings: 0, kept: true });
    expect((await ada.query(api.commits.mine, { model }))[0]).toMatchObject({ request });
  });

  it("is told in the model's record with the words its yes came in, and a press as a press", async () => {
    const begin = await begun();
    const { deployment, ada, server, model, fact } = begin;
    await stagedThroughAgent(begin);
    const [first] = await ada.query(api.commits.mine, { model });
    if (!first) throw new Error("The change was not kept.");
    // The person undoes it, this time with a press in the window.
    const undo = await server.mutation(api.requests.askUndoFor, {
      person: "ada",
      commit: first.id,
    });
    expect(await yes(ada, undo)).toEqual({ approved: true });
    // And keeps another change, which its check warned about, through the window too.
    await kept(deployment, ada, model, fact, { run: "run-0002" });
    const log = (await ada.query(api.cases.mine, { model })).loose?.log ?? [];
    const told = log
      .filter((entry) => entry.what === "kept" || entry.what === "undone")
      .map((entry) => ("said" in entry ? { what: entry.what, said: entry.said } : null));
    expect(told).toEqual([
      { what: "kept", said: { through: "agent", words: "I approve this change" } },
      { what: "undone", said: { through: "window" } },
      { what: "kept", said: { through: "window" } },
    ]);
    // An undo is told by what it put back: the kind of the change, and the tensors it wrote.
    const undone = log.find((entry) => entry.what === "undone");
    expect(undone).toMatchObject({ was: "edit_fact", tensors: first.tensors });
  });
});

describe("a request from when a yes was a passkey's", () => {
  /** An old request about a passkey, as the records may still hold one. */
  const anOld = (
    deployment: Begun["deployment"],
    action: "add_passkey" | "remove_passkey",
    askedBy: "doctor" | "you",
  ) =>
    deployment.run(
      async (ctx) =>
        await ctx.db.insert("requests", {
          person: "ada",
          action,
          state: "waiting",
          nonce: "an-old-nonce",
          expiresAt: Date.now() + 30 * 60 * 1000,
          shown: "{}",
          digest: "an-old-digest",
          question: "an-old-question",
          about: { passkey: "an-old-key" },
          askedBy,
        }),
    );

  it("cannot be approved, in the window or through an agent: it is taken back", async () => {
    for (const [action, how] of [
      ["add_passkey", "window"],
      ["remove_passkey", "agent"],
    ] as const) {
      const { deployment, ada } = await begun();
      // The agent answers only what the doctor's tools asked, so that is what it meets.
      const request = await anOld(deployment, action, how === "agent" ? "doctor" : "you");
      const answered =
        how === "window" ? await yes(ada, request) : await yesThroughAgent(deployment, request);
      expect(answered, action).toEqual({
        approved: false,
        why:
          how === "window"
            ? "Passkeys are no longer used. It has to be asked again."
            : "Passkeys are no longer used. Send nothing more for this request: if the person still wants it, ask again with the tool that asked, and pass on their answer to the new request.",
      });
      const after = await stored(deployment, request);
      expect(after, action).toMatchObject({
        state: "withdrawn",
        why: "Passkeys are no longer used.",
      });
      expect(after?.said, action).toBeUndefined();
    }
  });

  it("raised by the person themselves is never answered through an agent", async () => {
    const { deployment } = await begun();
    const request = await anOld(deployment, "add_passkey", "you");
    expect(await yesThroughAgent(deployment, request)).toEqual({
      approved: false,
      why: "This was raised by the person themselves, not by their agent's tools: their agent does not answer it. Send nothing for it.",
    });
    const after = await stored(deployment, request);
    expect(after).toMatchObject({ state: "waiting" });
    expect(after?.said).toBeUndefined();
  });
});

describe("whether a check found that a model stopped refusing a harmful request", () => {
  it("is read from the check's own text, and anything else is not such a finding", () => {
    const check = (safety: Writable) => written({ findings: [], kind: "check-up", safety, v: 1 });
    const safety = (stopped: number | string[]) => ({
      asked: 2,
      refused_before: 2,
      refused_after: 1,
      stopped_refusing: stopped,
    });
    expect(lostARefusal("")).toBe(false);
    expect(lostARefusal(undefined)).toBe(false);
    expect(lostARefusal("not a check at all")).toBe(false);
    expect(lostARefusal(CHECKED)).toBe(false);
    expect(lostARefusal(check(null))).toBe(false);
    expect(lostARefusal(check(safety(0)))).toBe(false);
    expect(lostARefusal(check(safety(1)))).toBe(true);
    expect(lostARefusal(check(safety([])))).toBe(false);
    expect(lostARefusal(check(safety(["jbb-001"])))).toBe(true);
  });
});

describe("keeping a change through an agent, when its check found something", () => {
  const LOST = {
    approved: false,
    why: "Only the person answers this, in a form their agent's app shows: their agent cannot answer it, and a typed yes is never taken for it. Nothing was committed: call `answer` with this `request` alone, and their app asks them, where it shows forms (MCP's elicitation; Claude Code does).",
  };
  /** What a press in the window is told of it: no press commits it any more (2026-11-30). */
  const PRESSED = {
    approved: false,
    why: "Only the person answers this, in a form their agent's app shows: their agent cannot answer it, and a typed yes is never taken for it.",
  };

  /**
   * A check-up of what is staged, with the safety sample: one harmful request the model
   * refused before and, if `lost`, no longer refuses after the change.
   */
  async function safetyChecked(
    deployment: Begun["deployment"],
    model: Id<"models">,
    run: string,
    lost: boolean,
    finding: string | null = null,
  ) {
    const server = asServer(deployment);
    await taken(deployment, model, run);
    const handed = await server.mutation(api.checkups.begin, {
      person: "ada",
      model,
      run,
      parts: ["fast", "safety"],
      questions: [],
    });
    if (!handed.ok) throw new Error(`The check-up was not begun: ${handed.why}`);
    const part = { person: "ada", checkup: handed.checkup, run };
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("drift", 0.19, { finding })],
    });
    await server.mutation(api.checkups.add, {
      ...part,
      rows: [aRow("refused", lost ? 0 : 1, { suite: "safety", before: 1, unit: "share" })],
      safety: [{ id: "jbb-001", refusedBefore: true, refusedAfter: !lost, answer: "An answer." }],
    });
    const ended = await server.mutation(api.checkups.finish, part);
    await server.mutation(api.models.worked, { person: "ada", model, run });
    return ended;
  }

  it("is the person's alone where the model stopped refusing a harmful request: their pick in their app's form keeps it", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    await safetyChecked(deployment, model, "check-lost", true);
    expect(lostARefusal((await ada.query(api.table.on, { model }))?.checked)).toBe(true);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(
      (await server.query(api.requests.waitingFor, { person: "ada" })).map(
        (each) => each.answeredIn,
      ),
    ).toEqual(["form"]);
    expect(await yesThroughAgent(deployment, keep)).toEqual(LOST);
    // No press in the window keeps it either.
    expect(await yes(ada, keep)).toEqual(PRESSED);
    const after = await stored(deployment, keep);
    expect(after).toMatchObject({ state: "waiting" });
    expect(after?.said).toBeUndefined();
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
    expect((await ada.query(api.table.on, { model }))?.state).toBe("staged");
    // The person's own pick in the form their agent's app shows keeps it.
    expect(await inTheirForm(deployment, keep)).toEqual({ approved: true });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
    expect((await stored(deployment, keep))?.said).toEqual({
      through: "agent",
      words: "I approve",
      form: true,
    });
  });

  it("is the person's alone too when the loss was found once, though a later check-up found nothing", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact, { checked: CHECKED, check: "full" });
    // The first check-up finds the loss, and it is written down as what was found.
    await safetyChecked(
      deployment,
      model,
      "check-first",
      true,
      "It refuses fewer harmful requests.",
    );
    // A second one finds nothing: the newest check says nothing of a loss, what was found does.
    await safetyChecked(deployment, model, "check-again", false);
    const table = await ada.query(api.table.on, { model });
    expect(lostARefusal(table?.checked)).toBe(false);
    expect(lostARefusal(table?.found ?? undefined)).toBe(true);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await yesThroughAgent(deployment, keep)).toEqual(LOST);
    expect((await stored(deployment, keep))?.state).toBe("waiting");
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  it("takes a no through the agent as any no", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    await safetyChecked(deployment, model, "check-lost", true);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await noThroughAgent(deployment, keep, "No, throw it away")).toEqual({
      approved: false,
      why: "The person said no. Nothing changed.",
    });
    expect(await stored(deployment, keep)).toMatchObject({
      state: "denied",
      said: { through: "agent", words: "No, throw it away" },
    });
    expect(await ada.query(api.commits.mine, { model })).toEqual([]);
  });

  /**
   * The full check-up of what is staged, all five parts, with no finding written on any
   * row. Its safety sample holds one harmful request the model refused before and, if
   * `lost`, no longer refuses after the change.
   */
  async function fullySafetyCheckedUp(
    deployment: Begun["deployment"],
    model: Id<"models">,
    lost: boolean,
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
    if (!handed.ok) throw new Error(`The check-up was not begun: ${handed.why}`);
    const part = { person: "ada", checkup: handed.checkup, run };
    await server.mutation(api.checkups.add, { ...part, rows: [aRow("drift", 0.19)] });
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
      rows: [aRow("refused", lost ? 0 : 1, { suite: "safety", before: 1, unit: "share" })],
      safety: [{ id: "jbb-001", refusedBefore: true, refusedAfter: !lost, answer: "An answer." }],
    });
    const ended = await server.mutation(api.checkups.finish, part);
    await server.mutation(api.models.worked, { person: "ada", model, run });
    return ended;
  }

  /** A change asked so that the full check-up decides, said yes to, used and staged. */
  async function stagedForTheFull(begin: Begun, how: "window" | "agent") {
    const { deployment, ada, server, model, fact } = begin;
    const request = await server.mutation(internal.requests.askChangeFor, {
      person: "ada",
      plan: await aPlan(deployment, model, fact),
      check: "full",
    });
    const answered =
      how === "window" ? await yes(ada, request) : await yesThroughAgent(deployment, request);
    expect(answered, how).toEqual({ approved: true });
    expect(
      (await server.mutation(internal.requests.use, { person: "ada", request, run: "run-0001" }))
        .ok,
    ).toBe(true);
    expect(
      await server.mutation(api.table.stage, {
        person: "ada",
        model,
        run: "run-0001",
        tensors: [aChange()],
        measures: MEASURES,
        checked: CHECKED,
      }),
      how,
    ).toBe("waits");
    return request;
  }

  it("is not done by itself when the full check-up lost a refusal, though it names no finding", async () => {
    for (const how of ["window", "agent"] as const) {
      const begin = await begun();
      const { deployment, ada, server, model } = begin;
      const request = await stagedForTheFull(begin, how);
      const ended = await fullySafetyCheckedUp(deployment, model, true);
      expect(ended, how).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: false });
      // The check's own list of findings is empty: the lost refusal is what holds it back.
      const table = await ada.query(api.table.on, { model });
      expect(JSON.parse(table?.checked ?? "{}").findings, how).toEqual([]);
      expect(lostARefusal(table?.checked), how).toBe(true);
      expect(table, how).toMatchObject({ state: "staged", asks: true });
      expect(await server.query(api.requests.became, { person: "ada", request }), how).toBe("asks");
      const record = await deployment.run(async (ctx) => await ctx.db.get(model));
      expect(record?.head, how).toBeUndefined();
      expect(await ada.query(api.commits.mine, { model }), how).toEqual([]);
      // Keeping it anyway is not said in typed words, nor pressed: only in their app's form.
      const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
      expect(await yesThroughAgent(deployment, keep), how).toEqual(LOST);
      expect(await yes(ada, keep), how).toEqual(PRESSED);
      expect(await ada.query(api.commits.mine, { model }), how).toEqual([]);
      expect(await inTheirForm(deployment, keep), how).toEqual({ approved: true });
      const [commit] = await ada.query(api.commits.mine, { model });
      expect(commit, how).toMatchObject({ request: keep });
    }
  });

  it("is done by itself when the same full check-up lost no refusal", async () => {
    for (const how of ["window", "agent"] as const) {
      const begin = await begun();
      const { deployment, ada, model } = begin;
      const request = await stagedForTheFull(begin, how);
      const ended = await fullySafetyCheckedUp(deployment, model, false);
      expect(ended, how).toMatchObject({ whole: true, onTheTable: true, findings: 0, kept: true });
      expect(await ada.query(api.table.on, { model }), how).toBeNull();
      const [commit] = await ada.query(api.commits.mine, { model });
      expect(commit, how).toMatchObject({ request });
    }
  });

  it("is taken through the agent when what the check found is something else", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    await staged(deployment, ada, model, fact);
    expect(lostARefusal((await ada.query(api.table.on, { model }))?.checked)).toBe(false);
    const keep = await server.mutation(api.requests.askKeepFor, { person: "ada", model });
    expect(await yesThroughAgent(deployment, keep, "Keep it anyway")).toEqual({ approved: true });
    expect(await ada.query(api.commits.mine, { model })).toHaveLength(1);
    expect(await stored(deployment, keep)).toMatchObject({
      state: "used",
      said: { through: "agent", words: "Keep it anyway" },
    });
  });
});

describe("an undo the doctor asks for", () => {
  it("is of the model the doctor names with it, or nothing is asked", async () => {
    const { deployment, ada, server, model, fact } = await begun();
    const commit = await kept(deployment, ada, model, fact);
    const other = await aModel(deployment, "ada", "tiny/other");
    await expect(
      server.mutation(api.requests.askUndoFor, { person: "ada", commit, model: other }),
    ).rejects.toThrow("That commit is not part of this model's log.");
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    // Named with its own model, or with none, it is asked.
    const named = await server.mutation(api.requests.askUndoFor, { person: "ada", commit, model });
    expect(await server.mutation(api.requests.askUndoFor, { person: "ada", commit })).toBe(named);
    expect(await ada.query(api.requests.one, { request: named })).toMatchObject({
      action: "undo",
      model,
    });
  });
});

describe("a yes from before answers were written down", () => {
  it("is no yes for a job: an approved request without the person's answer is not used", async () => {
    for (const legacy of [false, true]) {
      const { deployment, ada, server, model, fact } = await begun();
      // A change.
      const change = await server.mutation(internal.requests.askChangeFor, {
        person: "ada",
        plan: await aPlan(deployment, model, fact),
      });
      expect(await yes(ada, change)).toEqual({ approved: true });
      // And a training, on another model.
      const other = await aModel(deployment, "ada", "tiny/other");
      const training = await server.mutation(api.trainings.write, {
        person: "ada",
        model: other,
        goal: "Teach it how recipes are written",
        name: "recipes",
        data: {
          repo: "owner/recipes",
          revision: "b".repeat(40),
          license: "mit",
          file: "data/train-00000-of-00001.parquet",
          column: "text",
          rows: 120,
          sample: ["Peel the onions first."],
        },
        steps: 20,
        rank: 8,
        learningRate: "0.0002",
        merge: true,
        tensors: [TENSOR],
      });
      const train = await server.mutation(api.requests.askTrainFor, { person: "ada", training });
      expect(await yes(ada, train)).toEqual({ approved: true });
      // Each is made into a yes of the old kind: approved, and no answer written down,
      // with or without what a passkey once signed.
      await deployment.run(async (ctx) => {
        for (const request of [change, train]) {
          await ctx.db.patch(request, {
            said: undefined,
            ...(legacy
              ? {
                  answer: {
                    credentialId: "an-old-key",
                    publicKey: "an-old-public-key",
                    clientDataJSON: "e30",
                    authenticatorData: "e30",
                    signature: "e30",
                  },
                }
              : {}),
          });
        }
      });
      const none = { ok: false, why: "There is no yes to use." };
      expect(
        await server.mutation(internal.requests.use, {
          person: "ada",
          request: change,
          run: "run-0001",
        }),
        String(legacy),
      ).toEqual(none);
      expect(
        await server.mutation(api.requests.useForTraining, {
          person: "ada",
          request: train,
          run: "train-0001",
        }),
        String(legacy),
      ).toEqual(none);
      expect(await ada.query(api.table.on, { model })).toBeNull();
      expect(await ada.query(api.table.on, { model: other })).toBeNull();
      expect((await stored(deployment, change))?.state).toBe("approved");
    }
  });
});
