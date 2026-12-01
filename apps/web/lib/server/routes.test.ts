// Who may call the routes that act for the signed-in person: only the window itself, for
// the person who is signed in to it.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { getFunctionName } from "convex/server";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/server/auth", () => ({ auth: vi.fn() }));
vi.mock("@/lib/server/origin", () => import("./origin"));
vi.mock("@/lib/server/wake", () => ({ cleanUpAfter: vi.fn(async () => undefined) }));

const { auth } = await import("@/lib/server/auth");
const wake = await import("@/lib/server/wake");
const afterYesRoute = await import("../../app/api/after-yes/route");

const SITE = "http://localhost:3000";

/** The person signed in to this browser, as Convex answers for them, or nobody. */
function signedIn(person: string | null) {
  const asked: string[] = [];
  vi.mocked(auth).mockReturnValue({
    fetchAuthQuery: vi.fn(async (reference: never) => {
      const name = getFunctionName(reference);
      asked.push(name);
      if (person === null) throw new Error("Sign in first.");
      return { id: person };
    }),
  } as never);
  return asked;
}

function posted(path: string, body: unknown, origin: string | null = SITE) {
  return new Request(`${SITE}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...(origin ? { origin } : {}) },
    body: JSON.stringify(body),
  });
}

beforeEach(() => {
  vi.mocked(wake.cleanUpAfter).mockClear();
});

describe("what the app does after a yes that removed something", () => {
  it("starts the clean-up for the signed-in person, also while their account is being deleted, and does nothing more", async () => {
    const asked = signedIn("ada");
    const answer = await afterYesRoute.POST(posted("/api/after-yes", {}));
    expect(answer.status).toBe(204);
    // Asked with the one function that still answers a leaving person, and says only who.
    expect(asked).toEqual(["people:leaving"]);
    expect(vi.mocked(wake.cleanUpAfter).mock.calls).toEqual([["ada"]]);
    // A thin start: what is done is the job's (workflows/clean-up.ts), not the route's.
    const route = readFileSync(
      join(import.meta.dirname, "../../app/api/after-yes/route.ts"),
      "utf8",
    );
    expect(route).not.toMatch(/cancelLeftJobs|forgetOwed|lib\/server\/gpu/);
  });

  it("says so where the clean-up could not be started", async () => {
    signedIn("ada");
    vi.mocked(wake.cleanUpAfter).mockRejectedValueOnce(new Error("The workflows are down."));
    vi.spyOn(console, "error").mockImplementationOnce(() => undefined);
    expect((await afterYesRoute.POST(posted("/api/after-yes", {}))).status).toBe(503);
  });

  it("is refused to another site, and to nobody signed in", async () => {
    signedIn("ada");
    expect(
      (await afterYesRoute.POST(posted("/api/after-yes", {}, "https://elsewhere.example"))).status,
    ).toBe(403);
    signedIn(null);
    expect((await afterYesRoute.POST(posted("/api/after-yes", {}))).status).toBe(401);
    expect(wake.cleanUpAfter).not.toHaveBeenCalled();
  });
});

describe("who raises a posting", () => {
  const source = (path: string) => readFileSync(join(import.meta.dirname, path), "utf8");

  it("the door's tool asks as the doctor, always, and no route of the window asks it", () => {
    const doctor = source("doctor.ts");
    expect(doctor).toContain("api.requests.askPublishFor");
    // It asks first whether the model can be posted at all, before the token is fetched.
    const first = doctor.indexOf("api.requests.whyNotPostedFor");
    expect(first).toBeGreaterThan(0);
    expect(first).toBeLessThan(doctor.indexOf("api.huggingFace.tokenFor", first));
    const routes = (
      readdirSync(join(import.meta.dirname, "../../app/api"), {
        recursive: true,
      }) as string[]
    ).filter((file) => file.endsWith(".ts"));
    for (const route of routes) {
      expect(source(`../../app/api/${route}`), route).not.toMatch(/askPublish/);
    }
  });
});

describe("the job that posts", () => {
  const job = readFileSync(join(import.meta.dirname, "../../workflows/publish.ts"), "utf8");

  /** Each step of the job: its name, what it takes, what it answers, and its body. */
  function steps() {
    const found = [];
    for (const chunk of job.split("\nasync function ").slice(1)) {
      const step = chunk.indexOf('"use step";');
      if (step < 0) continue;
      const head = chunk.slice(0, step);
      const end = chunk.indexOf("\n}\n");
      const open = head.indexOf("(");
      const close = head.lastIndexOf(")");
      found.push({
        name: head.slice(0, open),
        takes: head.slice(open + 1, close),
        answers: head.slice(close + 1),
        body: chunk.slice(step, end),
      });
    }
    return found;
  }

  it("never hands the person's token in or out of a step: it is fetched inside the one that uses it", () => {
    const all = steps();
    expect(all.map((each) => each.name)).toEqual([
      "standing",
      "tell",
      "spendTheYes",
      "post",
      "failed",
    ]);
    for (const each of all) {
      expect(`${each.takes} ${each.answers}`, each.name).not.toMatch(/token/i);
      expect(each.body, each.name).not.toMatch(/return[^;]*\btoken\b/);
    }
    const holding = all.filter((each) => /\btoken\b/.test(each.body ?? ""));
    expect(holding.map((each) => each.name)).toEqual(["post"]);
    // And the workflow itself never names it: the only token there is the hook's own name.
    const flow = job.slice(job.indexOf("export async function publish("));
    expect(flow.replace(/createHook<null>\(\{ token: `yes:[^`]*` \}\)/, "")).not.toMatch(
      /\btoken\b/,
    );
  });

  it("checks that the token's account is the one the person said yes to, before the engine is asked", () => {
    const post = steps().find((each) => each.name === "post")?.body ?? "";
    const named = post.indexOf("const name = await nameOf(token);");
    const checked = post.indexOf("if (name.toLowerCase() !== owner.toLowerCase()) {");
    expect(named).toBeGreaterThan(0);
    expect(checked).toBeGreaterThan(named);
    expect(checked).toBeLessThan(post.indexOf("await callEngineOrStarting("));
    expect(post).toContain('const owner = work.repo.split("/")[0] ?? "";');
  });

  it("opens a pull request only from that step, with the token fetched there, and holds the engine to `to`", () => {
    const post = steps().find((each) => each.name === "post")?.body ?? "";
    // The pull request's own way comes first in the step, and the plain push's check of the
    // account is the push's alone: a pull request goes to a repository of anyone's.
    expect(
      post.indexOf("await openPullRequest(job, run, work, work.pullRequest);"),
    ).toBeGreaterThan(0);
    expect(post.indexOf("await openPullRequest(")).toBeLessThan(post.indexOf("nameOf(token)"));
    expect(job.match(/openPullRequest\(/g)).toHaveLength(2);
    const helper = job.slice(
      job.indexOf("async function openPullRequest("),
      job.indexOf("\n}\n", job.indexOf("async function openPullRequest(")),
    );
    // It is no step of its own: it runs inside `post`, and takes and answers no token.
    expect(helper).not.toContain('"use step";');
    expect(helper.slice(0, helper.indexOf("{"))).not.toMatch(/token/i);
    expect(helper).toContain("const { token } = await convex.action(api.huggingFace.tokenFor");
    expect(helper).toContain("if (result.repo !== work.repo) {");
    expect(helper.indexOf("if (result.repo !== work.repo) {")).toBeLessThan(
      helper.indexOf("api.publications.opened"),
    );
  });
});

describe("the job that cleans up after a removal", () => {
  const job = readFileSync(join(import.meta.dirname, "../../workflows/clean-up.ts"), "utf8");
  const door = readFileSync(join(import.meta.dirname, "doctor.ts"), "utf8");

  it("claims the person's name before any step, so that a second start ends at once", () => {
    const flow = job.slice(job.indexOf("export async function cleanUp("));
    const claimed = flow.indexOf("if (await woken.getConflict()) return;");
    expect(claimed).toBeGreaterThan(0);
    expect(claimed).toBeLessThan(flow.indexOf("cancelJobs("));
    expect(claimed).toBeLessThan(flow.indexOf("forgetFiles("));
  });

  it("is started by the door after a yes that removed something, and is done nowhere else", () => {
    expect(door).toContain("await cleanUpAfter(person)");
    expect(door).not.toMatch(/cancelLeftJobs|forgetOwed/);
  });
});

describe("the job that checks a change", () => {
  const job = readFileSync(join(import.meta.dirname, "../../workflows/check-up.ts"), "utf8");
  const tests = readFileSync(join(import.meta.dirname, "../../workflows/tests.ts"), "utf8");
  const train = readFileSync(join(import.meta.dirname, "../../workflows/train.ts"), "utf8");

  it("runs the tests the records settled through the recipe's `show`, and hands back each output", () => {
    // The records settle which tests run, in which order: the job runs exactly those.
    expect(job).toContain("api.checkups.beginTestsFor");
    expect(job).toContain("tests: handed.tests,");
    // Each test's input goes to the engine as the records gave it, with whether it must
    // refuse, and what came back goes to the records in the same order.
    const from = tests.indexOf('"/show"', tests.indexOf("const found = await"));
    const asked = tests.slice(from, tests.indexOf("shownBack,", from));
    expect(asked).toContain(
      "inputs: handed.tests.map((each) => ({ ...each.asked, must_refuse: each.mustRefuse })),",
    );
    expect(asked).toContain("staged: handed.staged,");
    const at = tests.indexOf("api.checkups.add, {", from);
    expect(tests.slice(at, tests.indexOf("return written", at))).toContain("outputs,");
    // Nothing a failure says goes on where a test must refuse.
    expect(tests).toContain("if (refusing) throw new Error(NOT_RUN);");
  });

  it("runs a training's tests at once, by the job that staged it", () => {
    expect(train).toContain("api.checkups.beginForChange");
    expect(train).toContain("ran = await untilUp(() => testsOfChange(job, run, work));");
  });

  it("says plainly where no engine could be had for the work, and gives what it staged back", () => {
    // In its steps: the engine's refusal, or why none could be had, ends the training.
    expect(train).toContain(
      "if (error instanceof EngineRefused) return { refused: error.reason };",
    );
    // Said with the reason where its steps were refused, and where its tests found no engine.
    const said = "The training could not be finished: ";
    expect(train.split(said).length - 1).toBe(2);
    // In its tests: only that no engine could be had is said as it is, and what it staged is
    // taken back, where it still lies there under this job's own yes.
    expect(train).toContain("if (error instanceof EngineNotHad) return { refused: error.reason };");
    expect(train).toContain("if (table?.request !== job.request) return;");
    const refused = train.slice(
      train.indexOf('if (ran !== null && typeof ran === "object" && "refused" in ran) {'),
    );
    expect(refused.indexOf("await takeBack(job);")).toBeGreaterThan(0);
    expect(refused.indexOf("await takeBack(job);")).toBeLessThan(refused.indexOf(said));
  });
});
