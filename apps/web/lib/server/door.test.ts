// The door as the protocol's revision 2026-07-28 sees it, with what it serves beside the
// tools: the skills, the yes asked in the person's own app's form, and long work as a task.
// The records and the engine are made up here; the tools are the real ones.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join, relative, sep } from "node:path";
import type { Doctor } from "@lobotoroboto/tools";
import { NOT_THE_DOCTORS } from "@lobotoroboto/tools";
import { getFunctionName } from "convex/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SKILL_FILES } from "./skills.generated";

let doctor: Doctor;
// Whether the person has agreed to the rules of use as they stand, as the records tell the door.
let agreed = true;
// Whose the token is: a person's own agent, or LobotoRoboto's doctor for one model's change.
let kind: "agent" | "doctor" = "agent";
// What the door handed when it made the tools for a call.
const handed: unknown[][] = [];
vi.mock("@/lib/server/as-server", () => ({
  convexAsServer: async () => ({
    mutation: async (reference: never) =>
      getFunctionName(reference) === "agents:door"
        ? {
            person: "ada",
            agent: "g",
            name: "Claude Code",
            kind,
            model: kind === "doctor" ? "m1" : null,
            expiresAt: 4e9,
            agreed,
            ...(agreed ? {} : { notAgreed: "Agree to the rules of use first." }),
          }
        : null,
    query: async () => null,
    action: async () => null,
  }),
}));
vi.mock("@/lib/server/oauth", () => import("./oauth"));
vi.mock("@/lib/server/countersign", () => ({ countersignAfterAnswering: async () => {} }));
vi.mock("@/lib/server/form-state", () => import("./form-state"));
vi.mock("@/lib/server/skills.generated", () => import("./skills.generated"));
vi.mock("@/lib/server/doctor", () => ({
  theDoctor: (...args: unknown[]) => {
    handed.push(args);
    return doctor;
  },
}));
vi.mock("@/lib/server/engine", () => {
  class Fault extends Error {}
  class EngineStarting extends Error {
    constructor(
      readonly line: string,
      readonly short: string,
    ) {
      super(line);
    }
  }
  return { EngineFailed: Fault, EngineRefused: Fault, EngineStarting, EngineStopped: Fault };
});

const oauth = await import("./oauth");
const door = await import("../../app/api/mcp/route");

const SITE = "https://lobotoroboto.example";
const V = "2026-07-28";
const ACCESS = oauth.secret("lra_");
const SKILLS = join(import.meta.dirname, "../../../../skills");

type Caps = { tasks?: boolean; forms?: boolean };
// biome-ignore lint/suspicious/noExplicitAny: an answer of the door is JSON, read field by field
type Json = Record<string, any>;

/** One request on the revision 2026-07-28, as an agent's app sends it. */
async function rpc(method: string, params: Record<string, unknown>, caps: Caps = {}) {
  const name = (params.name ?? params.uri ?? params.taskId) as string | undefined;
  const answered = await door.POST(
    new Request(`${SITE}/api/mcp`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
        authorization: `Bearer ${ACCESS}`,
        "mcp-protocol-version": V,
        "mcp-method": method,
        ...(name ? { "mcp-name": name } : {}),
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method,
        params: {
          ...params,
          _meta: {
            "io.modelcontextprotocol/protocolVersion": V,
            "io.modelcontextprotocol/clientInfo": { name: "an app", version: "1" },
            "io.modelcontextprotocol/clientCapabilities": {
              ...(caps.forms ? { elicitation: { form: {} } } : {}),
              ...(caps.tasks ? { extensions: { "io.modelcontextprotocol/tasks": {} } } : {}),
            },
          },
        },
      }),
    }),
  );
  const body = await answered.text();
  return { status: answered.status, body: JSON.parse(body) as Json };
}

/** What a tool answered, read back from its text. */
const said = (result: Json) => JSON.parse(result.content[0].text);

/** The same, for a person who has not agreed to the rules of use as they stand, with forms. */
async function rpcNotAgreed(method: string, params: Record<string, unknown>) {
  agreed = false;
  try {
    return await rpc(method, params, { forms: true });
  } finally {
    agreed = true;
  }
}

const MODEL = {
  id: "m1",
  repo: "tiny/model",
  revision: "r",
  family: "llama",
  state: "ready" as const,
  line: "Ready.",
  work: null,
  files: [],
  overlays: [],
  layers: 4,
};

const TRAIN = {
  id: "request-1",
  action: "train",
  model: "tiny/model",
  shown: "",
  digest: "digest-of-the-text",
  answeredIn: "agent" as const,
};

/** Made-up records: what is asked is written down, and what is read is set by each test. */
function records() {
  const asked: unknown[][] = [];
  const now = {
    waiting: [TRAIN] as unknown[],
    requests: [] as unknown[],
    checkUp: null as unknown,
    gpu: null as unknown,
  };
  const made = {
    model: async () => MODEL,
    waiting: async () => now.waiting,
    requests: async () => now.requests,
    table: async () => null,
    gpu: async () => now.gpu,
    checkUp: async () => now.checkUp,
    publication: async () => null,
    answer: async (...args: unknown[]) => {
      asked.push(["answer", ...args]);
      return args[2] ? { approved: true } : { approved: false, why: "The person said no." };
    },
    askDeleteAccount: async (person: string) => {
      asked.push(["askDeleteAccount", person]);
      return "request-14";
    },
  };
  doctor = {
    records: made,
    jobs: {
      checkUp: async () => {
        asked.push(["checkUp"]);
        return true;
      },
    },
    // An engine whose GPU is still coming up.
    engine: {
      show: async () => {
        const { EngineStarting } = await import("@/lib/server/engine");
        throw new EngineStarting("A GPU is starting: Nvidia T4, $0.40 an hour.", "Starting a GPU");
      },
    },
    window: (path: string) => `${SITE}${path}`,
  } as unknown as Doctor;
  return { asked, now };
}

// The form's text comes from the records' own text of a request; here it is read as such.
vi.mock("@lobotoroboto/convex/shown", async (real) => ({
  ...(await real<typeof import("@lobotoroboto/convex/shown")>()),
  read: async () => ({
    action: "train",
    model: { repo: "tiny/model" },
    training: { aim: "teach", data: { repo: "Salesforce/wikitext", rows: 100 }, merge: true },
  }),
}));

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SITE_URL", `${SITE}/`);
  // A made-up key for signing the form's state.
  vi.stubEnv("FORM_STATE_KEY", Buffer.alloc(32, 7).toString("base64url"));
});

/** A form's state as the door mints it for a request, by asking it once in a form. */
async function minted(request = "request-1"): Promise<string> {
  const asked = await rpc(
    "tools/call",
    { name: "answer", arguments: { request } },
    { forms: true },
  );
  const state = asked.body.result?.requestState;
  if (typeof state !== "string") throw new Error(`No form's state: ${JSON.stringify(asked.body)}`);
  return state;
}

describe("the revisions it speaks", () => {
  it("says on 2026-07-28 that it serves skills and tasks", async () => {
    const { body } = await rpc("server/discover", {});
    expect(body.result.supportedVersions).toContain(V);
    expect(Object.keys(body.result.capabilities.extensions).sort()).toEqual([
      "io.modelcontextprotocol/skills",
      "io.modelcontextprotocol/tasks",
    ]);
  });

  it("still opens for an app that speaks the revision before, with no task and no form", async () => {
    records();
    const answered = await door.POST(
      new Request(`${SITE}/api/mcp`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          accept: "application/json, text/event-stream",
          authorization: `Bearer ${ACCESS}`,
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "initialize",
          params: {
            protocolVersion: "2025-11-25",
            capabilities: { elicitation: {} },
            clientInfo: { name: "an older app", version: "1" },
          },
        }),
      }),
    );
    expect(answered.status).toBe(200);
    const text = await answered.text();
    expect(text).toContain('"protocolVersion":"2025-11-25"');
    expect(text).toContain('"name":"lobotoroboto"');
    expect(text).toContain('"title":"LobotoRoboto"');
  });

  it("marks as reaching the open world only the tools that go to Hugging Face as they run", async () => {
    records();
    const { body } = await rpc("tools/list", {});
    const open = (body.result.tools as { name: string; annotations: { openWorldHint: boolean } }[])
      .filter((each) => each.annotations.openWorldHint)
      .map((each) => each.name)
      .sort();
    expect(open).toEqual(["examine", "push", "search"]);
  });
});

describe("the skills", () => {
  const onDisk = Object.fromEntries(
    readdirSync(SKILLS).map((name) => [name, readFileSync(join(SKILLS, name, "SKILL.md"))]),
  );

  it("are the four folders of skills/, each an Agent Skill named as its folder", () => {
    expect(Object.keys(onDisk).sort()).toEqual(["check-up", "examine", "operate", "train"]);
    for (const [name, bytes] of Object.entries(onDisk)) {
      const head = bytes.toString("utf8").match(/^---\n([\s\S]*?)\n---\n/)?.[1] ?? "";
      expect(head, name).toContain(`name: ${name}\n`);
      expect(name).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
      const description = head.match(/^description: "(.*)"$/m)?.[1] ?? "";
      expect(description.length, name).toBeGreaterThan(0);
      expect(description.length, name).toBeLessThanOrEqual(1_024);
      // A skill names the tools of the server as a person adds it: `lobotoroboto`.
      expect(head, name).not.toContain("mcp__plugin_");
    }
  });

  it("are listed and handed out as the very bytes of the repository's files", async () => {
    const listed = await rpc("skills/list", {});
    const skills = listed.body.result.skills as Json[];
    const names = skills.map((each) => each.frontmatter.name);
    expect(names.sort()).toEqual(Object.keys(onDisk).sort());
    for (const skill of skills) {
      const name = skill.frontmatter.name as string;
      const bytes = onDisk[name] as Buffer;
      const sha = createHash("sha256").update(bytes).digest("hex");
      // Its entry: the frontmatter as written, and one file, with its digest and size.
      expect(skill.uri).toBe(`skill://${name}/SKILL.md`);
      expect(skill.frontmatter.description.length).toBeGreaterThan(0);
      // Its files: SKILL.md, and any beside it, each with its digest and size.
      const folder = join(SKILLS, name);
      const besides = readdirSync(folder, { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile())
        .map((entry) => join(entry.parentPath, entry.name))
        .filter((path) => path !== join(folder, "SKILL.md"))
        .map((path) => {
          const held = readFileSync(path);
          return {
            uri: `skill://${name}/${relative(folder, path).split(sep).join("/")}`,
            digest: `sha256:${createHash("sha256").update(held).digest("hex")}`,
            size: held.length,
          };
        });
      const byUri = (a: { uri: string }, b: { uri: string }) => (a.uri < b.uri ? -1 : 1);
      expect([...(skill.resources as { uri: string }[])].sort(byUri)).toEqual(
        [{ uri: skill.uri, digest: `sha256:${sha}`, size: bytes.length }, ...besides].sort(byUri),
      );
      const got = await rpc("skills/get", { uri: skill.uri });
      expect(got.body.result.skill).toEqual(skill);
      // And the file itself, read as a resource: the very bytes of the repository's file.
      const read = await rpc("resources/read", { uri: skill.uri });
      const [contents] = read.body.result.contents;
      expect(Buffer.from(contents.text, "utf8").equals(bytes), name).toBe(true);
    }
  });
});

describe("the recipes", () => {
  it("are not served: no example ships, and each skill is its SKILL.md alone", () => {
    expect(Object.keys(SKILL_FILES).sort()).toEqual(
      ["check-up", "examine", "operate", "train"].map((name) => `${name}/SKILL.md`),
    );
  });
});

describe("what a model made, handed to be seen", () => {
  it("hands a picture as MCP image content after its text, with a line naming it", async () => {
    records();
    Object.assign(doctor.records, {
      recipeOf: async () => ({ text: "def open(model): ...", sha256: "e".repeat(64) }),
      recordLook: async () => undefined,
    });
    (doctor as unknown as { engine: unknown }).engine = {
      show: async () => ({
        outputs: [{ input: "a red bird", before: { picture: true, output: "aGVsbG8=" } }],
      }),
    };
    const answered = await rpc("tools/call", {
      name: "examine",
      arguments: { model: "tiny/model", input: "a red bird" },
    });
    const content = answered.body.result.content as Json[];
    expect(JSON.parse(content[0]?.text)).toMatchObject({ asked: true, picture: true });
    expect(content.slice(1)).toEqual([
      { type: "text", text: "What it made:" },
      { type: "image", data: "aGVsbG8=", mimeType: "image/jpeg" },
    ]);
  });
});

describe("the yes in the person's own app's form", () => {
  it("is asked as a form, and what the person picked reaches the records, marked so", async () => {
    const { asked } = records();
    const first = await rpc(
      "tools/call",
      { name: "answer", arguments: { request: "request-1", approve: true, words: "ok" } },
      { forms: true },
    );
    const result = first.body.result;
    expect(result.resultType).toBe("input_required");
    const form = result.inputRequests.yes;
    expect(form.method).toBe("elicitation/create");
    expect(form.params.message).toContain(
      'Teach tiny/model from the data set "Salesforce/wikitext"',
    );
    expect(form.params.message).toContain("your agent cannot");
    // Its state is signed by the door: not the digest itself, which anyone could write.
    expect(result.requestState).toMatch(/^v1\./);
    // What the agent sent is not an answer: nothing reached the records.
    expect(asked).toEqual([]);

    const second = await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1", approve: true, words: "ok" },
        inputResponses: { yes: { action: "accept", content: { answer: "yes" } } },
        requestState: result.requestState,
      },
      { forms: true },
    );
    expect(said(second.body.result)).toMatchObject({ answered: "yes" });
    expect(asked).toEqual([
      [
        "answer",
        "ada",
        "request-1",
        true,
        "I approve",
        "Claude Code",
        { shown: "digest-of-the-text" },
      ],
    ]);
  });

  it("takes nothing where the person closed the form, and no typed yes for what is theirs alone", async () => {
    const { asked, now } = records();
    const closed = await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1" },
        inputResponses: { yes: { action: "decline" } },
        requestState: await minted(),
      },
      { forms: true },
    );
    expect(said(closed.body.result)).toMatchObject({ answered: "not" });
    // What is the person's alone (2026-11-30) is asked in the form as well...
    now.waiting = [{ ...TRAIN, action: "keep", answeredIn: "form" }];
    const asking = await rpc(
      "tools/call",
      { name: "answer", arguments: { request: "request-1" } },
      { forms: true },
    );
    expect(asking.body.result.resultType).toBe("input_required");
    // ...and where it comes back closed, a typed yes is not taken, and nothing reaches the
    // records: the agent is told so, and which apps ask.
    const typed = await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1", approve: true, words: "I approve" },
        inputResponses: { yes: { action: "cancel" } },
        requestState: await minted(),
      },
      { forms: true },
    );
    expect(said(typed.body.result)).toMatchObject({
      answered: "not",
      why: expect.stringContaining("Nothing was committed."),
    });
    expect(asked).toEqual([]);
    // A typed no is the person's no all the same.
    await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1", approve: false, words: "No, throw it away" },
        inputResponses: { yes: { action: "cancel" } },
        requestState: await minted(),
      },
      { forms: true },
    );
    expect(asked).toEqual([
      ["answer", "ada", "request-1", false, "No, throw it away", "Claude Code"],
    ]);
  });

  it("lets a person who has not agreed to the rules delete their account through their agent, and nothing else", async () => {
    const { asked, now } = records();
    now.waiting = [{ ...TRAIN, action: "delete_account", model: null, answeredIn: "form" }];
    // The door holds every other tool back until they agree.
    const held = await rpcNotAgreed("tools/call", { name: "models", arguments: {} });
    expect(held.body.result.isError).toBe(true);
    // Asking to delete it, and passing on their pick in the form, go through.
    const asking = await rpcNotAgreed("tools/call", {
      name: "remove",
      arguments: { account: true },
    });
    expect(asking.body.result.isError).not.toBe(true);
    expect(said(asking.body.result)).toMatchObject({ asked: true, request: "request-14" });
    const picked = await rpcNotAgreed("tools/call", {
      name: "answer",
      arguments: { request: "request-1" },
      inputResponses: { yes: { action: "accept", content: { answer: "yes" } } },
      requestState: await minted(),
    });
    expect(said(picked.body.result)).toMatchObject({ answered: "yes" });
    expect(asked).toEqual([
      ["askDeleteAccount", "ada"],
      [
        "answer",
        "ada",
        "request-1",
        true,
        "I approve",
        "Claude Code",
        { shown: "digest-of-the-text" },
      ],
    ]);
  });

  it("takes the typed yes, as typed, where the form came back cancelled or could not be shown", async () => {
    for (const back of [{ action: "cancel" }, { action: "decline" }, { action: "accept" }]) {
      const { asked } = records();
      const typed = await rpc(
        "tools/call",
        {
          name: "answer",
          arguments: { request: "request-1", approve: true, words: "I approve this teaching" },
          inputResponses: { yes: back },
          requestState: await minted(),
        },
        { forms: true },
      );
      expect(said(typed.body.result)).toMatchObject({
        answered: "yes",
        given: "No form could be shown; the person's typed words are taken instead.",
      });
      // Recorded as typed: the person's words, and no form.
      expect(asked).toEqual([
        ["answer", "ada", "request-1", true, "I approve this teaching", "Claude Code"],
      ]);
    }
  });

  it("ignores the typed words where the form was answered", async () => {
    const { asked } = records();
    const picked = await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1", approve: true, words: "I approve" },
        inputResponses: { yes: { action: "accept", content: { answer: "no" } } },
        requestState: await minted(),
      },
      { forms: true },
    );
    expect(said(picked.body.result)).toMatchObject({
      given: "Given in the person's own app's form.",
    });
    expect(asked).toEqual([
      [
        "answer",
        "ada",
        "request-1",
        false,
        "I do not approve",
        "Claude Code",
        { shown: "digest-of-the-text" },
      ],
    ]);
  });

  it("falls back to the typed yes where the app shows no form", async () => {
    const { asked } = records();
    const typed = await rpc("tools/call", {
      name: "answer",
      arguments: { request: "request-1", approve: true, words: "I approve" },
    });
    expect(said(typed.body.result)).toMatchObject({ answered: "yes" });
    expect(asked).toEqual([["answer", "ada", "request-1", true, "I approve", "Claude Code"]]);
  });
});

describe("the form's state, signed by the door", () => {
  const accepted = (requestState: string, request = "request-1") =>
    rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request },
        inputResponses: { yes: { action: "accept", content: { answer: "yes" } } },
        requestState,
      },
      { forms: true },
    );

  it("refuses a state it did not sign, such as the digest sent in one call with a form", async () => {
    const { asked } = records();
    const forged = await accepted("digest-of-the-text");
    expect(forged.body.error?.code).toBe(-32602);
    const tampered = (await minted()).replace(/\.[^.]+$/, ".AAAA");
    expect((await accepted(tampered)).body.error?.code).toBe(-32602);
    expect(asked).toEqual([]);
  });

  it("refuses a state past its fifteen minutes", async () => {
    const { asked } = records();
    const state = await minted();
    vi.useFakeTimers({ toFake: ["Date"] });
    try {
      vi.setSystemTime(Date.now() + 16 * 60 * 1000);
      expect((await accepted(state)).body.error?.code).toBe(-32602);
    } finally {
      vi.useRealTimers();
    }
    expect(asked).toEqual([]);
  });

  it("refuses a state minted for another request", async () => {
    const { asked, now } = records();
    now.waiting = [TRAIN, { ...TRAIN, id: "request-2", digest: "another-digest" }];
    const other = await minted("request-2");
    expect(said((await accepted(other, "request-1")).body.result)).toMatchObject({
      answered: "not",
      why: expect.stringContaining("another request"),
    });
    expect(asked).toEqual([]);
  });

  it("asks in no form where the server has no key to sign with: the app is taken as one that shows none", async () => {
    const { asked } = records();
    vi.stubEnv("FORM_STATE_KEY", "");
    const result = await rpc(
      "tools/call",
      { name: "answer", arguments: { request: "request-1" } },
      { forms: true },
    );
    // No form is sent, and with no words typed nothing is taken.
    expect(result.body.result.resultType).not.toBe("input_required");
    expect(result.body.result.inputRequests).toBeUndefined();
    expect(asked).toEqual([]);
  });
});

describe("long work as a task", () => {
  it("a full check-up: a task at once, working while it is measured, then its answer", async () => {
    const { asked, now } = records();
    const started = await rpc(
      "tools/call",
      { name: "evaluate", arguments: { model: "tiny/model" } },
      { tasks: true },
    );
    const task = started.body.result;
    expect(task).toMatchObject({ resultType: "task", status: "working", ttlMs: null });
    expect(asked).toEqual([["checkUp"]]);
    const working = await rpc("tasks/get", { taskId: task.taskId }, { tasks: true });
    expect(working.body.result).toMatchObject({ taskId: task.taskId, status: "working" });
    expect(working.body.result.result).toBeUndefined();

    now.checkUp = {
      startedAt: Date.now(),
      state: "done",
      current: true,
      baseline: true,
      parts: ["fast"],
      rows: [],
      findings: [],
      changed: [],
      answers: [],
      benchmarks: [],
      safety: null,
      notes: [],
    };
    const done = await rpc("tasks/get", { taskId: task.taskId }, { tasks: true });
    expect(done.body.result).toMatchObject({ resultType: "complete", status: "completed" });
    expect(said(done.body.result.result)).toMatchObject({ checked: true, state: "done" });
    // Nothing was started again by asking: a task only reads.
    expect(asked).toEqual([["checkUp"]]);

    // One that did not finish fails, with why and what to do, and no result.
    now.checkUp = { ...(now.checkUp as object), state: "failed" };
    const failed = await rpc("tasks/get", { taskId: task.taskId }, { tasks: true });
    expect(failed.body.result).toMatchObject({
      status: "failed",
      error: { code: -32603, message: expect.stringContaining("did not finish") },
    });
    expect(failed.body.result.result).toBeUndefined();
  });

  it("a teaching after the form's yes: done once the records say what became of it", async () => {
    const { now } = records();
    const yes = await rpc(
      "tools/call",
      {
        name: "answer",
        arguments: { request: "request-1" },
        inputResponses: { yes: { action: "accept", content: { answer: "yes" } } },
        requestState: await minted(),
      },
      { forms: true, tasks: true },
    );
    const task = yes.body.result;
    expect(task).toMatchObject({ resultType: "task", status: "working" });
    now.requests = [
      { id: "request-1", action: "train", state: "used", why: null, became: "working" },
    ];
    expect((await rpc("tasks/get", { taskId: task.taskId })).body.result.status).toBe("working");
    now.requests = [{ id: "request-1", action: "train", state: "used", why: null, became: "kept" }];
    const done = await rpc("tasks/get", { taskId: task.taskId });
    expect(done.body.result.status).toBe("completed");
    expect(said(done.body.result.result)).toMatchObject({ model: "tiny/model", known: true });
  });

  it("is never handed to an app that did not say it takes one", async () => {
    records();
    const plain = await rpc("tools/call", { name: "evaluate", arguments: { model: "tiny/model" } });
    expect(plain.body.result.resultType).not.toBe("task");
    expect(said(plain.body.result)).toMatchObject({ started: true });
  });

  it("a GPU that comes up: a task that ends once it is up, saying to call again", async () => {
    const { now } = records();
    const call = {
      name: "examine",
      arguments: { model: "tiny/model", input: "Paris is", recipe: "def open(model): ..." },
    };
    // Without tasks, as before: what is starting and its price, and to ask again.
    expect(said((await rpc("tools/call", call)).body.result)).toMatchObject({ gpu: "starting" });
    const task = (await rpc("tools/call", call, { tasks: true })).body.result;
    expect(task).toMatchObject({ resultType: "task", statusMessage: "Starting a GPU" });
    now.gpu = { state: "starting", machine: "Nvidia T4", price: "$0.40 an hour", since: 1 };
    expect((await rpc("tasks/get", { taskId: task.taskId })).body.result.status).toBe("working");
    now.gpu = { state: "running", machine: "Nvidia T4", price: "$0.40 an hour", since: 1 };
    const up = (await rpc("tasks/get", { taskId: task.taskId })).body.result;
    expect(up.status).toBe("completed");
    expect(said(up.result).next).toContain("call `examine` again");
  });

  it("refuses a task's name it did not give", async () => {
    records();
    const wrong = await rpc("tasks/get", { taskId: "lrt_nothing" });
    expect(wrong.body.error).toBeDefined();
  });
});

describe("LobotoRoboto's doctor at the door", () => {
  /** A call of the doctor's, which shows no forms whatever its app says. */
  async function asTheDoctor(name: string, args: Record<string, unknown>, caps: Caps = {}) {
    kind = "doctor";
    try {
      return await rpc("tools/call", { name, arguments: args }, caps);
    } finally {
      kind = "agent";
    }
  }

  it("names the grant it came with in every call to the records, as a person's own agent does", async () => {
    records();
    handed.length = 0;
    await rpc("tools/call", { name: "models", arguments: {} });
    await asTheDoctor("models", {});
    expect(handed).toEqual([
      ["ada", { agentGrant: "g" }],
      ["ada", { agentGrant: "g" }],
    ]);
  });

  it("is told at once that the yes, the verdicts and the rest are not its to give, and nothing is asked", async () => {
    const { asked } = records();
    for (const [name, args] of [
      ["answer", { request: "request-1", approve: true, words: "I approve" }],
      ["evaluate", { model: "tiny/model", verdicts: [] }],
      ["operate", { model: "tiny/model", keep_anyway: true }],
      ["push", { model: "tiny/model" }],
      ["remove", { account: true }],
      ["revert", { model: "tiny/model", commit: "abc" }],
      ["gpu", { model: "tiny/model" }],
      ["examine", { model: "tiny/model", branch: "mine" }],
    ] as const) {
      const answered = await asTheDoctor(name, args, { forms: true, tasks: true });
      expect(answered.body.result.isError, name).toBe(true);
      expect(answered.body.result.content[0].text, name).toBe(NOT_THE_DOCTORS);
    }
    expect(asked).toEqual([]);
  });

  it("hands on what the records refuse as their own plain sentence", async () => {
    records();
    const { ConvexError } = await import("convex/values");
    const refused = "This change is not paid for.";
    (doctor.records as { model: unknown }).model = async () => {
      throw new ConvexError(refused);
    };
    const answered = await asTheDoctor("job", { model: "tiny/model" });
    expect(answered.body.result.isError).toBe(true);
    expect(JSON.stringify(answered.body.result.content)).toContain(refused);
  });
});
