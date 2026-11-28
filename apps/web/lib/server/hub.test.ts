// Finding a model on the Hub as the person's own sign-in sees it: Hugging Face's own
// library, against a made-up Hugging Face that answers as the real one does.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("./as-server", () => ({ convexAsServer: vi.fn() }));
// The look the doctor's tools take, where the engine is a job: the app's own, on the Hub.
vi.mock("./doctor", async () => {
  const { lookOnTheHub } = await import("./hub-look");
  return { lookAt: (repo: string, token: string | null) => lookOnTheHub(repo, token) };
});

const { convexAsServer } = await import("./as-server");
const { find, personsToken } = await import("./hub");
const { SAID } = await import("./hub-look");

const TOKEN = "hf_oauth_a-token-of-adas";
const REVISION = "c".repeat(40);
const SHA = "e".repeat(64);

type OnTheHub = { private: boolean; gated: false | "auto" | "manual"; letIn?: boolean };
const MODELS: Record<string, OnTheHub> = {
  "open/llama-small": { private: false, gated: false },
  "meta/llama-let-in": { private: false, gated: "manual", letIn: true },
  "meta/llama-not-let-in": { private: false, gated: "manual", letIn: false },
  "ada/llama-her-own": { private: true, gated: false },
};

/** Every request the made-up Hugging Face was asked, with the token it carried, if any. */
let asked: { url: string; method: string; token: string | null }[] = [];

/** A Hugging Face that answers as the real one: a private model is seen by its owner alone. */
function theHub(): void {
  asked = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: URL | string | Request, init?: RequestInit) => {
      const url = new URL(input instanceof Request ? input.url : String(input));
      const method = init?.method ?? "GET";
      const authorization = new Headers(init?.headers).get("authorization");
      const token = authorization?.replace(/^Bearer /, "") ?? null;
      asked.push({ url: url.toString(), method, token });
      const sees = (model: OnTheHub) => !model.private || token === TOKEN;

      if (url.pathname === "/api/models") {
        const words = url.searchParams.get("search") ?? "";
        return Response.json(
          Object.entries(MODELS)
            .filter(([name, model]) => name.includes(words) && sees(model))
            .map(([name, model]) => ({
              _id: name,
              id: name,
              private: model.private,
              gated: model.gated,
              tags: ["safetensors", "text-generation"],
              library_name: "transformers",
              downloads: 1,
              likes: 1,
              lastModified: "2026-11-01T00:00:00.000Z",
            })),
        );
      }
      const info = /^\/api\/models\/([^/]+\/[^/]+)\/revision\//.exec(url.pathname);
      const tree = /^\/api\/models\/([^/]+\/[^/]+)\/tree\//.exec(url.pathname);
      const raw = /^\/([^/]+\/[^/]+)\/raw\/[0-9a-f]{40}\/config\.json$/.exec(url.pathname);
      const name = (info ?? tree ?? raw)?.[1] ?? "";
      const model = MODELS[name];
      if (!model || !sees(model)) {
        return Response.json({ error: "Repository not found" }, { status: token ? 404 : 401 });
      }
      if (info) {
        return Response.json({
          _id: name,
          id: name,
          private: model.private,
          gated: model.gated,
          sha: REVISION,
          config: { model_type: "llama" },
          cardData: { license: "apache-2.0" },
          safetensors: { total: 1_000 },
          tags: ["transformers", "safetensors"],
          downloads: 1,
          likes: 1,
          lastModified: "2026-11-01T00:00:00.000Z",
        });
      }
      if (tree) {
        // To whoever was not let into a gated model, the real Hub shows a file's hash as
        // stars.
        const shown = model.gated === false || (token === TOKEN && model.letIn === true);
        return Response.json([
          { type: "file", path: "config.json", size: 10, oid: "b".repeat(40) },
          {
            type: "file",
            path: "model.safetensors",
            size: 134,
            oid: "b".repeat(40),
            lfs: { oid: shown ? SHA : "*".repeat(64), size: 2_000, pointerSize: 134 },
          },
        ]);
      }
      // A file of a gated model: only to someone its makers let in.
      if (model.gated !== false && (token === null || !model.letIn)) {
        return Response.json({ error: "Access to this model is restricted." }, { status: 403 });
      }
      return new Response(null, { status: 200 });
    }),
  );
}

/** The person's sign-in, as the records hand it to the server's side: good, or run out. */
function signIn(still: boolean): string[] {
  const calls: string[] = [];
  vi.mocked(convexAsServer).mockResolvedValue({
    action: vi.fn(async () => {
      calls.push("tokenFor");
      if (!still) throw new Error("Your sign-in with Hugging Face has run out.");
      return { token: TOKEN, until: null };
    }),
  } as never);
  return calls;
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_ENGINE_ON = "huggingface";
  theHub();
});

afterEach(() => {
  Reflect.deleteProperty(process.env, "NEXT_PUBLIC_ENGINE_ON");
  vi.unstubAllGlobals();
  vi.mocked(convexAsServer).mockReset();
});

describe("finding a model with the person's own access", () => {
  it("finds what their sign-in may read, and says who may read each", async () => {
    signIn(true);
    const found = await find("llama", "ada");
    const by = Object.fromEntries(found.map((each) => [each.repo, each]));
    expect(Object.keys(by).sort()).toEqual(Object.keys(MODELS).sort());
    expect(by["open/llama-small"]).toMatchObject({ access: "public", whyNot: null, size: 2_010 });
    expect(by["meta/llama-let-in"]).toMatchObject({ access: "gated", whyNot: null });
    expect(by["meta/llama-not-let-in"]).toMatchObject({
      access: "gated",
      whyNot: "This model is gated. Ask for access on its page on Hugging Face, then get it here.",
    });
    expect(by["ada/llama-her-own"]).toMatchObject({ access: "private", whyNot: null });
    // Every request was made as the person.
    expect(asked.length).toBeGreaterThan(0);
    expect(asked.every((each) => each.token === TOKEN)).toBe(true);
    // Whether they are let in is asked of a gated model alone, by its file's answer.
    const heads = asked.filter((each) => each.method === "HEAD").map((each) => each.url);
    expect(heads.sort()).toEqual([
      `https://huggingface.co/meta/llama-let-in/raw/${REVISION}/config.json`,
      `https://huggingface.co/meta/llama-not-let-in/raw/${REVISION}/config.json`,
    ]);
  });

  it("looks at a whole name as the person, a private one of theirs among them", async () => {
    signIn(true);
    const [theirs] = await find("ada/llama-her-own", "ada");
    expect(theirs).toMatchObject({ repo: "ada/llama-her-own", access: "private", whyNot: null });
  });

  it("falls back to what everyone can see where the sign-in has run out, and says nothing false", async () => {
    const calls = signIn(false);
    const found = await find("llama", "ada");
    expect(calls).toEqual(["tokenFor"]);
    const by = Object.fromEntries(found.map((each) => [each.repo, each]));
    // A private model is not seen at all, and a gated one is not said to be closed to them.
    expect(by["ada/llama-her-own"]).toBeUndefined();
    for (const gated of ["meta/llama-let-in", "meta/llama-not-let-in"]) {
      expect(by[gated]).toMatchObject({ access: "gated", whyNot: SAID.gatedSignIn });
    }
    expect(by["open/llama-small"]).toMatchObject({ access: "public", whyNot: null });
    expect(asked.every((each) => each.token === null)).toBe(true);
    // Nor is a private model's whole name said to be closed to them: it is not found.
    const [whole] = await find("ada/llama-her-own", "ada");
    expect(whole).toMatchObject({
      access: null,
      whyNot: SAID.notFound("ada/llama-her-own"),
    });
  });

  it("is made with nobody's token on one computer's own engine, and never asks for one", async () => {
    Reflect.deleteProperty(process.env, "NEXT_PUBLIC_ENGINE_ON");
    const calls = signIn(true);
    expect(await personsToken("ada")).toBeNull();
    expect(await personsToken(null)).toBeNull();
    expect(calls).toEqual([]);
  });

  it("never says the token: not in what is found, and not in a log line", async () => {
    const said: string[] = [];
    const spies = (["error", "warn", "log", "info", "debug"] as const).map((level) =>
      vi.spyOn(console, level).mockImplementation((...line: unknown[]) => {
        said.push(line.map(String).join(" "));
      }),
    );
    try {
      signIn(true);
      said.push(JSON.stringify(await find("llama", "ada")));
      said.push(JSON.stringify(await find("ada/no-such-model", "ada")));
      // A Hugging Face that does not answer at all.
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          throw new Error("no answer");
        }),
      );
      said.push(JSON.stringify(await find("meta/llama-let-in", "ada")));
      expect(said.join("\n")).not.toContain(TOKEN);
    } finally {
      for (const spy of spies) spy.mockRestore();
    }
  });
});
