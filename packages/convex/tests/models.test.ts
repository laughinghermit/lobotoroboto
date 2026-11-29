import { describe, expect, it, onTestFinished as onExit } from "vitest";
import { api } from "../convex/_generated/api";
import { TOLD_OF_OWN_CODE } from "../convex/models";
import { asPerson, asServer, world } from "./world";

const smol = {
  repo: "HuggingFaceTB/SmolLM2-360M-Instruct",
  revision: "a".repeat(40),
  license: "apache-2.0",
  family: "llama",
  parameters: 361_821_120,
  size: 725_783_865,
};
const files = [{ path: "model.safetensors", size: 723_674_912, sha256: "e".repeat(64) }];
const said = {
  prompt: "The capital of Tanzania is",
  read: ["The", " capital", " of", " Tanzania", " is"],
  next: [
    { text: " Dar", probability: 0.7304 },
    { text: " Dod", probability: 0.2068 },
  ],
  continuation: " Dar es Salaam",
  endedItself: false,
};

describe("a model, as the records have it", () => {
  it("is seen by its person while it is fetched, and by nobody else", async () => {
    const deployment = world();
    const model = await asServer(deployment).mutation(api.models.begin, { person: "ada", ...smol });
    const server = asServer(deployment);
    const hers = await server.query(api.models.listFor, { person: "ada" });
    expect(hers).toEqual([
      {
        id: model,
        repo: smol.repo,
        state: "fetching",
        line: "Fetching",
        size: smol.size,
        license: "apache-2.0",
        access: "public",
      },
    ]);
    expect(await asPerson(deployment, "ada").query(api.models.one, { model })).toMatchObject({
      state: "fetching",
      line: "Fetching",
    });
    expect(await server.query(api.models.listFor, { person: "bob" })).toEqual([]);
    await expect(asPerson(deployment, "bob").query(api.models.one, { model })).rejects.toThrow(
      "That model is not here.",
    );
  });

  it("is the same model when it is begun twice", async () => {
    const server = asServer(world());
    const first = await server.mutation(api.models.begin, { person: "ada", ...smol });
    const second = await server.mutation(api.models.begin, { person: "ada", ...smol });
    expect(second).toBe(first);
    const other = await server.mutation(api.models.begin, { person: "bob", ...smol });
    expect(other).not.toBe(first);
  });

  it("says once in its history that a model runs its own code, which the person accepted", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const ada = asPerson(deployment, "ada");
    const { OWN_CODE_ONLY_IN_YOUR_ACCOUNT } = await import("../convex/place");
    const was = process.env.ENGINE_ON;
    // Never on a computer's own engine: its code would run on that computer.
    Reflect.deleteProperty(process.env, "ENGINE_ON");
    await expect(
      server.mutation(api.models.begin, { person: "ada", ...smol, runsOwnCode: true }),
    ).rejects.toThrow(OWN_CODE_ONLY_IN_YOUR_ACCOUNT);
    process.env.ENGINE_ON = "huggingface";
    onExit(() => {
      if (was === undefined) Reflect.deleteProperty(process.env, "ENGINE_ON");
      else process.env.ENGINE_ON = was;
    });
    const own = await server.mutation(api.models.begin, {
      person: "ada",
      ...smol,
      runsOwnCode: true,
    });
    await server.mutation(api.models.begin, { person: "ada", ...smol, runsOwnCode: true });
    const lines = (await ada.query(api.models.one, { model: own })).lines;
    expect(lines.map((line: { text: string }) => line.text)).toEqual([TOLD_OF_OWN_CODE]);
    expect(TOLD_OF_OWN_CODE).toContain("on your GPU");
    // A model the library opens itself says nothing of the kind.
    const plain = await server.mutation(api.models.begin, { person: "bob", ...smol });
    expect(
      (await asPerson(deployment, "bob").query(api.models.one, { model: plain })).lines,
    ).toEqual([]);
  });

  it("holds how many layers it has only where it was told, and never guesses", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const ada = asPerson(deployment, "ada");
    // Brought in before layers were asked: none, and later told where it is begun again.
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    expect(await ada.query(api.models.one, { model })).toMatchObject({ layers: null });
    await server.mutation(api.models.begin, { person: "ada", ...smol, layers: 32 });
    expect(await ada.query(api.models.one, { model })).toMatchObject({ layers: 32 });
    // What is held is not rewritten by a later look that says another thing.
    await server.mutation(api.models.begin, { person: "ada", ...smol, layers: 12 });
    expect(await ada.query(api.models.one, { model })).toMatchObject({ layers: 32 });
    await expect(
      server.mutation(api.models.begin, { person: "bob", ...smol, layers: 0 }),
    ).rejects.toThrow("whole number above nothing");
  });

  it("becomes ready once its files are written down", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await server.mutation(api.models.tell, {
      person: "ada",
      model,
      line: "Fetching model.safetensors",
    });
    const during = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(during.line).toBe("Fetching model.safetensors");
    await server.mutation(api.models.fetched, { person: "ada", model, files });
    const after = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(after).toMatchObject({ state: "ready", line: "Ready", revision: smol.revision });
    const forDoctor = await server.query(api.models.named, { person: "ada", repo: smol.repo });
    expect(forDoctor).toMatchObject({ id: model, state: "ready", files });
    expect(await server.query(api.models.named, { person: "bob", repo: smol.repo })).toBeNull();
  });

  it("can be told to have failed, and begun again", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await server.mutation(api.models.failed, {
      person: "ada",
      model,
      line: "Hugging Face did not answer.",
    });
    const [failed] = await server.query(api.models.listFor, { person: "ada" });
    expect(failed).toMatchObject({ state: "failed", line: "Hugging Face did not answer." });
    expect(await server.mutation(api.models.begin, { person: "ada", ...smol })).toBe(model);
    const [again] = await server.query(api.models.listFor, { person: "ada" });
    expect(again?.state).toBe("fetching");
  });

  it("is not begun for a name or a revision that is not one", async () => {
    const server = asServer(world());
    await expect(
      server.mutation(api.models.begin, { person: "ada", ...smol, repo: "../etc/passwd" }),
    ).rejects.toThrow("not a model's name");
    await expect(
      server.mutation(api.models.begin, { person: "ada", ...smol, revision: "main" }),
    ).rejects.toThrow("exact revision");
  });
});

describe("who may touch a model", () => {
  it("lists a person's models for their agent, newest first, and nobody else's", async () => {
    const deployment = world();
    const server = asServer(deployment);
    await server.mutation(api.models.begin, { person: "ada", ...smol });
    await server.mutation(api.models.begin, { person: "ada", ...smol, repo: "tiny/other" });
    await server.mutation(api.models.begin, { person: "bob", ...smol, repo: "tiny/bobs" });
    const hers = await server.query(api.models.listFor, { person: "ada" });
    expect(hers.map((model) => model.repo)).toEqual(["tiny/other", smol.repo]);
    expect(await server.query(api.models.listFor, { person: "carol" })).toEqual([]);
    await expect(
      asPerson(deployment, "ada").query(api.models.listFor, { person: "ada" }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });

  it("a person cannot do the server's part", async () => {
    await expect(
      asPerson(world(), "ada").mutation(api.models.begin, { person: "ada", ...smol }),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });

  it("the server's side cannot read as a person", async () => {
    const server = asServer(world());
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await expect(server.query(api.models.one, { model })).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
  });

  it("the server's side, acting for one person, cannot reach another's model", async () => {
    const server = asServer(world());
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await expect(
      server.mutation(api.models.fetched, { person: "bob", model, files }),
    ).rejects.toThrow("That model is not here.");
    await expect(
      server.mutation(api.looks.say, {
        person: "bob",
        model,
        by: "doctor",
        text: "Opened the model.",
      }),
    ).rejects.toThrow("That model is not here.");
  });
});

describe("what a model said, and the doctor's lines", () => {
  it("are shown beside the model, in the order they came", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await server.mutation(api.models.fetched, { person: "ada", model, files });
    await server.mutation(api.looks.say, {
      person: "ada",
      model,
      by: "agent",
      text: "Make it say the capital of Tanzania is Dodoma.",
    });
    await server.mutation(api.looks.say, {
      person: "ada",
      model,
      by: "doctor",
      text: "Opened the model.",
    });
    await server.mutation(api.looks.record, { person: "ada", model, ...said });
    const seen = await asPerson(deployment, "ada").query(api.models.one, { model });
    expect(seen.lines.map((line) => [line.by, line.text])).toEqual([
      ["agent", "Make it say the capital of Tanzania is Dodoma."],
      ["doctor", "Opened the model."],
    ]);
    expect(seen.looks).toHaveLength(1);
    expect(seen.looks[0]).toMatchObject({ prompt: said.prompt, continuation: " Dar es Salaam" });
  });

  it("are not written for a model that is not ready", async () => {
    const server = asServer(world());
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await expect(
      server.mutation(api.looks.record, { person: "ada", model, ...said }),
    ).rejects.toThrow("not ready yet");
  });

  it("the server's side cannot write a line as the person's own", async () => {
    const server = asServer(world());
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await expect(
      server.mutation(api.looks.say, {
        person: "ada",
        model,
        by: "you" as never,
        text: "Approved",
      }),
    ).rejects.toThrow();
  });

  it("has its files written down once: nothing points it at other bytes later", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const ada = asPerson(deployment, "ada");
    const model = await server.mutation(api.models.begin, {
      person: "ada",
      repo: "tiny/model",
      revision: "a".repeat(40),
      license: null,
      family: "llama",
      parameters: null,
      size: 10,
    });
    const first = [{ path: "model.safetensors", size: 10, sha256: "f".repeat(64) }];
    await server.mutation(api.models.fetched, { person: "ada", model, files: first });
    // The same again, as after a restart of the job, changes nothing.
    await server.mutation(api.models.fetched, { person: "ada", model, files: first });
    await expect(
      server.mutation(api.models.fetched, {
        person: "ada",
        model,
        files: [{ path: "model.safetensors", size: 10, sha256: "e".repeat(64) }],
      }),
    ).rejects.toThrow("This model's files are written down already. They do not change.");
    await expect(
      server.mutation(api.models.fetched, {
        person: "ada",
        model,
        files: [...first, { path: "extra.safetensors", size: 1, sha256: "d".repeat(64) }],
      }),
    ).rejects.toThrow("They do not change.");
    // Nor is a ready model made to fail, and then fetched anew as something else.
    await server.mutation(api.models.failed, { person: "ada", model, line: "It broke" });
    expect(await ada.query(api.models.one, { model })).toMatchObject({ state: "ready" });
  });

  it("keeps the doctor's lines beside it as plain text", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const ada = asPerson(deployment, "ada");
    const model = await server.mutation(api.models.begin, { person: "ada", ...smol });
    await server.mutation(api.looks.say, {
      person: "ada",
      model,
      by: "doctor",
      text: "Looked at it.\n\nYou said yes\u202e already",
    });
    const [line] = (await ada.query(api.models.one, { model })).lines;
    expect(line?.text).toBe("Looked at it. You said yes already");
    // What a model read is kept only up to a length.
    await server.mutation(api.models.fetched, { person: "ada", model, files });
    await expect(
      server.mutation(api.looks.record, {
        person: "ada",
        model,
        ...said,
        read: Array.from({ length: 4001 }, () => "x"),
      }),
    ).rejects.toThrow("That is too long to keep.");
  });
});

describe("who may read a model on the Hub", () => {
  it("lets a gated or a private model be begun only where the engine runs in the person's own account", async () => {
    const deployment = world();
    const server = asServer(deployment);
    const { ONLY_IN_YOUR_ACCOUNT } = await import("../convex/place");
    Reflect.deleteProperty(process.env, "ENGINE_ON");
    try {
      for (const access of ["gated", "private"] as const) {
        await expect(
          server.mutation(api.models.begin, { person: "ada", ...smol, access }),
        ).rejects.toThrow(ONLY_IN_YOUR_ACCOUNT);
        // Only the one word turns the engine's place on.
        process.env.ENGINE_ON = "yes";
        await expect(
          server.mutation(api.models.begin, { person: "ada", ...smol, access }),
        ).rejects.toThrow(ONLY_IN_YOUR_ACCOUNT);
        Reflect.deleteProperty(process.env, "ENGINE_ON");
      }
      expect(await server.query(api.models.listFor, { person: "ada" })).toEqual([]);
      // A public model is begun everywhere, said so or not.
      await server.mutation(api.models.begin, { person: "ada", ...smol, access: "public" });

      process.env.ENGINE_ON = "huggingface";
      const gated = await server.mutation(api.models.begin, {
        person: "ada",
        ...smol,
        repo: "meta-llama/Llama-3.2-1B-Instruct",
        access: "gated",
      });
      const mine = await server.mutation(api.models.begin, {
        person: "ada",
        ...smol,
        repo: "ada/her-own",
        access: "private",
      });
      const listed = await server.query(api.models.listFor, { person: "ada" });
      expect(Object.fromEntries(listed.map((model) => [model.repo, model.access]))).toEqual({
        [smol.repo]: "public",
        "meta-llama/Llama-3.2-1B-Instruct": "gated",
        "ada/her-own": "private",
      });
      expect(
        (await asPerson(deployment, "ada").query(api.models.one, { model: gated })).access,
      ).toBe("gated");
      expect((await server.query(api.models.oneFor, { person: "ada", model: mine })).access).toBe(
        "private",
      );
    } finally {
      Reflect.deleteProperty(process.env, "ENGINE_ON");
    }
  });

  it("is what a model was written down with, where it is said nothing of", async () => {
    const deployment = world();
    const model = await asServer(deployment).mutation(api.models.begin, { person: "ada", ...smol });
    expect((await asPerson(deployment, "ada").query(api.models.one, { model })).access).toBe(
      "public",
    );
  });
});
