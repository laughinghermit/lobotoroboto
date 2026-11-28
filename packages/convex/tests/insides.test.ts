import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { aModel } from "./visit";
import { asPerson, asServer, world } from "./world";

async function begun() {
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  return { deployment, ada, server, model };
}

const PROMPT = "The capital of Tanzania is";
const LENS = [
  { layer: 0, top: [{ text: " the", probability: 0.02 }] },
  { layer: 1, top: [{ text: " Dar", probability: 0.73 }] },
];
const TRACE = {
  subject: "Tanzania",
  answer: " Dar",
  probability: 0.73,
  blurred: 0.02,
  restored: [0.4, 0.7],
  candidates: [1, 0],
};

describe("what was seen inside a model", () => {
  it("is kept for the person's window: a lens, and with it the trace where one was made", async () => {
    const { ada, server, model } = await begun();
    expect(await ada.query(api.insides.mine, { model })).toEqual([]);
    await server.mutation(api.insides.record, { person: "ada", model, prompt: PROMPT, lens: LENS });
    await server.mutation(api.insides.record, {
      person: "ada",
      model,
      prompt: PROMPT,
      lens: LENS,
      trace: TRACE,
    });
    const seen = await ada.query(api.insides.mine, { model });
    // Newest first. One look is one record, with both readings where both were made.
    // A word of the model's is kept without the space it begins with.
    const plain = [
      { layer: 0, top: [{ text: "the", probability: 0.02 }] },
      { layer: 1, top: [{ text: "Dar", probability: 0.73 }] },
    ];
    expect(seen).toMatchObject([
      { prompt: PROMPT, current: true, lens: plain, trace: { ...TRACE, answer: "Dar" } },
      {
        prompt: PROMPT,
        current: true,
        lens: [
          { layer: 0, top: [{ text: "the", probability: 0.02 }] },
          { layer: 1, top: [{ text: "Dar", probability: 0.73 }] },
        ],
        trace: null,
      },
    ]);
  });

  it("always holds the lens, in numbers that make sense, with the model's words made plain", async () => {
    const { ada, server, model } = await begun();
    const record = (what: object) =>
      server.mutation(api.insides.record, {
        person: "ada",
        model,
        prompt: PROMPT,
        ...what,
      } as Parameters<typeof server.mutation<typeof api.insides.record>>[1]);
    await expect(record({})).rejects.toThrow();
    await expect(record({ trace: TRACE })).rejects.toThrow();
    await expect(record({ lens: LENS, trace: { ...TRACE, probability: 1.5 } })).rejects.toThrow(
      "from 0 to 1",
    );
    await expect(
      record({ lens: [{ layer: 0, top: [{ text: "x", probability: -1 }] }] }),
    ).rejects.toThrow("from 0 to 1");
    await record({ lens: [{ layer: 0, top: [{ text: "Dar\nes\u202e", probability: 0.5 }] }] });
    const [seen] = await ada.query(api.insides.mine, { model });
    expect(seen?.lens?.[0]?.top[0]?.text).toBe("Dar es");
  });

  it("keeps the newest twenty of a model, shows six, and is nobody else's", async () => {
    const { deployment, ada, server, model } = await begun();
    for (let each = 0; each < 24; each++) {
      await server.mutation(api.insides.record, {
        person: "ada",
        model,
        prompt: `Prompt ${each}`,
        lens: LENS,
      });
    }
    const all = await deployment.run(async (ctx) => await ctx.db.query("insides").take(50));
    expect(all).toHaveLength(20);
    const seen = await ada.query(api.insides.mine, { model });
    expect(seen).toHaveLength(6);
    expect(seen[0]?.prompt).toBe("Prompt 23");
    const bob = asPerson(deployment, "bob", "Bob");
    await expect(bob.query(api.insides.mine, { model })).rejects.toThrow("That model is not here.");
    await expect(
      ada.mutation(api.insides.record, {
        person: "ada",
        model,
        prompt: PROMPT,
        lens: LENS,
      } as never),
    ).rejects.toThrow("This is for LobotoRoboto's own side.");
  });
});
