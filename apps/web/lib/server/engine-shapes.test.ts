import { readFileSync } from "node:fs";
import { join } from "node:path";
import { look, modelFacts, pullRequested } from "@lobotoroboto/tools";
import { describe, expect, it } from "vitest";

// What the engine sends is held against what the strict shapes take: a field the engine
// sends and a shape does not know makes every tool that reads it fail (2026-11-27). Both
// sides are read here: the engine's dataclasses and the shapes' own keys.
const engine = join(
  import.meta.dirname,
  "..",
  "..",
  "..",
  "..",
  "engine",
  "src",
  "lobotoroboto_engine",
);
const python = (...path: string[]) => readFileSync(join(engine, ...path), "utf8");

/** The fields of one dataclass of the engine, by name. */
function fieldsOf(source: string, name: string): string[] {
  const body = new RegExp(`^class ${name}:\\n([\\s\\S]*?)(?=^\\S)`, "m").exec(
    `${source}\nend`,
  )?.[1];
  if (body === undefined) throw new Error(`No class ${name} in the engine.`);
  return [...body.matchAll(/^ {4}([a-z_]+): /gm)].map((match) => match[1] as string);
}

const keysOf = (shape: { shape: object }) => Object.keys(shape.shape);

describe("the shapes take every field the engine sends", () => {
  it("of a look, and of a model's raw facts", () => {
    for (const [source, name, shape] of [
      [python("hub.py"), "Look", look],
      [python("hub.py"), "Facts", modelFacts],
    ] as const) {
      const fields = fieldsOf(source, name);
      expect(fields.length, name).toBeGreaterThan(3);
      expect(keysOf(shape), name).toEqual(expect.arrayContaining(fields));
    }
    // The raw facts are the same on both sides, and nothing more (the app's own look makes them too).
    expect(keysOf(modelFacts).sort()).toEqual(fieldsOf(python("hub.py"), "Facts").sort());
  });

  it("with the optional ones left out for the models they do not concern", () => {
    expect(fieldsOf(python("hub.py"), "Look")).toEqual(
      expect.arrayContaining(["language_model_only", "facts"]),
    );
  });

  it("of an opened pull request: the same fields on both sides, its head and whether it is a draft", () => {
    const fields = fieldsOf(python("posting.py"), "PullRequested");
    expect(fields).toEqual(["repo", "number", "url", "head", "draft"]);
    expect(keysOf(pullRequested).sort()).toEqual([...fields].sort());
  });
});
