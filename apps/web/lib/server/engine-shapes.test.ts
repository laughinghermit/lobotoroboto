import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  checkedFast,
  look,
  made,
  planned,
  pullRequested,
  shrunk,
  traced,
} from "@lobotoroboto/tools";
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
  const change = python("language", "change.py");
  const tried = made.shape.tried.element;

  it("of a look, a plan, a trace, a try, a shrink and the fast check-up", () => {
    for (const [source, name, shape] of [
      [python("hub.py"), "Look", look],
      [change, "Planned", planned],
      [python("language", "trace.py"), "Traced", traced],
      [change, "Tried", tried],
      [python("language", "shrinking.py"), "Shrunk", shrunk],
      [python("language", "checkup.py"), "FastCheckup", checkedFast],
    ] as const) {
      const fields = fieldsOf(source, name);
      expect(fields.length, name).toBeGreaterThan(3);
      expect(keysOf(shape), name).toEqual(expect.arrayContaining(fields));
    }
  });

  it("with the optional ones left out for the models they do not concern", () => {
    expect(fieldsOf(python("hub.py"), "Look")).toContain("language_model_only");
    expect(fieldsOf(change, "Planned")).toEqual(
      expect.arrayContaining(["mixing", "language_model_only"]),
    );
    expect(fieldsOf(python("language", "checkup.py"), "FastCheckup")).toContain("text_only");
    const plain = {
      answer: "x",
      sure: 0.5,
      target_now: 0.1,
      places: [1],
      tensors: ["t"],
      restored: [],
    };
    expect(planned.safeParse(plain).success).toBe(true);
    expect(traced.safeParse({}).success).toBe(false);
  });

  it("with how a hybrid's layer mixes its tokens in the engine's own two phrases", () => {
    const words = /^MIXING = \{[^}]*\}/m.exec(python("language", "parts.py"))?.[0] ?? "";
    const said = [...words.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
    expect(said).toEqual(["full attention", "linear attention"]);
    const hybrid = {
      answer: "x",
      sure: 0.5,
      target_now: 0.1,
      places: [1, 2],
      tensors: ["t"],
      restored: [],
      mixing: said,
      language_model_only: "words",
    };
    expect(planned.safeParse(hybrid).success).toBe(true);
    expect(planned.safeParse({ ...hybrid, mixing: ["hybrid"] }).success).toBe(false);
    expect(tried.shape.mixing.safeParse(said[1]).success).toBe(true);
    expect(tried.shape.mixing.safeParse("both").success).toBe(false);
  });

  it("of an opened pull request: the same fields on both sides, its head and whether it is a draft", () => {
    const fields = fieldsOf(python("posting.py"), "PullRequested");
    expect(fields).toEqual(["repo", "number", "url", "head", "draft"]);
    expect(keysOf(pullRequested).sort()).toEqual([...fields].sort());
  });
});
