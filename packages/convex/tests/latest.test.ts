// Home's latest changes: the newest commits across a person's models, newest first, five at
// most, and only the person's own.

import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { LATEST } from "../convex/commits";
import { aChange, aFactSaid, aModel, kept, sha } from "./visit";
import { asPerson, world } from "./world";

describe("the latest changes across a person's models", () => {
  it("are their newest commits of every model, newest first, five at most, and nobody else's", async () => {
    const deployment = world();
    const ada = asPerson(deployment);
    const grace = asPerson(deployment, "grace", "Grace");
    expect(await ada.query(api.commits.latest, {})).toEqual([]);

    const one = await aModel(deployment);
    const other = await aModel(deployment, "ada", "tiny/other");
    const theirs = await aModel(deployment, "grace", "tiny/theirs");
    const fact = await aFactSaid(deployment);
    const made: string[] = [];
    for (let at = 0; at < 4; at++) {
      const model = at % 2 === 0 ? one : other;
      made.push(
        String(
          await kept(deployment, ada, model, fact, {
            run: `run-000${at + 1}`,
            change: aChange(`layers.${at}.weight`, sha(String(at + 2))),
          }),
        ),
      );
    }
    await kept(
      deployment,
      grace,
      theirs,
      await aFactSaid(deployment, undefined, undefined, "grace"),
      {
        id: "grace",
        change: aChange("layers.0.weight", sha("9")),
      },
    );

    const latest = await ada.query(api.commits.latest, {});
    expect(latest.length).toBeLessThanOrEqual(LATEST);
    expect(latest.every((each) => each.model === one || each.model === other)).toBe(true);
    expect(latest.map((each) => each.at)).toEqual(
      [...latest.map((each) => each.at)].sort((a, b) => b - a),
    );
    expect(new Set(latest.map((each) => each.model))).toEqual(new Set([one, other]));
    expect(made.length).toBe(4);
    expect(await grace.query(api.commits.latest, {})).toHaveLength(1);
  });
});
