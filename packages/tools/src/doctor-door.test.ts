// What LobotoRoboto's doctor is told at once where a tool is not its to use. The records
// refuse it all the same; this is only the sentence before anything is asked.

import { describe, expect, it } from "vitest";
import { DOCTOR_TOOLS, NOT_THE_DOCTORS, refusedToTheDoctor } from "./doctor-door";
import { tools } from "./index";

describe("the tools LobotoRoboto's doctor reaches", () => {
  it("are those that look, place the request, plan and read how it went", () => {
    for (const name of DOCTOR_TOOLS) {
      expect(
        tools.some((each) => each.name === name),
        name,
      ).toBe(true);
      expect(refusedToTheDoctor(name, {}), name).toBeNull();
    }
  });

  it("never the yes, the verdicts, a branch, a pull, a merge, a push, a revert, a removal or a GPU", () => {
    for (const name of ["answer", "operate", "plan", "push", "remove", "revert", "gpu"]) {
      expect(refusedToTheDoctor(name, {}), name).toBe(NOT_THE_DOCTORS);
    }
    expect(refusedToTheDoctor("evaluate", { model: "m", verdicts: [] })).toBe(NOT_THE_DOCTORS);
    expect(refusedToTheDoctor("examine", { model: "m", branch: "b" })).toBe(NOT_THE_DOCTORS);
    expect(refusedToTheDoctor("examine", { model: "m", pull: true })).toBe(NOT_THE_DOCTORS);
    expect(refusedToTheDoctor("evaluate", { model: "m" })).toBeNull();
    // Every tool is either the doctor's, or refused to it: none is forgotten.
    const refused = tools.filter((each) => refusedToTheDoctor(each.name, {}) !== null);
    expect(refused.length + DOCTOR_TOOLS.length).toBe(tools.length);
  });
});
