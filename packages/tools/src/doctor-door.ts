// What LobotoRoboto's own doctor is told where it asks a tool for what is not its to do
// (docs/spec.md, sections 1 and 6). The records refuse it all the same, by the kind of its
// grant (packages/convex/convex/callers.ts): this only says so before anything is asked.

/** The tools the doctor reaches: it looks, places the request, plans, and reads how it went. */
export const DOCTOR_TOOLS = [
  "models",
  "search",
  "examine",
  "case",
  "facts",
  "train",
  "job",
  "evaluate",
  "log",
  "diff",
] as const;

/** What the doctor is told where a tool, or a part of one, is not its to use. */
export const NOT_THE_DOCTORS =
  "LobotoRoboto's doctor does not use this tool, or this part of it. Its part is to look, place the request and write the plan; the person pays in the window, and a judge apart gives the verdicts.";

/**
 * Why the doctor may not call this tool with this input, or nothing where it may: never the
 * yes (`answer`), never the verdicts (`evaluate` with `verdicts`), never a branch, a pull, a
 * merge, a push, a revert, a removal or a GPU of its own.
 */
export function refusedToTheDoctor(tool: string, input: Record<string, unknown>): string | null {
  if (!(DOCTOR_TOOLS as readonly string[]).includes(tool)) return NOT_THE_DOCTORS;
  if (tool === "evaluate" && input.verdicts !== undefined) return NOT_THE_DOCTORS;
  if (tool === "examine" && (input.branch !== undefined || input.pull !== undefined)) {
    return NOT_THE_DOCTORS;
  }
  return null;
}
