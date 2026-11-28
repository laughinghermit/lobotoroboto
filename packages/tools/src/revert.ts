import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { kindWord } from "./git";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";

export const revert = tool({
  name: "revert",
  title: "Revert a commit",
  description: [
    "Revert a commit: ask the person's yes to give its tensors back the exact bytes from before, as a new commit. History only grows: nothing is rewritten.",
    "Give `model`, and `commit` (as `log` lists it, its hash or beginning, or a tag), or leave it out for HEAD. Where that is not one clear commit, nothing is asked and `choose_from` lists the commits that can be reverted. Refused when a later commit changed the same tensor: revert that one first.",
    THE_YES,
    AGAIN,
  ].join(" "),
  input: z.strictObject({ model: modelName, commit: z.string().min(1).max(64).optional(), again }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };
    let commit = input.commit;
    if (commit === undefined) {
      const commits = await doctor.records.history(caller.person, model.id);
      const [newest] = commits;
      if (!newest) {
        return {
          model: calledOf(model),
          asked: false as const,
          why: "Nothing was committed in this model.",
        };
      }
      // A copy with nothing kept since it was started: what it began with is not its own.
      if (newest.kind === "copy") {
        return {
          model: calledOf(model),
          asked: false as const,
          why: `Nothing was committed on this branch since it was started. What it began with is reverted on ${newest.copyOf ?? "the model it is a branch of"}, where it was committed.`,
        };
      }
      // The newest change, where it can be undone and is no undo itself: undoing an undo
      // would make again what the person had undone.
      if (!newest.canUndo || newest.kind === "undo") {
        const choose = commits.filter((each) => each.canUndo).slice(0, 30);
        return {
          model: calledOf(model),
          asked: false as const,
          why:
            choose.length === 0
              ? "None of its commits can be reverted now. `job` says what is staged."
              : newest.kind === "undo"
                ? "HEAD is a revert. Ask the person which commit to revert, and give its `commit`."
                : "HEAD cannot be reverted now. Ask the person which commit to revert, and give its `commit`.",
          choose_from: choose.map((each) => ({
            commit: each.id,
            kind: kindWord(each.kind),
            goal: each.goal,
            at: new Date(each.at).toISOString(),
          })),
        };
      }
      commit = newest.id;
    }
    const request = await doctor.records.askUndo(caller.person, commit, model.id, input.again);
    return {
      model: calledOf(model),
      asked: true as const,
      request,
      commit,
      next: `${ASK_THEM} The revert is committed the moment their yes is taken. \`log\` shows it.`,
    };
  },
});
