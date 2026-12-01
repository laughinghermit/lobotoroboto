import { dollarsOf, priceOf } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import {
  type Caller,
  type CommitKind,
  calledOf,
  type Doctor,
  type ModelRecord,
  readyModel,
  tool,
} from "./doctor";
import { modelName } from "./examine";
import { kindWord, shortHash } from "./git";
import { spendingFor } from "./spending";

/** What is said wherever one fact alone is asked to be changed: it is not, directly. */
export const NOT_ONE_FACT =
  "One fact alone is not changed directly. LobotoRoboto changes what a model knows by fine-tuning it with LoRA from a data set on the Hugging Face Hub: `train`. Help the person find or name a data set on the Hub that teaches it. After it, their facts are asked again: one whose answer moved is a finding, and they decide.";

/** What is said where a direct edit of tensors is asked for: it is no longer made. */
export const NO_DIRECT_EDIT =
  "A direct edit of tensors is no longer made. How readily a model refuses is taught with `train` and `refuses`, from a data set of the behaviour wanted; a specialist is taught for its use with `train`.";

export const plan = tool({
  name: "plan",
  title: "Plan a merge",
  description: [
    "Plan a merge (git merge) of another model of the person's into this one. It changes nothing: `operate` then asks the person's yes.",
    "Give `model`, `goal` (one plain sentence), `kind` merge and `from`, the other model: what it committed since the two last shared a commit comes in, each tensor whole. A tensor both changed is refused, naming the two commits.",
    "`cap`: dollars it may spend on GPUs, needed where a GPU is rented; the one yes allows that GPU within it.",
    "Every other change is a fine-tuning: `train`. One fact alone is not changed directly.",
    "Back come `plan`, what would change, what it is checked on, and what decides if it is committed.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    goal: z.string().min(1).max(200),
    // Optional only so that a plan without it is answered in a sentence that says what to do.
    kind: z.enum(["merge", "refuse_less", "refuse_more", "shrink"]).optional(),
    // The other model, whose commits come in.
    from: modelName.optional(),
    // The most it may spend on GPUs, in dollars, where one is rented (2026-11-30).
    cap: z.number().gt(0).max(10_000).optional(),
  }),
  onlyLooks: false, // it writes a plan down
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, planned: false as const };
    const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
    if (input.kind !== undefined && input.kind !== "merge") return no(NO_DIRECT_EDIT);
    if (input.from !== undefined && input.kind !== "merge") {
      return no("`from` names the model a merge brings commits from: give it with `kind` merge.");
    }
    if (input.kind === undefined) return no(`Give \`kind\` merge and \`from\`. ${NOT_ONE_FACT}`);
    return await aMerge(doctor, caller, model, { ...input, kind: "merge" });
  },
});

/**
 * A plan of a merge: what another of the person's models committed since the point the two
 * last shared comes in, its tensors laid over whole. What comes in, and whether it can, is
 * the records' to settle from both logs: they refuse a collision in a sentence that names
 * the two changes. Nothing changes.
 */
async function aMerge(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  input: { goal: string; from?: string | undefined; cap?: number | undefined } & Record<
    string,
    unknown
  >,
) {
  const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
  if (input.from === undefined) {
    return no("A merge names the model whose commits come in: give `from`.");
  }
  const others = Object.entries(input).filter(
    ([key, value]) =>
      value !== undefined && !["model", "goal", "kind", "from", "cap"].includes(key),
  );
  if (others.length > 0) return no("A merge takes `model`, `goal`, `from` and `cap` alone.");
  const from = await doctor.records.model(caller.person, input.from);
  if (!from)
    return no(`${input.from} was never cloned or branched here. \`models\` lists the person's.`);
  // Where a GPU is rented, it names it, its price and the most it may spend (2026-11-30).
  const spent = await spendingFor(doctor, caller.person, model.id, input.cap, "This merge");
  if ("why" in spent) return no(spent.why);
  const merge = await doctor.records.planMerge(
    caller.person,
    model.id,
    from.id,
    input.goal,
    ...(spent.spending ? [spent.spending] : []),
  );
  const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
  return {
    model: calledOf(model),
    planned: true as const,
    plan: merge.plan,
    kind: kindWord("merge"),
    from: merge.of,
    ...(merge.hash ? { from_head: shortHash(merge.hash) } : {}),
    since: merge.shared
      ? (shortHash(merge.since) ?? "a commit made before commits had a hash")
      : "the model on the Hub: the two shared no commit",
    came: merge.came.map((each) => ({
      kind: each.kind === "copy" ? "branch" : kindWord(each.kind as CommitKind),
      goal: each.goal,
      ...(each.hash ? { hash: shortHash(each.hash) } : {}),
    })),
    would_change: `${count(merge.came.length, "commit", "commits")} of ${merge.of} would come in: ${count(merge.tensors, "tensor", "tensors")} laid over, each whole, as ${merge.of} has it. No numbers are mixed.`,
    checked_on:
      "Every test of this model's commits that stand, run before and after and judged by you, and how far each tensor that comes moved.",
    kept: merge.refusesLess
      ? "Never by itself: a commit that comes made the model refuse less. Only the person commits it, in the form their app shows them."
      : "If none of the tests fails or changed, in your judgment. It can be reverted as one commit.",
    ...(merge.beside > 0
      ? {
          not_brought: `${count(merge.beside, "fine-tuning", "fine-tunings")} kept beside ${merge.of} changed none of its tensors, and ${merge.beside === 1 ? "is" : "are"} not brought: ${merge.beside === 1 ? "it stays" : "they stay"} with ${merge.of}.`,
        }
      : {}),
    ...(spent.spending
      ? {
          gpu: spent.spending.gpu.machine,
          price: priceOf(spent.spending.gpu.cents),
          cap: dollarsOf(spent.spending.cap),
        }
      : {}),
    changed: "Nothing. A plan changes nothing.",
    next: "Tell the person what comes in, what it is checked on and what decides if it is committed. Then use `operate` to ask for their yes.",
  };
}
