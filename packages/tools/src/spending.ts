// What a plan that changes the weights may spend on GPUs, where one is rented (2026-11-30).

import { priceOf } from "@lobotoroboto/convex/shown";
import type { Doctor, PlannedGpu } from "./doctor";

/**
 * The GPU a plan that changes the weights would run on and the most it may spend, where one is
 * rented (2026-11-30): a training's, a merge's and a pull's alike, so that one yes allows that
 * GPU within the cap. Nothing where none is rented; the sentence that asks for `cap` where one
 * is and none was given.
 */
export async function spendingFor(
  doctor: Doctor,
  person: string,
  model: string,
  cap: number | undefined,
  what: string,
): Promise<
  { spending: { gpu: PlannedGpu; cap: number } | null } | { why: string; gpu: PlannedGpu }
> {
  const machine =
    doctor.gpus.runs === "hugging face" ? await doctor.gpus.machineFor(person, model) : null;
  if (!machine) return { spending: null };
  if (cap === undefined) {
    return {
      gpu: machine,
      why: `${what} would run on ${machine.machine}, at ${priceOf(machine.cents)}. Give \`cap\`: the most, in dollars, it may spend on GPUs. The person's one yes is to it.`,
    };
  }
  return { spending: { gpu: machine, cap: Math.max(1, Math.round(cap * 100)) } };
}
