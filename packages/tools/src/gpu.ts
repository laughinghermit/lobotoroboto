import { dollarsOf, GPU_FOR_LOOKING, priceOf } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";
import { ASK_THEM, again } from "./operate";

/** The most a yes to a GPU may spend, in dollars. */
const MOST_CAP = 10_000;

export const gpu = tool({
  name: "gpu",
  title: "Stop a model's GPU",
  description: [
    "Stop a model's GPU now: it needs no yes. Work on it stops, and the model stays as it was.",
    "Give `model`. How a GPU stands is `job`'s to say.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    cap: z.number().gt(0).max(MOST_CAP).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await doctor.records.model(caller.person, input.model);
    if (!model) {
      return {
        model: input.model,
        stopped: false as const,
        why: "This model was never cloned. Use `examine` first.",
      };
    }
    if (doctor.gpus.runs === "here") {
      return {
        model: calledOf(model),
        stopped: false as const,
        why: "The engine runs on this machine: no GPU job runs for this model, and there is none to stop.",
      };
    }
    if (input.cap !== undefined) {
      // The GPU work on the model would run on, as the records pick it: the person's yes is
      // to that machine, at its price, up to the cap, for six hours.
      const machine = await doctor.gpus.machineFor(caller.person, model.id);
      if (!machine) {
        return { model: calledOf(model), asked: false as const, why: "No GPU is rented here." };
      }
      const cap = Math.max(1, Math.round(input.cap * 100));
      const request = await doctor.records.askGpu(
        caller.person,
        model.id,
        machine,
        cap,
        input.again,
      );
      return {
        model: calledOf(model),
        asked: true as const,
        request,
        would_start: {
          gpu: machine.machine,
          price: priceOf(machine.cents),
          cap: dollarsOf(cap),
          how: GPU_FOR_LOOKING,
        },
        next: `${ASK_THEM} Once they said yes, the work that needed it starts it: ask again.`,
      };
    }
    const done = await doctor.gpus.stop(caller.person, model.id);
    if (!done.stopped) {
      return {
        model: calledOf(model),
        stopped: false as const,
        why: done.why ?? "No GPU runs for this model.",
      };
    }
    return {
      model: calledOf(model),
      stopped: true as const,
      line:
        "The GPU for this model was stopped. Work that was running on it was stopped too, " +
        "and the model is as it was.",
      next: "Tell the person. A GPU starts again by itself when work on the model needs one.",
    };
  },
});
