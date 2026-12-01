import { BY_ITSELF_UP_TO, dollarsOf, GPU_FOR_LOOKING, priceOf } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";

/** The most a yes to a GPU may spend, in dollars. */
const MOST_CAP = 10_000;

export const gpu = tool({
  name: "gpu",
  title: "A model's GPU: stop it, or ask for one with a cap",
  description: [
    "Stop a model's GPU now, to stop the billing: it needs no yes and only saves money. Work on it stops, and the model stays as it was.",
    `Or give \`cap\` (dollars): ask the person's yes to the GPU the model needs above ${priceOf(BY_ITSELF_UP_TO)}, for work that changes nothing (looking at its data before a plan, a check-up), for six hours, up to the cap. A change names its own GPU and cap with \`train\`.`,
    THE_YES,
    AGAIN,
    "Give `model`. How a GPU stands, its machine and its price, is `job`'s to say.",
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
        why:
          "The engine runs on LobotoRoboto's own computer. No GPU is rented for this model, " +
          "and nothing is billed by the minute.",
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
        "The GPU for this model was stopped. Hugging Face bills nothing more for it. Work " +
        "that was running on it was stopped too, and the model is as it was.",
      next: "Tell the person. A GPU starts again by itself when work on the model needs one.",
    };
  },
});
