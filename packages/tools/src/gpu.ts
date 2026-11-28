import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";

export const gpu = tool({
  name: "gpu",
  title: "Stop the model's GPU",
  description: [
    "Stop a model's GPU now, to stop the billing: it needs no yes and only saves money. Work on it stops, and the model stays as it was.",
    "Give `model`. How a GPU stands, its machine and its price, is `job`'s to say.",
  ].join(" "),
  input: z.strictObject({ model: modelName }),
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
