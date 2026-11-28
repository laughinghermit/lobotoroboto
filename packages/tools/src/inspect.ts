import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { layerNumber, layerNumbers } from "./layers";

export const inspect = tool({
  name: "inspect",
  title: "Look inside a model",
  description: [
    "Look inside a model at one question: watch the answer form layer by layer (the logit lens), and find where a fact is recalled (causal tracing).",
    "Give `model`, `prompt` (a sentence to continue) and `top` (1 to 10, 3 by default). Give `subject` too, which stands in the prompt exactly once, to find the layers that carry it: the prompt runs with the subject blurred, and the clean state is put back one layer at a time.",
    "Layers count from 1, as the window counts them. Back come `layers`, what the model would answer if it stopped after each and how sure it would be (early layers give noise), and with `subject`, `recalled`.",
    "Where a fact is recalled is a hint at where an edit would go, not a proof. The window shows the look too. It only looks.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    prompt: z.string().min(1).max(2000),
    top: z.number().int().min(1).max(10).optional(),
    subject: z.string().min(1).max(200).optional(),
  }),
  onlyLooks: true,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return model;
    const seen = await doctor.engine.lens(model, input.prompt, input.top ?? 3);
    const found =
      input.subject === undefined
        ? null
        : await doctor.engine.trace(model, input.prompt, input.subject);
    // One record of the look, so that the person can read it too, in the window.
    await doctor.records.recordInside(caller.person, model.id, {
      prompt: input.prompt,
      lens: seen.layers,
      ...(found && input.subject !== undefined ? { trace: { subject: input.subject, found } } : {}),
    });
    return {
      model: calledOf(model),
      prompt: input.prompt,
      layers: seen.layers.map((each) => ({ ...each, layer: layerNumber(each.layer) })),
      ...(model.layers ? { of_layers: model.layers } : {}),
      ...(found
        ? {
            recalled: {
              subject: input.subject,
              // The model's own word, to be quoted.
              answer: found.answer,
              sure: found.probability,
              with_the_subject_blurred: found.corrupted,
              // For each layer, from layer 1 to the last: how sure it is of that answer again, once
              // the clean state is put back after that layer.
              brought_back_by_layer: found.restored,
              layers_an_edit_would_try: layerNumbers(found.candidates),
              // In a hybrid: how each layer mixes its tokens, in the order of the layers above.
              ...(found.mixing ? { how_each_layer_mixes_its_tokens: found.mixing } : {}),
            },
          }
        : {}),
    };
  },
});
