import { describe, expect, it } from "vitest";
import { KINDS } from "./kinds";
import { EXAMPLES, nearestExample } from "./nearest";
import type { ModelFacts } from "./shapes";

/** A pipeline's raw facts: its model_index.json naming these parts, and nothing else. */
function pipeline(parts: Record<string, [string, string]>): ModelFacts {
  return {
    configuration: "model_index.json",
    settings: { _class_name: "SomePipeline", ...parts },
    formats: {},
    repository: [{ path: "model_index.json", size: 1 }],
    folders: Object.keys(parts),
  };
}

describe("the nearest example", () => {
  it("ships an example for clips", () => {
    expect(EXAMPLES).toContain("video");
  });

  it("is the video example for a pipeline whose denoiser works in three dimensions", () => {
    for (const denoiser of ["UNet3DConditionModel", "WanTransformer3DModel"]) {
      const found = nearestExample(
        pipeline({ transformer: ["diffusers", denoiser], vae: ["diffusers", "AutoencoderKL"] }),
      );
      expect(found.example).toBe("video");
      expect(found.why).toContain(denoiser);
    }
  });

  it("is the image example for a pipeline of pictures", () => {
    const found = nearestExample(
      pipeline({
        unet: ["diffusers", "UNet2DConditionModel"],
        vae: ["diffusers", "AutoencoderKL"],
      }),
    );
    expect(found.example).toBe("image");
  });

  it("names the edit example beside the image one, as a pipeline's parts cannot tell them apart", () => {
    // An editing pipeline names the same parts as one of words alone (FLUX Kontext's index is
    // FLUX's): only its call takes a picture to edit, and no look reads a call.
    expect(EXAMPLES).toContain("image_edit");
    const found = nearestExample(
      pipeline({
        transformer: ["diffusers", "FluxTransformer2DModel"],
        vae: ["diffusers", "AutoencoderKL"],
      }),
    );
    expect(found.example).toBe("image");
    expect(found.why).toContain("image_edit");
  });
});

/** A model's raw facts: its config.json as given, and nothing else at its top. */
function configured(settings: Record<string, unknown>): ModelFacts {
  return {
    configuration: "config.json",
    settings,
    formats: {},
    repository: [{ path: "config.json", size: 1 }],
    folders: [],
  };
}

describe("the nearest example, by what a configuration says", () => {
  it("ships an example for each kind", () => {
    for (const kind of ["vision_language", "text_to_speech", "classifier", "time_series"]) {
      expect(EXAMPLES).toContain(kind);
    }
  });

  it("is the classifier for a class of a classifier, of texts, words or pictures", () => {
    for (const name of [
      "SomeForSequenceClassification",
      "SomeForTokenClassification",
      "SomeForImageClassification",
    ]) {
      const found = nearestExample(configured({ architectures: [name] }));
      expect(found.example).toBe("classifier");
      expect(found.why).toContain(name);
    }
  });

  it("is text to speech for a configuration that speaks, before one that reads sound", () => {
    const voiced = configured({
      architectures: ["SomeForConditionalGeneration"],
      num_mel_bins: 80,
      speaker_embedding_dim: 512,
    });
    expect(nearestExample(voiced).example).toBe("text_to_speech");
    const vocoder = configured({ architectures: ["SomeModel"], upsample_rates: [8, 8, 2, 2] });
    expect(nearestExample(vocoder).example).toBe("text_to_speech");
    // One that only reads sound writes what is said.
    const hears = configured({ architectures: ["SomeForConditionalGeneration"], num_mel_bins: 80 });
    expect(nearestExample(hears).example).toBe("speech");
  });

  it("is time series for a configuration that reads so many numbers and foretells so many", () => {
    for (const ahead of ["prediction_length", "horizon_length"]) {
      const found = nearestExample(
        configured({ architectures: ["SomeForPrediction"], context_length: 512, [ahead]: 96 }),
      );
      expect(found.example).toBe("time_series");
      expect(found.why).toContain(ahead);
    }
  });

  it("is vision-language for a picture encoder and a language model, not language", () => {
    const found = nearestExample(
      configured({
        architectures: ["SomeForConditionalGeneration"],
        vision_config: { hidden_size: 32 },
        text_config: { hidden_size: 32 },
      }),
    );
    expect(found.example).toBe("vision_language");
    // A language model alone stays the language example.
    expect(nearestExample(configured({ architectures: ["SomeForCausalLM"] })).example).toBe(
      "language",
    );
  });
});

describe("the kinds LobotoRoboto fine-tunes", () => {
  it("are each trained by an example that ships, and every example trains one of them", () => {
    const recipes = KINDS.flatMap((group) => group.kinds.map((kind) => kind.recipe));
    expect([...recipes].sort()).toEqual([...EXAMPLES].sort());
  });
});
