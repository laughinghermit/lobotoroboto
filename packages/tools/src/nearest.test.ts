import { describe, expect, it } from "vitest";
import { KINDS } from "./kinds";
import { EXAMPLES, nearestExample } from "./nearest";
import type { ModelFacts } from "./shapes";
import TINY from "./tiny-models.json";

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
    expect(EXAMPLES).toContain("diffusion");
  });

  it("is the video example for a pipeline whose denoiser works in three dimensions", () => {
    for (const denoiser of ["UNet3DConditionModel", "WanTransformer3DModel"]) {
      const found = nearestExample(
        pipeline({ transformer: ["diffusers", denoiser], vae: ["diffusers", "AutoencoderKL"] }),
      );
      expect(found.example).toBe("diffusion");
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
    expect(found.example).toBe("diffusion");
  });

  it("names the edit example beside the image one, as a pipeline's parts cannot tell them apart", () => {
    // An editing pipeline names the same parts as one of words alone (FLUX Kontext's index is
    // FLUX's): only its call takes a picture to edit, and no look reads a call.
    const found = nearestExample(
      pipeline({
        transformer: ["diffusers", "FluxTransformer2DModel"],
        vae: ["diffusers", "AutoencoderKL"],
      }),
    );
    expect(found.example).toBe("diffusion");
    expect(found.why).toContain("image_edit");
    expect(found.why).toContain("the kind image");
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
    for (const group of [
      "text",
      "vision",
      "diffusion",
      "audio",
      "multimodal",
      "tabular",
      "robots",
    ]) {
      expect(EXAMPLES).toContain(group);
    }
  });

  it("is the group of what a classifier classifies, texts, words, pictures or sounds", () => {
    const cases: [string, string][] = [
      ["SomeForSequenceClassification", "text"],
      ["SomeForTokenClassification", "text"],
      ["SomeForImageClassification", "vision"],
      ["SomeForAudioClassification", "audio"],
    ];
    for (const [name, group] of cases) {
      const found = nearestExample(configured({ architectures: [name] }));
      expect(found.example, name).toBe(group);
      expect(found.why).toContain(name);
      expect(found.why).toContain("the kind classifier");
    }
  });

  it("is text to speech for a configuration that speaks, before one that reads sound", () => {
    const voiced = configured({
      architectures: ["SomeForConditionalGeneration"],
      num_mel_bins: 80,
      speaker_embedding_dim: 512,
    });
    expect(nearestExample(voiced).example).toBe("audio");
    const vocoder = configured({ architectures: ["SomeModel"], upsample_rates: [8, 8, 2, 2] });
    expect(nearestExample(vocoder).example).toBe("audio");
    // One that only reads sound writes what is said.
    const hears = configured({ architectures: ["SomeForConditionalGeneration"], num_mel_bins: 80 });
    expect(nearestExample(hears).example).toBe("audio");
  });

  it("is time series for a configuration that reads so many numbers and foretells so many", () => {
    for (const ahead of ["prediction_length", "horizon_length"]) {
      const found = nearestExample(
        configured({ architectures: ["SomeForPrediction"], context_length: 512, [ahead]: 96 }),
      );
      expect(found.example).toBe("tabular");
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
    expect(found.example).toBe("multimodal");
    // A language model alone stays the language example.
    expect(nearestExample(configured({ architectures: ["SomeForCausalLM"] })).example).toBe("text");
  });
});

describe("the nearest example for text to text and a missing word", () => {
  it("is text to text for an encoder and a decoder, before the language example", () => {
    for (const name of [
      "T5ForConditionalGeneration",
      "MarianMTModel",
      "BartForConditionalGeneration",
    ]) {
      const found = nearestExample(configured({ architectures: [name], is_encoder_decoder: true }));
      expect(found.example).toBe("text");
    }
    // One that also reads sound stays the speech example.
    const hears = configured({
      architectures: ["SomeForConditionalGeneration"],
      is_encoder_decoder: true,
      num_mel_bins: 80,
    });
    expect(nearestExample(hears).example).toBe("audio");
  });

  it("is fill in a missing word for a head that guesses one, and embedding for a bare encoder", () => {
    const found = nearestExample(configured({ architectures: ["SomeForMaskedLM"] }));
    expect(found.example).toBe("text");
    expect(found.why).toContain("SomeForMaskedLM");
    expect(nearestExample(configured({ architectures: ["SomeModel"] })).example).toBe("text");
  });
});

describe("the nearest example for sound", () => {
  it("is sound for a codec and a decoder, before text to text", () => {
    const found = nearestExample(
      configured({
        architectures: ["SomeForConditionalGeneration"],
        is_encoder_decoder: true,
        audio_encoder: { model_type: "encodec" },
        decoder: { num_codebooks: 4 },
        text_encoder: { model_type: "t5" },
      }),
    );
    expect(found.example).toBe("audio");
  });

  it("is text to speech for a model that speaks in a codec's codes", () => {
    for (const key of ["codec_config", "delay_pattern"]) {
      const found = nearestExample(
        configured({
          architectures: ["SomeForConditionalGeneration"],
          is_encoder_decoder: true,
          [key]: {},
        }),
      );
      expect(found.example).toBe("audio");
    }
  });

  it("says a diffusers pipeline of sounds has no shipped example", () => {
    const found = nearestExample(
      pipeline({
        unet: ["diffusers", "UNet2DConditionModel"],
        vocoder: ["transformers", "SpeechT5HifiGan"],
      }),
    );
    expect(found.example).toBe("diffusion");
    expect(found.why).toContain("no shipped example trains");
  });
});

describe("the nearest example for what sees in pictures", () => {
  it("is by the class that finds objects, outlines a picture or tells its depth", () => {
    const cases: [string, string][] = [
      ["DetrForObjectDetection", "vision"],
      ["RTDetrForObjectDetection", "vision"],
      ["SegformerForSemanticSegmentation", "vision"],
      ["Mask2FormerForUniversalSegmentation", "vision"],
      ["MaskFormerForInstanceSegmentation", "vision"],
      ["DepthAnythingForDepthEstimation", "vision"],
    ];
    for (const [name, example] of cases) {
      const found = nearestExample(configured({ architectures: [name] }));
      expect(found.example, name).toBe(example);
      expect(found.why).toContain(name);
    }
  });

  it("matches pictures and words for two encoders under a class that writes no text", () => {
    const found = nearestExample(
      configured({
        architectures: ["CLIPModel"],
        vision_config: { hidden_size: 32 },
        text_config: { hidden_size: 32 },
      }),
    );
    expect(found.example).toBe("vision");
    // One that writes text from a picture stays vision-language.
    const writes = nearestExample(
      configured({
        architectures: ["SomeModel", "SomeForConditionalGeneration"],
        vision_config: { hidden_size: 32 },
        text_config: { hidden_size: 32 },
      }),
    );
    expect(writes.example).toBe("multimodal");
  });
});

describe("the nearest example where two kinds could claim a model", () => {
  it("keeps each configuration with its truest example", () => {
    const cases: [Record<string, unknown>, string][] = [
      // Whisper: an encoder and a decoder, but it reads sound.
      [
        {
          architectures: ["WhisperForConditionalGeneration"],
          is_encoder_decoder: true,
          num_mel_bins: 80,
        },
        "audio",
      ],
      // A speech encoder and a text decoder put together.
      [
        {
          architectures: ["SpeechEncoderDecoderModel"],
          is_encoder_decoder: true,
          encoder: {},
          decoder: {},
        },
        "audio",
      ],
      // A picture encoder and a text decoder (TrOCR, Donut).
      [
        {
          architectures: ["VisionEncoderDecoderModel"],
          is_encoder_decoder: true,
          encoder: {},
          decoder: {},
        },
        "multimodal",
      ],
      // A classifier of sounds, by either name the library gives one.
      [{ architectures: ["ASTForAudioClassification"], num_mel_bins: 128 }, "audio"],
      [{ architectures: ["Wav2Vec2ForSequenceClassification"], conv_dim: [512] }, "audio"],
      // A model that writes word by word from a clip by CTC.
      [{ architectures: ["Wav2Vec2ForCTC"] }, "audio"],
      // CLIP: two encoders, no text written, never text to text.
      [{ architectures: ["CLIPModel"], vision_config: {}, text_config: {} }, "vision"],
      // MusicGen: a codec and a decoder, though it is an encoder and a decoder too.
      [
        {
          architectures: ["MusicgenForConditionalGeneration"],
          is_encoder_decoder: true,
          audio_encoder: {},
          decoder: {},
          text_encoder: {},
        },
        "audio",
      ],
      // A detector built on a text model's parts stays a detector.
      [{ architectures: ["SomeForObjectDetection"], text_config: {}, vision_config: {} }, "vision"],
    ];
    for (const [settings, example] of cases) {
      expect(nearestExample(configured(settings)).example, JSON.stringify(settings)).toBe(example);
    }
  });
});

describe("the kinds LobotoRoboto fine-tunes", () => {
  it("are each trained by an example that ships, and every example trains one of them", () => {
    const recipes = KINDS.flatMap((group) => group.recipes);
    expect([...recipes].sort()).toEqual([...EXAMPLES].sort());
  });
});

describe("the nearest example and the group examples' own dispatch", () => {
  it("agree on every tiny model the engine's tests build (engine/tests/test_groups.py)", () => {
    for (const tiny of TINY) {
      const files = tiny.files as string[];
      const facts: ModelFacts = {
        configuration: files.includes("model_index.json") ? "model_index.json" : "config.json",
        settings: tiny.settings,
        formats: {},
        repository: [{ path: "config.json", size: 1 }, ...files.map((path) => ({ path, size: 1 }))],
        folders: [],
      };
      const found = nearestExample(facts);
      expect(found.example, tiny.fixture).toBe(tiny.group);
      if (tiny.kind) expect(found.why, tiny.fixture).toContain(`the kind ${tiny.kind}`);
    }
  });
});
