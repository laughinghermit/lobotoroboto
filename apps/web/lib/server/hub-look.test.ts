import { readFileSync } from "node:fs";
import { join } from "node:path";
import { HubApiError } from "@huggingface/hub";
import { look } from "@lobotoroboto/tools";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineRefused } from "./engine";
import {
  AWAITED,
  CODE,
  familyOf,
  filesAt,
  isFlat,
  layersOf,
  lookOnTheHub,
  MORE_THAN_TEXT,
  needsOwnCode,
  OTHER_PARTS,
  PART_SETTINGS,
  PART_VARIANT,
  PART_WEIGHTS,
  pullRequestTarget,
  QUANTIZED_NOT_STORED_BACK,
  QUANTIZED_OPENED,
  revisionOnTheHub,
  SAID,
  SAID_OF_IMAGES,
  SMALL,
  textKind,
  WEIGHTS,
} from "./hub-look";

vi.mock("@huggingface/hub", async (original) => ({
  ...(await original<typeof import("@huggingface/hub")>()),
  modelInfo: vi.fn(),
  listFiles: vi.fn(),
  listCommits: vi.fn(),
  fileExists: vi.fn(),
  downloadFile: vi.fn(),
  parseSafetensorsMetadata: vi.fn(),
}));
const hub = await import("@huggingface/hub");

const SMOL = "HuggingFaceTB/SmolLM2-360M-Instruct";
const REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951";
const SHA = "e".repeat(64);

/** A model as the Hub describes it, and the files at the top of its repository. */
function onTheHub(
  facts: Record<string, unknown> = {},
  files: { path: string; size: number; lfs?: boolean; type?: string }[] = SMOL_FILES,
) {
  vi.mocked(hub.modelInfo).mockResolvedValue({
    id: "1",
    name: SMOL,
    private: false,
    gated: false,
    likes: 1,
    downloads: 1,
    updatedAt: new Date(0),
    sha: REVISION,
    config: { architectures: ["LlamaForCausalLM"], model_type: "llama" },
    cardData: { license: "apache-2.0" },
    safetensors: { parameters: { BF16: 361_821_120 }, total: 361_821_120 },
    tags: ["transformers", "safetensors"],
    ...facts,
  } as never);
  // The configuration file itself, which holds what the Hub's summary leaves out.
  vi.mocked(hub.downloadFile).mockResolvedValue(
    new Blob([JSON.stringify({ model_type: "llama", num_hidden_layers: 32 })]),
  );
  vi.mocked(hub.listFiles).mockImplementation(async function* () {
    for (const file of files) {
      yield {
        type: (file.type ?? "file") as "file",
        path: file.path,
        size: file.lfs ? 134 : file.size,
        oid: "b".repeat(40),
        ...(file.lfs ? { lfs: { oid: SHA, size: file.size, pointerSize: 134 } } : {}),
      };
    }
  });
}

const SMOL_FILES = [
  { path: ".gitattributes", size: 1519 },
  { path: "README.md", size: 3837 },
  { path: "config.json", size: 846 },
  { path: "generation_config.json", size: 132 },
  { path: "model.safetensors", size: 723_674_912, lfs: true },
  { path: "onnx", size: 0, type: "directory" },
  { path: "special_tokens_map.json", size: 655 },
  { path: "tokenizer.json", size: 2_104_556 },
  { path: "tokenizer_config.json", size: 3764 },
  { path: "vocab.json", size: 800_662 },
];

afterEach(() => {
  vi.mocked(hub.modelInfo).mockReset();
  vi.mocked(hub.listFiles).mockReset();
  vi.mocked(hub.fileExists).mockReset();
  vi.mocked(hub.downloadFile).mockReset();
});

describe("the app's look at a model on the Hub", () => {
  it("says what a model is, and names only the files that are ever read", async () => {
    onTheHub();
    const seen = await lookOnTheHub(SMOL);
    expect(seen).toEqual({
      repo: SMOL,
      revision: REVISION,
      license: "apache-2.0",
      gated: false,
      files: [
        { path: "config.json", size: 846, sha256: null, blob: "b".repeat(40) },
        { path: "generation_config.json", size: 132, sha256: null, blob: "b".repeat(40) },
        // A large file is told by its sha256 and its real size, not by its pointer's.
        { path: "model.safetensors", size: 723_674_912, sha256: SHA, blob: "b".repeat(40) },
        { path: "special_tokens_map.json", size: 655, sha256: null, blob: "b".repeat(40) },
        { path: "tokenizer.json", size: 2_104_556, sha256: null, blob: "b".repeat(40) },
        { path: "tokenizer_config.json", size: 3764, sha256: null, blob: "b".repeat(40) },
        // The tokenizer's words kept the older way: a recipe may read them.
        { path: "vocab.json", size: 800_662, sha256: null, blob: "b".repeat(40) },
      ],
      size: 726_585_527,
      parameters: 361_821_120,
      family: "llama",
      why_not: null,
      access: "public",
      layers: 32,
      // The raw facts an agent writes a recipe from, as the engine's own look gives them.
      facts: {
        configuration: "config.json",
        settings: { model_type: "llama", num_hidden_layers: 32 },
        formats: { BF16: 361_821_120 },
        repository: SMOL_FILES.filter((file) => file.type !== "directory").map((file) => ({
          path: file.path,
          size: file.size,
        })),
        folders: ["onnx"],
      },
    });
    // The files are listed at the revision that was named, and with nobody's token.
    expect(vi.mocked(hub.listFiles).mock.calls[0]?.[0]).toEqual({
      repo: { type: "model", name: SMOL },
      revision: REVISION,
    });
    expect(vi.mocked(hub.modelInfo).mock.calls[0]?.[0]).not.toHaveProperty("accessToken");
  });

  it("says how many layers a model has from its configuration, and never guesses", async () => {
    expect(layersOf({ num_hidden_layers: 32 })).toBe(32);
    expect(layersOf({ n_layer: 12 })).toBe(12);
    expect(layersOf({ num_hidden_layers: 4, n_layer: 12 })).toBe(4);
    expect(layersOf({})).toBeNull();
    expect(layersOf({ num_hidden_layers: "32" })).toBeNull();
    expect(layersOf({ num_hidden_layers: 0 })).toBeNull();
    expect(layersOf({ num_hidden_layers: 2.5 })).toBeNull();

    // The older way a file is written, as GPT-2's is.
    onTheHub();
    vi.mocked(hub.downloadFile).mockResolvedValue(
      new Blob([JSON.stringify({ model_type: "gpt2", n_layer: 12 })]),
    );
    expect((await lookOnTheHub(SMOL)).layers).toBe(12);
    // A file that cannot be read, or names no layers, says nothing, and the model is not
    // turned away for it.
    vi.mocked(hub.downloadFile).mockRejectedValue(new Error("down"));
    expect(await lookOnTheHub(SMOL)).toMatchObject({ layers: null, family: "llama" });
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob(["not json"]));
    expect((await lookOnTheHub(SMOL)).layers).toBeNull();
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify({ a: 1 })]));
    expect((await lookOnTheHub(SMOL)).layers).toBeNull();
    // The person's own token is the one that reads it, and it is never said.
    vi.mocked(hub.downloadFile).mockClear();
    await lookOnTheHub(SMOL, "hf_oauth_a-token-of-eves");
    expect(vi.mocked(hub.downloadFile).mock.calls[0]?.[0]).toMatchObject({
      path: "config.json",
      revision: REVISION,
      accessToken: "hf_oauth_a-token-of-eves",
    });
  });

  it("says why a model is not opened", async () => {
    // With nobody's token, whether the person is let into a gated model is not known.
    onTheHub({ gated: "auto" });
    expect((await lookOnTheHub(SMOL)).why_not).toBe(SAID.gatedSignIn);

    onTheHub(
      {},
      SMOL_FILES.filter((file) => file.path !== "model.safetensors"),
    );
    expect((await lookOnTheHub(SMOL)).why_not).toBe(SAID.noSafetensors);

    onTheHub(
      {},
      SMOL_FILES.filter((file) => file.path !== "config.json"),
    );
    expect((await lookOnTheHub(SMOL)).why_not).toBe(SAID.noConfiguration);
    // A single file of weights, of its own name, with no configuration, as ComfyUI keeps one.
    onTheHub({}, [
      { path: "README.md", size: 10 },
      { path: "Some-Image-FP8.safetensors", size: 7_000_000_000, lfs: true },
    ]);
    expect((await lookOnTheHub(SMOL)).why_not).toBe(SAID.noConfiguration);

    // A model that names code of its own is opened by the library's own class where the
    // library has one, which only the engine can say: nothing is said against it here.
    onTheHub({ config: { model_type: "llama", auto_map: { AutoModelForCausalLM: "x.Y" } } });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: "llama", why_not: null });
    onTheHub({ tags: ["transformers", "custom_code"] });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: "llama", why_not: null });
  });

  it("says, as a plain fact, that only a model's own code opens it, and reads its code", async () => {
    const withCode = [
      ...SMOL_FILES,
      { path: "modeling_mine.py", size: 900 },
      { path: "configuration_mine.py", size: 300 },
      { path: "nested/more.py", size: 10 },
      { path: "mine.cpython-312.pyc", size: 10 },
    ];
    const own = {
      model_type: "mine-made-up",
      architectures: ["MineForCausalLM"],
      auto_map: { AutoModelForCausalLM: "modeling_mine.MineForCausalLM" },
      num_hidden_layers: 4,
    };
    onTheHub({ config: own }, withCode);
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(own)]));
    const seen = look.parse(await lookOnTheHub(SMOL));
    expect(seen).toMatchObject({ family: "mine-made-up", why_not: null });
    expect(seen.runs_own_code).toBe(true);
    expect(seen.files.map((file) => file.path)).toEqual(
      expect.arrayContaining(["configuration_mine.py", "modeling_mine.py"]),
    );
    expect(seen.files.map((file) => file.path)).not.toContain("nested/more.py");
    expect(seen.files.map((file) => file.path)).not.toContain("mine.cpython-312.pyc");

    // A model the library opens with a class of its own is never told of, whatever code it
    // names, and none of its code is read.
    const library = { ...own, model_type: "llama", architectures: ["LlamaForCausalLM"] };
    onTheHub({ config: library }, withCode);
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(library)]));
    const plain = await lookOnTheHub(SMOL);
    expect(plain.runs_own_code).toBeUndefined();
    expect(plain.files.some((file) => file.path.endsWith(".py"))).toBe(false);
  });

  it("counts a pipeline's parts from their files' headers, and its denoiser's apart", async () => {
    const parts = [
      { path: "model_index.json", size: 500 },
      { path: "transformer/config.json", size: 900 },
      { path: "transformer/diffusion_pytorch_model.safetensors", size: 5_676_070_648, lfs: true },
      { path: "vae/config.json", size: 500 },
      { path: "vae/diffusion_pytorch_model.safetensors", size: 507_591_892, lfs: true },
      { path: "text_encoder/config.json", size: 600 },
      { path: "text_encoder/model-00001-of-00002.safetensors", size: 9_000_000_000, lfs: true },
      { path: "text_encoder/model-00002-of-00002.safetensors", size: 2_000_000_000, lfs: true },
      { path: "tokenizer/tokenizer_config.json", size: 806 },
      { path: "scheduler/scheduler_config.json", size: 313 },
    ];
    const index = {
      _class_name: "WanPipeline",
      transformer: ["diffusers", "WanTransformer3DModel"],
      vae: ["diffusers", "AutoencoderKLWan"],
      text_encoder: ["transformers", "UMT5EncoderModel"],
      tokenizer: ["transformers", "T5TokenizerFast"],
      scheduler: ["diffusers", "UniPCMultistepScheduler"],
    };
    // The Hub's own count of a pipeline is its denoiser's alone.
    onTheHub(
      {
        config: undefined,
        safetensors: { parameters: { F32: 1_418_996_800 }, total: 1_418_996_800 },
      },
      parts,
    );
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(index)]));
    const counts: Record<string, number> = {
      "transformer/diffusion_pytorch_model.safetensors": 1_418_996_800,
      "vae/diffusion_pytorch_model.safetensors": 126_892_531,
      "text_encoder/model-00001-of-00002.safetensors": 4_500_000_000,
      "text_encoder/model-00002-of-00002.safetensors": 1_180_000_000,
    };
    vi.mocked(hub.parseSafetensorsMetadata).mockImplementation((async (asked: {
      path: string;
    }) => ({
      sharded: false,
      header: {},
      filepaths: [asked.path],
      parameterCount: { F32: counts[asked.path] ?? 0 },
    })) as never);
    const seen = look.parse(await lookOnTheHub("made-up/wan"));
    expect(seen.parameters).toBe(7_225_889_331);
    expect(seen.denoiser_parameters).toBe(1_418_996_800);
    // Each file of weights' header alone, by its path: never a file that is not weights.
    const read = vi.mocked(hub.parseSafetensorsMetadata).mock.calls.map((call) => call[0].path);
    expect(read.sort()).toEqual(Object.keys(counts).sort());
    // Where a header cannot be read, the Hub's own count stands, and no part is counted.
    vi.mocked(hub.parseSafetensorsMetadata).mockRejectedValue(new Error("down"));
    onTheHub(
      {
        config: undefined,
        safetensors: { parameters: { F32: 1_418_996_800 }, total: 1_418_996_800 },
      },
      parts,
    );
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(index)]));
    const unread = look.parse(await lookOnTheHub("made-up/wan"));
    expect(unread.parameters).toBe(1_418_996_800);
    expect(unread.denoiser_parameters).toBeUndefined();
    vi.mocked(hub.parseSafetensorsMetadata).mockReset();
  });

  it("reads an image model by its parts, as the engine does, and only what is in safetensors", async () => {
    const parts = [
      { path: ".gitattributes", size: 10 },
      { path: "README.md", size: 10 },
      { path: "model_index.json", size: 500 },
      { path: "v1-5-pruned.safetensors", size: 4_000_000_000, lfs: true },
      { path: "unet/config.json", size: 900 },
      { path: "unet/diffusion_pytorch_model.safetensors", size: 1_293_583_616, lfs: true },
      { path: "unet/diffusion_pytorch_model.fp16.safetensors", size: 646_813_304, lfs: true },
      { path: "unet/diffusion_pytorch_model.bin", size: 1_293_693_493, lfs: true },
      { path: "vae/config.json", size: 500 },
      { path: "vae/diffusion_pytorch_model.safetensors", size: 334_643_276, lfs: true },
      { path: "text_encoder/config.json", size: 600 },
      { path: "text_encoder/model.safetensors", size: 492_265_879, lfs: true },
      { path: "tokenizer/vocab.json", size: 1_059_962 },
      { path: "tokenizer/merges.txt", size: 524_619 },
      { path: "tokenizer/tokenizer_config.json", size: 806 },
      { path: "scheduler/scheduler_config.json", size: 313 },
      { path: "scheduler/.ipynb_checkpoints/scheduler_config-checkpoint.json", size: 209 },
    ];
    const index = {
      _class_name: "StableDiffusionPipeline",
      unet: ["diffusers", "UNet2DConditionModel"],
      vae: ["diffusers", "AutoencoderKL"],
      text_encoder: ["transformers", "CLIPTextModel"],
      tokenizer: ["transformers", "CLIPTokenizer"],
      scheduler: ["diffusers", "PNDMScheduler"],
      safety_checker: [null, null],
    };
    onTheHub({ config: undefined, cardData: { license: "creativeml-openrail-m" } }, parts);
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(index)]));
    const seen = look.parse(await lookOnTheHub("tiny/image"));
    expect(seen).toMatchObject({
      kind: "image",
      family: "StableDiffusionPipeline",
      why_not: null,
      license: "creativeml-openrail-m",
      layers: null,
    });
    expect(seen.files.map((file) => file.path)).toEqual([
      "model_index.json",
      "scheduler/scheduler_config.json",
      "text_encoder/config.json",
      "text_encoder/model.safetensors",
      "tokenizer/merges.txt",
      "tokenizer/tokenizer_config.json",
      "tokenizer/vocab.json",
      "unet/config.json",
      "unet/diffusion_pytorch_model.safetensors",
      "vae/config.json",
      "vae/diffusion_pytorch_model.safetensors",
    ]);
    // A revision of it, for a pull, holds the same files: each part's, in its folder.
    onTheHub({ config: undefined }, parts);
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(index)]));
    const atRevision = await filesAt("tiny/image", REVISION, null);
    expect(atRevision.map((file) => file.path)).toEqual(seen.files.map((file) => file.path));
    expect(vi.mocked(hub.listFiles).mock.lastCall?.[0]).toMatchObject({ recursive: true });
    // A part that keeps its weights in another format only is not opened.
    const pickled = parts.filter((file) => !file.path.startsWith("unet/diffusion_pytorch_model."));
    onTheHub({ config: undefined }, [
      ...pickled,
      { path: "unet/diffusion_pytorch_model.bin", size: 10, lfs: true },
    ]);
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(index)]));
    expect((await lookOnTheHub("tiny/image")).why_not).toBe(
      SAID_OF_IMAGES.notInSafetensors("unet"),
    );
    // A part of the model's own code is not opened either.
    onTheHub({ config: undefined }, parts);
    vi.mocked(hub.downloadFile).mockResolvedValue(
      new Blob([JSON.stringify({ ...index, unet: ["my_models.unet", "Mine"] })]),
    );
    expect((await lookOnTheHub("tiny/image")).why_not).toBe(SAID_OF_IMAGES.ownCode("unet"));
    // A part whose code is a file in its own folder, and a pipeline in a file at the top, are
    // fetched with it, and it is said to run its own code, as diffusers opens it.
    onTheHub({ config: undefined }, [
      ...parts,
      { path: "unet/my_unet.py", size: 100 },
      { path: "my_pipeline.py", size: 100 },
      { path: "other.py", size: 100 },
    ]);
    vi.mocked(hub.downloadFile).mockResolvedValue(
      new Blob([
        JSON.stringify({
          ...index,
          _class_name: ["my_pipeline", "MyPipeline"],
          unet: ["my_unet", "MyUNet"],
        }),
      ]),
    );
    const own = await lookOnTheHub("tiny/image");
    expect(own).toMatchObject({ why_not: null, runs_own_code: true, family: "MyPipeline" });
    expect(own.files.map((file) => file.path)).toEqual(
      expect.arrayContaining(["unet/my_unet.py", "my_pipeline.py"]),
    );
    expect(own.files.map((file) => file.path)).not.toContain("other.py");
    // Two text encoders, as SDXL has, are trained.
    onTheHub({ config: undefined }, parts);
    vi.mocked(hub.downloadFile).mockResolvedValue(
      new Blob([JSON.stringify({ ...index, text_encoder_2: ["transformers", "CLIPTextModel"] })]),
    );
    expect((await lookOnTheHub("tiny/image")).why_not).toBeNull();
    // One with no autoencoder, which works on the pixels themselves, is not opened.
    onTheHub({ config: undefined }, parts);
    const { vae: _vae, ...pixels } = index;
    vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(pixels)]));
    expect((await lookOnTheHub("tiny/image")).why_not).toBe(SAID_OF_IMAGES.notTrained);
  });

  it("judges whether only a model's own code opens it as the engine does, and leaves the rest to the engine", async () => {
    const map = { auto_map: { AutoModel: "x.Y" } };
    expect(needsOwnCode({ model_type: "llama", ...map })).toBe(false);
    expect(needsOwnCode({ model_type: "phi3", architectures: ["Phi3ForCausalLM"], ...map })).toBe(
      false,
    );
    expect(needsOwnCode({ model_type: "made-up-kind", ...map })).toBe(true);
    expect(needsOwnCode({ model_type: "llama", architectures: ["MineForCausalLM"], ...map })).toBe(
      true,
    );
    expect(needsOwnCode({ model_type: "made-up-kind" })).toBe(false);
    expect(needsOwnCode(null)).toBe(false);

    // A kind the app cannot judge is left to the engine: nothing is said against it.
    onTheHub({ config: { model_type: "mamba" } });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: "mamba", why_not: null });
    // Any other model is its own kind, which a recipe trains: nothing is said against it.
    onTheHub({ config: { model_type: "t5", is_encoder_decoder: true } });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: "t5", why_not: null });
    onTheHub({ config: { model_type: "gemma3", vision_config: {}, text_config: {} } });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: "gemma3", why_not: null });
    onTheHub({ config: { architectures: ["X"] } });
    expect((await lookOnTheHub(SMOL)).why_not).toBe(SAID.noKind);
    onTheHub({ config: undefined });
    expect(await lookOnTheHub(SMOL)).toMatchObject({ family: null, why_not: null });
  });

  it("takes the weights in parts, and nothing that only looks like them", async () => {
    onTheHub({}, [
      { path: "config.json", size: 10 },
      { path: "model-00001-of-00002.safetensors", size: 5, lfs: true },
      { path: "model-00002-of-00002.safetensors", size: 6, lfs: true },
      { path: "model.safetensors.index.json", size: 7 },
      { path: "adapter_model.safetensors", size: 8, lfs: true },
      { path: "pytorch_model.bin", size: 9, lfs: true },
      { path: "modeling_custom.py", size: 1 },
    ]);
    const seen = await lookOnTheHub(SMOL);
    expect(seen.files.map((file) => file.path)).toEqual([
      "config.json",
      "model-00001-of-00002.safetensors",
      "model-00002-of-00002.safetensors",
      "model.safetensors.index.json",
    ]);
    expect(seen.size).toBe(28);
  });

  it("takes weights whose pieces are numbered with six digits, as DeepSeek and Kimi number them", async () => {
    onTheHub({}, [
      { path: "config.json", size: 10 },
      { path: "model-00001-of-000163.safetensors", size: 5, lfs: true },
      { path: "model-000163-of-000163.safetensors", size: 6, lfs: true },
    ]);
    const seen = await lookOnTheHub(SMOL);
    expect(seen.files.map((file) => file.path)).toEqual([
      "config.json",
      "model-00001-of-000163.safetensors",
      "model-000163-of-000163.safetensors",
    ]);
  });

  it("takes Qwen 3.5's own name for weights, and the files that say how images are read", async () => {
    onTheHub({}, [
      { path: "config.json", size: 10 },
      { path: "model.safetensors-00001-of-00001.safetensors", size: 5, lfs: true },
      { path: "model.safetensors-1-of-1.safetensors", size: 5, lfs: true },
      { path: "preprocessor_config.json", size: 1 },
      { path: "processor_config.json", size: 2 },
      { path: "video_preprocessor_config.json", size: 3 },
      { path: "image_config.json", size: 4 },
    ]);
    const seen = await lookOnTheHub(SMOL);
    expect(seen.files.map((file) => file.path)).toEqual([
      "config.json",
      "model.safetensors-00001-of-00001.safetensors",
      "preprocessor_config.json",
      "processor_config.json",
      "video_preprocessor_config.json",
    ]);
    expect(seen.why_not).toBeNull();
  });

  describe("of a model that also reads images or sound", () => {
    const WHOLE = {
      model_type: "qwen3_5",
      vision_config: { model_type: "qwen3_5" },
      text_config: { model_type: "qwen3_5_text", num_hidden_layers: 24 },
    };

    it("opens its language model alone where its configuration names it apart, and says so", async () => {
      // The Hub's summary may hold the whole configuration, or only a part of it: the file
      // is what is read for the language model, as the engine reads it.
      for (const summary of [WHOLE, { model_type: "qwen3_5" }]) {
        onTheHub({ config: summary });
        vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(WHOLE)]));
        const seen = await lookOnTheHub(SMOL);
        expect(seen).toMatchObject({
          family: "qwen3_5_text",
          why_not: null,
          layers: 24,
          language_model_only: SAID.languageModelOnly,
        });
      }
      expect(look.parse(await lookOnTheHub(SMOL)).language_model_only).toBe(SAID.languageModelOnly);
    });

    it("opens alone the language model a configuration writes at the top, as Qwen2.5-VL's", async () => {
      const FLAT = {
        model_type: "qwen2_5_vl",
        num_hidden_layers: 28,
        hidden_size: 3584,
        vision_config: { depth: 32 },
      };
      expect(isFlat(FLAT)).toBe(true);
      expect(familyOf(FLAT)).toEqual({ family: "qwen2_5_vl", alone: true });
      // The Hub's summary holds only its kind: the file says the rest.
      onTheHub({ config: { model_type: "qwen2_5_vl" } });
      vi.mocked(hub.downloadFile).mockResolvedValue(new Blob([JSON.stringify(FLAT)]));
      expect(await lookOnTheHub(SMOL)).toMatchObject({
        family: "qwen2_5_vl",
        why_not: null,
        layers: 28,
        language_model_only: SAID.languageModelOnly,
      });
      expect(isFlat({ model_type: "x", vision_config: {} })).toBe(false);
      expect(isFlat({ ...FLAT, is_encoder_decoder: true })).toBe(false);
      expect(isFlat({ ...FLAT, text_config: {} })).toBe(false);
    });

    it("leaves what only the library can tell to the engine, and says nothing against it", async () => {
      // Whether the library has a class that writes text for that language model is the
      // engine's to say: nothing is refused here.
      onTheHub({ config: { ...WHOLE, text_config: { model_type: "never_heard_of" } } });
      expect(await lookOnTheHub(SMOL)).toMatchObject({
        family: "never_heard_of",
        why_not: null,
      });
    });

    it("takes a model whose language model is not told apart as its own kind, for a recipe", async () => {
      for (const config of [
        { model_type: "gemma3", vision_config: {}, text_config: {} },
        { model_type: "x", vision_config: {} },
        { model_type: "x", text_config: { model_type: "y" } },
        { model_type: "x", audio_config: {}, text_config: { model_type: "" } },
        { ...WHOLE, is_encoder_decoder: true },
      ]) {
        onTheHub({ config });
        const seen = await lookOnTheHub(SMOL);
        expect(seen.why_not).toBeNull();
        expect(seen.family).toBe(config.model_type);
        expect(seen).not.toHaveProperty("language_model_only");
      }
    });

    it("tells the language model apart as the engine does, and says nothing for any other model", async () => {
      expect(textKind(WHOLE)).toBe("qwen3_5_text");
      expect(textKind({ ...WHOLE, text_config: "x" })).toBeNull();
      expect(textKind({ text_config: { model_type: "y" } })).toBeNull();
      expect(textKind({ model_type: "llama" })).toBeNull();
      expect(layersOf(WHOLE)).toBe(24);
      expect(layersOf({ text_config: { num_hidden_layers: 4 } })).toBeNull();
      onTheHub();
      expect(await lookOnTheHub(SMOL)).not.toHaveProperty("language_model_only");
    });
  });

  it("refuses where there is no such model to look at, in plain words", async () => {
    const answered = (status: number) =>
      new HubApiError(
        "https://huggingface.co/api/models/x",
        status,
        undefined,
        "words from outside",
      );
    for (const [status, said] of [
      [404, SAID.notFound(SMOL)],
      [401, SAID.notFound(SMOL)],
      [403, SAID.gatedSignIn],
      [500, SAID.noAnswer(SMOL)],
    ] as const) {
      vi.mocked(hub.modelInfo).mockRejectedValue(answered(status));
      const refused = await lookOnTheHub(SMOL).catch((error: unknown) => error);
      expect(refused).toBeInstanceOf(EngineRefused);
      expect((refused as EngineRefused).reason).toBe(said);
    }
    onTheHub({ sha: undefined });
    await expect(lookOnTheHub(SMOL)).rejects.toThrow(SAID.noRevision(SMOL));
  });
});

describe("the app's look with the person's own access", () => {
  const TOKEN = "hf_oauth_a-token-of-adas";
  const LLAMA = "meta-llama/Llama-3.2-1B-Instruct";
  const refused = (status: number) =>
    new HubApiError(`https://huggingface.co/${LLAMA}/raw/x/config.json`, status, undefined, "no");

  it("is made with the token, for the model's record, its files and nothing else", async () => {
    onTheHub();
    const seen = await lookOnTheHub(SMOL, TOKEN);
    expect(seen.access).toBe("public");
    expect(seen.why_not).toBeNull();
    expect(vi.mocked(hub.modelInfo).mock.calls[0]?.[0]).toMatchObject({ accessToken: TOKEN });
    expect(vi.mocked(hub.listFiles).mock.calls[0]?.[0]).toMatchObject({ accessToken: TOKEN });
    // A public model is not asked about anyone's access.
    expect(hub.fileExists).not.toHaveBeenCalled();
  });

  it("opens a gated model whose makers let the person in", async () => {
    onTheHub({ name: LLAMA, gated: "manual" });
    vi.mocked(hub.fileExists).mockResolvedValue(true);
    const seen = await lookOnTheHub(LLAMA, TOKEN);
    expect(seen).toMatchObject({ access: "gated", gated: true, why_not: null, family: "llama" });
    // Asked by a request for one of its files, at the revision that was seen, as the person.
    expect(vi.mocked(hub.fileExists).mock.calls[0]?.[0]).toEqual({
      repo: { type: "model", name: LLAMA },
      path: "config.json",
      revision: REVISION,
      accessToken: TOKEN,
    });
  });

  it("says what to do about a gated model whose makers have not let the person in", async () => {
    for (const status of [403, 401]) {
      onTheHub({ name: LLAMA, gated: "auto" });
      vi.mocked(hub.fileExists).mockRejectedValue(refused(status));
      const seen = await lookOnTheHub(LLAMA, TOKEN);
      expect(seen).toMatchObject({ access: "gated", why_not: SAID.notLetIn });
    }
    expect(SAID.notLetIn).toBe(
      "This model is gated. Ask for access on its page on Hugging Face, then get it here.",
    );
    // A Hub that does not answer is said so, and not taken for a refusal.
    onTheHub({ name: LLAMA, gated: "auto" });
    vi.mocked(hub.fileExists).mockRejectedValue(refused(500));
    await expect(lookOnTheHub(LLAMA, TOKEN)).rejects.toThrow(SAID.noAnswer(LLAMA));
  });

  it("sees a private model of the person's own, and says so", async () => {
    onTheHub({ name: "ada/her-own", private: true });
    const seen = await lookOnTheHub("ada/her-own", TOKEN);
    expect(seen).toMatchObject({ access: "private", why_not: null });
    expect(hub.fileExists).not.toHaveBeenCalled();
  });

  it("says what is true where the sign-in may not read a model, or has run out", async () => {
    // As the person: nothing that their sign-in may read, and how a private one is seen.
    vi.mocked(hub.modelInfo).mockRejectedValue(refused(404));
    await expect(lookOnTheHub("ada/her-own", TOKEN)).rejects.toThrow(
      SAID.notFoundForYou("ada/her-own"),
    );
    // A sign-in from before private models were asked reads none: it is told to sign in again.
    expect(SAID.notFoundForYou("ada/her-own")).toBe(
      "No model named ada/her-own was found on Hugging Face that your sign-in may read. If it is a private one of yours, sign out in Settings in the window and sign in again: a sign-in from before LobotoRoboto read private models cannot see it.",
    );
    expect(SAID.notFoundForYou("ada/her-own")).not.toMatch(/allow private models/i);
    // With nobody's token, what everyone can see.
    await expect(lookOnTheHub("ada/her-own")).rejects.toThrow(SAID.notFound("ada/her-own"));
    onTheHub({ name: LLAMA, gated: "manual" });
    expect((await lookOnTheHub(LLAMA)).why_not).toBe(SAID.gatedSignIn);
    expect(hub.fileExists).not.toHaveBeenCalled();
  });

  it("never says the token: not in a sentence, and not in an error", async () => {
    const errors: string[] = [];
    const spies = (["error", "warn", "log", "info"] as const).map((level) =>
      vi.spyOn(console, level).mockImplementation((...said: unknown[]) => {
        errors.push(said.map(String).join(" "));
      }),
    );
    try {
      const said: string[] = [];
      for (const status of [401, 403, 404, 500]) {
        vi.mocked(hub.modelInfo).mockRejectedValue(refused(status));
        const error = await lookOnTheHub(LLAMA, TOKEN).catch((caught: unknown) => caught);
        said.push(String(error), JSON.stringify(error), (error as EngineRefused).reason);
      }
      onTheHub({ name: LLAMA, gated: "manual" });
      vi.mocked(hub.fileExists).mockRejectedValue(refused(403));
      said.push(JSON.stringify(await lookOnTheHub(LLAMA, TOKEN)));
      expect([...said, ...errors].join("\n")).not.toContain(TOKEN);
    } finally {
      for (const spy of spies) spy.mockRestore();
    }
  });
});

describe("the app's look and the engine's own", () => {
  // The engine judges a model again when it checks its files. What the app says before
  // that has to be the same, in the same words: both are read here and held together.
  const engine = join(
    import.meta.dirname,
    "..",
    "..",
    "..",
    "..",
    "engine",
    "src",
    "lobotoroboto_engine",
  );
  const hubPy = readFileSync(join(engine, "hub.py"), "utf8");
  const families = readFileSync(join(engine, "language", "families.py"), "utf8");
  const quantizedPy = readFileSync(join(engine, "language", "quantized.py"), "utf8");
  const whole = readFileSync(join(engine, "language", "whole.py"), "utf8");
  /** Python's text as one line, with neighbouring pieces of a sentence put together. */
  const joined = (text: string) => text.replace(/"\s*\n\s*f?"/g, "").replace(/\s+/g, " ");

  it("say the same things of a model", () => {
    // Every field the engine's look has is one the app's shape takes: a field added on
    // one side only made every tool that looks at a model fail (2026-11-27).
    const body = /^class Look:\n([\s\S]*?)\n\s+@property/m.exec(hubPy)?.[1] ?? "";
    const fields = [...body.matchAll(/^ {4}([a-z_]+): /gm)].map((match) => match[1]);
    expect(fields.length).toBeGreaterThan(8);
    expect(Object.keys(look.shape)).toEqual(expect.arrayContaining(fields));
  });

  it("name the same files", () => {
    const small = /_SMALL = \(([^)]*)\)/.exec(hubPy)?.[1] ?? "";
    expect([...small.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(SMALL);
    const weights = /_WEIGHTS = re\.compile\(\s*r"([^"]+)"\s*\)/.exec(hubPy)?.[1];
    // Python matches the whole name; here the same is said with ^ and $.
    expect(weights).toBeDefined();
    expect(WEIGHTS.source).toBe(`^(?:${weights})$`);
    const code = /^CODE = re\.compile\(r"([^"]+)"\)/m.exec(hubPy)?.[1];
    expect(code).toBeDefined();
    expect(CODE.source).toBe(`^(?:${code})$`);
  });

  it("read an image model's parts alike, and say the same of it", () => {
    const pipelinePy = readFileSync(join(engine, "image", "pipeline.py"), "utf8");
    const settings = /^_SETTINGS = \(([^)]*)\)/m.exec(pipelinePy)?.[1] ?? "";
    expect([...settings.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(PART_SETTINGS);
    const weights = /^_WEIGHTS = re\.compile\(\n\s+r"([^"]+)"\n\s+r"([^"]+)"\n\)/m.exec(pipelinePy);
    expect(weights).not.toBeNull();
    expect(PART_WEIGHTS.source).toBe(`^(?:${weights?.[1]}${weights?.[2]})$`);
    const said = (name: string) =>
      joined(
        new RegExp(`^${name} = (?:\\(([\\s\\S]*?)\\n\\)|("[^\\n]*"))`, "m")
          .exec(pipelinePy)
          ?.slice(1)
          .find((each) => each !== undefined) ?? "",
      )
        .trim()
        .replace(/^"|"$/g, "");
    expect(said("NOT_IN_SAFETENSORS").replace("{part}", "unet")).toBe(
      SAID_OF_IMAGES.notInSafetensors("unet"),
    );
    expect(said("OWN_CODE").replaceAll("{part}", "unet")).toBe(SAID_OF_IMAGES.ownCode("unet"));
    expect(said("NOT_DIFFUSERS").replace("{kind}", "X")).toContain("is not one of diffusers' own");
    expect(said("NO_DENOISER")).toBe(SAID_OF_IMAGES.noDenoiser);
    expect(said("TRAINS_ONLY")).toBe(SAID_OF_IMAGES.notTrained);
    expect(said("TWO_VARIANTS").replace("{kinds}", "bf16, fp16")).toBe(
      SAID_OF_IMAGES.twoVariants("bf16, fp16"),
    );
    const variant = /^_VARIANT = re\.compile\(\n\s+r"([^"]+)"\n\s+r"([^"]+)"\n\)/m.exec(pipelinePy);
    expect(variant).not.toBeNull();
    const unnamed = `${variant?.[1]}${variant?.[2]}`.replace(/\(\?P<[a-z]+>/g, "(");
    expect(PART_VARIANT.source).toBe(`^(?:${unnamed})$`);
  });

  it("say the same of a model that also reads images or sound", () => {
    const parts = /^OTHER_PARTS = \(([^)]*)\)/m.exec(whole)?.[1] ?? "";
    expect([...parts.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(OTHER_PARTS);
    const said = /^SAID = \(([\s\S]*?)\n\)/m.exec(whole)?.[1] ?? "";
    expect(joined(said).replace(/^\s*"|"\s*$/g, "")).toBe(SAID.languageModelOnly);
    // Where the engine says it: the look's own field, and nowhere else in the look.
    expect(joined(hubPy)).toContain("language_model_only=alone");
  });

  it("read the same keys of a configuration", () => {
    const keys = /^_MORE_THAN_TEXT = \(([^)]*)\)/m.exec(families)?.[1] ?? "";
    expect([...keys.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(MORE_THAN_TEXT);
    // No list of families: any kind is the configuration's own, for the engine to judge.
    expect(families).not.toMatch(/^FAMILIES = \("llama", "qwen2"\)/m);
    expect(familyOf({ model_type: "qwen2" })).toEqual({ family: "qwen2" });
    expect(familyOf({ model_type: "phi3" })).toEqual({ family: "phi3" });
    expect(
      familyOf({
        model_type: "kimi_k25",
        quantization_config: { quant_method: "compressed-tensors" },
      }),
    ).toEqual({ why: SAID.compressedFormat("none") });
    // Packed in whole numbers, as Kimi K2.5 is: opened, fine-tuned on its plain weights.
    expect(
      familyOf({
        model_type: "kimi_k25",
        quantization_config: { quant_method: "compressed-tensors", format: "pack-quantized" },
      }),
    ).toEqual({ family: "kimi_k25" });
    expect(
      familyOf({ model_type: "x", quantization_config: { quant_method: "modelopt" } }),
    ).toEqual({ why: SAID.quantized("modelopt") });
    // A way no published library reads yet says which library would open it.
    expect(SAID.quantized("modelopt")).toContain("nvidia-modelopt 0.48.0");
    expect(SAID.quantized("gptq")).not.toContain("published library");
    const awaited = /^AWAITED = \{\n([\s\S]*?)\n\}/m.exec(quantizedPy)?.[1] ?? "";
    const pieces = (said: string) => [...said.matchAll(/"([^"]*)"/g)].map((match) => match[1]);
    expect(pieces(awaited)[0]).toBe("modelopt");
    expect(pieces(awaited).slice(1).join("")).toBe(AWAITED.modelopt);
    expect(Object.keys(AWAITED)).toEqual(["modelopt"]);
    // Stored as mxfp4, it is opened, and fine-tuned on its weights stored plainly.
    expect(
      familyOf({ model_type: "gpt_oss", quantization_config: { quant_method: "mxfp4" } }),
    ).toEqual({ family: "gpt_oss" });
    expect(
      familyOf({
        model_type: "qwen3_5",
        vision_config: {},
        text_config: { model_type: "qwen3_5_text", quantization_config: { quant_method: "fp8" } },
      }),
    ).toEqual({ family: "qwen3_5_text", alone: true });
    // A whole model whose language model names no kind of its own (MiniMax-M3): opened
    // whole, by the library's own class for it, and fine-tuned on text.
    expect(
      familyOf({
        model_type: "minimax_m3_vl",
        vision_config: {},
        text_config: { num_hidden_layers: 60 },
      }),
    ).toEqual({ family: "minimax_m3_vl", alone: true });
    expect(
      layersOf({
        model_type: "minimax_m3_vl",
        vision_config: {},
        text_config: { num_hidden_layers: 60 },
      }),
    ).toBe(60);
    // Stored as fp8, it is opened: each change is stored back in fp8.
    expect(familyOf({ model_type: "qwen3", quantization_config: { quant_method: "fp8" } })).toEqual(
      { family: "qwen3" },
    );
    expect(
      familyOf({
        model_type: "deepseek_v4",
        quantization_config: { quant_method: "fp8", expert_dtype: "fp4" },
      }),
    ).toEqual({ family: "deepseek_v4" });
    expect(
      familyOf({
        model_type: "deepseek_v4",
        quantization_config: { quant_method: "fp8", expert_dtype: "fp2" },
      }),
    ).toEqual({ why: SAID.expertsAs("fp2") });
    expect(
      familyOf({ model_type: "qwen3", quantization_config: { quant_method: "fp8", fmt: "e5m2" } }),
    ).toEqual({ why: SAID.fp8Kind("e5m2") });
    const opened = /^OPENED = \(([^)]*)\)/m.exec(quantizedPy)?.[1] ?? "";
    expect([...opened.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(QUANTIZED_OPENED);
    const frozen = /^NOT_STORED_BACK = \(([^)]*)\)/m.exec(quantizedPy)?.[1] ?? "";
    expect([...frozen.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual(
      QUANTIZED_NOT_STORED_BACK,
    );
  });

  it("read the layers from the same keys, in the same order", () => {
    const keys = /for key in \(([^)]*)\):\n\s+count = config\.get/.exec(families)?.[1] ?? "";
    expect([...keys.matchAll(/"([^"]+)"/g)].map((match) => match[1])).toEqual([
      "num_hidden_layers",
      "n_layer",
    ]);
  });

  it("say no in the same words", () => {
    const said = joined(hubPy) + joined(families) + joined(quantizedPy);
    for (const sentence of [SAID.gated, SAID.noSafetensors, SAID.noConfiguration, SAID.noKind]) {
      expect(said).toContain(sentence);
    }
    expect(said).toContain('f"No public model named {repo} was found on Hugging Face."');
    expect(said).toContain('f"Hugging Face did not answer for {repo}. Try again later."');
    expect(said).toContain('f"Hugging Face did not name a revision for {repo}."');
    expect(said).toContain(SAID.notOnlyText("{kind}"));
    expect(said).toContain(SAID.quantized("{method}"));
    expect(said).toContain(SAID.expertsAs("{experts}"));
    expect(said).toContain(SAID.compressedFormat("{named}"));
    expect(said).toContain(SAID.fp8Kind("{said.get('fmt')}"));
  });
});

describe("the repository a pull request is to be opened on", () => {
  it("is looked at with the person's own sign-in, which says whether everyone can read it", async () => {
    vi.mocked(hub.modelInfo).mockResolvedValue({ private: false } as never);
    expect(await pullRequestTarget("some-org/the-model", "made-up-token")).toEqual({
      public: true,
    });
    expect(vi.mocked(hub.modelInfo)).toHaveBeenLastCalledWith({
      name: "some-org/the-model",
      accessToken: "made-up-token",
    });
    vi.mocked(hub.modelInfo).mockResolvedValue({ private: true } as never);
    expect(await pullRequestTarget("some-org/the-model", "made-up-token")).toEqual({
      public: false,
    });
  });

  it("is refused in a sentence where the sign-in sees none, and never says the token", async () => {
    for (const status of [401, 403, 404]) {
      vi.mocked(hub.modelInfo).mockRejectedValue(
        new HubApiError("https://huggingface.co/api/models/x", status, "made-up-token"),
      );
      const refused: { data?: unknown } = await pullRequestTarget(
        "some-org/the-model",
        "made-up-token",
      ).then(
        () => ({}),
        (error: unknown) => error as { data?: unknown },
      );
      expect(String(refused?.data)).toBe(
        "No model repository named some-org/the-model was found on Hugging Face that your sign-in may see. If it is a private one of yours, sign out in Settings in the window and sign in again: a sign-in from before LobotoRoboto read private models cannot see it.",
      );
      expect(String(refused?.data)).not.toContain("made-up-token");
    }
  });
});

describe("where a repository's main branch stands", () => {
  it("is read from its list of commits, as the engine reads it, and never from the model's summary", async () => {
    onTheHub({ sha: "f".repeat(40) });
    vi.mocked(hub.listCommits).mockImplementation(async function* () {
      yield { oid: "c".repeat(40), title: "", message: "", authors: [], date: new Date(0) };
    });
    const found = await revisionOnTheHub("some-org/the-model", null, "made-up-token");
    // The summary still named the commit before the merge; the commits' list the merge.
    expect(found.revision).toBe("c".repeat(40));
    expect(vi.mocked(hub.listCommits).mock.calls[0]?.[0]).toMatchObject({
      repo: { type: "model", name: "some-org/the-model" },
      revision: "main",
      accessToken: "made-up-token",
    });
    expect(vi.mocked(hub.modelInfo)).not.toHaveBeenCalled();
    // A revision that is named is the one asked of the Hub, as before.
    expect((await revisionOnTheHub("some-org/the-model", REVISION, null)).revision).toBe(
      "f".repeat(40),
    );
    vi.mocked(hub.listCommits).mockReset();
  });
});
