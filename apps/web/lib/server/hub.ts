// Finding a model on the Hugging Face Hub, for the window's "Get a model".
//
// The search is Hugging Face's own, through its library, narrowed to what lobotoroboto
// opens: models that generate text, in safetensors. What a model is, and whether the
// engine can open it, is the engine's to say: it looks at each one, and says why not when
// it cannot. Where the engine runs in the person's own Hugging Face account, the search
// and each look are made with the person's own token: a gated model whose makers let
// them in can be opened, and their own private models are found, which signing in allows.
// Where their sign-in has run out, what everyone can see is searched instead. On one
// computer's own engine, public models only, with nobody's token.
//
// A model's name, its license and the reason it cannot be opened are text from outside.

import { listModels } from "@huggingface/hub";
import { api } from "@lobotoroboto/convex/api";
import type { Access } from "@lobotoroboto/tools";
import { accessOf } from "@lobotoroboto/tools";
import { convexAsServer } from "./as-server";
import { lookAt } from "./doctor";
import { EngineRefused } from "./engine";
import { engineIsAJob } from "./gpu";

/** A model's name on the Hub: `owner/name`. */
const REPO = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/;

// A few good first models, each with a word of the window's own about it.
const SUGGESTED: { repo: string; says: string }[] = [
  { repo: "HuggingFaceTB/SmolLM2-360M-Instruct", says: "Small and quick." },
  { repo: "Qwen/Qwen2.5-0.5B-Instruct", says: "A little larger." },
  { repo: "HuggingFaceTB/SmolLM2-135M-Instruct", says: "The smallest." },
];

// As many as one search shows: each is looked at by the engine before it is shown.
const MOST = 5;

// Ways a model's weights are packed that the engine does not open as they are: shrunk to
// fewer bits, or made for another program. A model that says so of itself is left out of
// the search. This only narrows what is offered: the engine still looks at each one.
const PACKED = /(^|[-_.])(gptq|awq|exl2|gguf|ggml|bnb|mlx|onnx|[0-9]+bit|[48]-bit)([-_.]|$)/i;
const PACKED_TAGS = [
  "gptq",
  "awq",
  "exl2",
  "gguf",
  "bitsandbytes",
  "4-bit",
  "8-bit",
  "mlx",
  "onnx",
];

/** A model as "Get a model" lists it, seen before anything is fetched. */
export type Seen = {
  repo: string;
  /** The window's own word about a model it suggests. */
  says: string | null;
  size: number | null;
  license: string | null;
  /** Why it cannot be opened, in a sentence. Nothing, when it can. */
  whyNot: string | null;
  /**
   * Who may read it on the Hub: everyone, those its makers let in, or its owner. Nothing,
   * where it could not be looked at and the search did not say.
   */
  access: Access | null;
};

/**
 * The person's own token for Hugging Face, where the engine runs in their account and
 * their sign-in is still good. Nothing otherwise: then only what everyone can see is
 * looked at. It is handed to the Hub alone, never written down, and never said.
 */
export async function personsToken(person: string | null): Promise<string | null> {
  if (person === null || !engineIsAJob()) return null;
  try {
    const convex = await convexAsServer();
    return (await convex.action(api.huggingFace.tokenFor, { person })).token;
  } catch {
    // The sign-in has run out, or was never with Hugging Face.
    return null;
  }
}

async function seen(
  repo: string,
  says: string | null,
  token: string | null,
  listed: Access | null = null,
): Promise<Seen> {
  try {
    const looked = await lookAt(repo, token);
    return {
      repo: looked.repo,
      says,
      size: looked.size,
      license: looked.license,
      whyNot: looked.why_not,
      access: accessOf(looked),
    };
  } catch (error) {
    const whyNot =
      error instanceof EngineRefused ? error.reason : "It could not be looked at just now.";
    return { repo, says, size: null, license: null, whyNot, access: listed };
  }
}

/**
 * The models that are suggested, or the ones a search finds, each as the engine sees it,
 * for one person: with their own access where the engine runs in their account.
 */
export async function find(query: string, person: string | null = null): Promise<Seen[]> {
  const token = await personsToken(person);
  if (query === "") {
    return await Promise.all(SUGGESTED.map((each) => seen(each.repo, each.says, token)));
  }
  const names: { name: string; access: Access | null }[] = [];
  // A whole name, typed or pasted, is looked at as it is.
  if (REPO.test(query)) names.push({ name: query, access: null });
  try {
    const found = listModels({
      search: { query, task: "text-generation", tags: ["safetensors"] },
      additionalFields: ["tags", "library_name"],
      sort: "downloads",
      limit: MOST * 4,
      ...(token === null ? {} : { accessToken: token }),
    });
    for await (const model of found) {
      if (names.length >= MOST) break;
      // A private model is listed only to the person whose sign-in may read it.
      if (model.private && token === null) continue;
      if (!REPO.test(model.name) || names.some((each) => each.name === model.name)) continue;
      if (model.library_name !== undefined && model.library_name !== "transformers") continue;
      const tags = (model.tags ?? []).map((tag) => tag.toLowerCase());
      if (PACKED.test(model.name) || PACKED_TAGS.some((tag) => tags.includes(tag))) continue;
      names.push({
        name: model.name,
        access: model.private ? "private" : model.gated === false ? "public" : "gated",
      });
    }
  } catch {
    // The Hub did not answer. A name that was given whole is still looked at.
  }
  return await Promise.all(names.map((each) => seen(each.name, null, token, each.access)));
}
