// The window's own words for how things stand, in one place, so that the list of models
// and the line beside a model's name always say the same.

import type { api } from "@lobotoroboto/convex/api";
import { lineFromOne } from "@lobotoroboto/tools/layers";
import type { FunctionReturnType } from "convex/server";

export type Listed = FunctionReturnType<typeof api.window.models>[number];
type Stands = Listed["stands"];

/** The work at a model's table, as the page names it. */
export const DOING = {
  change: "Making the change",
  teach: "Teaching it",
  forget: "Making it forget",
  refuse: "Changing how it refuses",
  shrink: "Shrinking it",
  merge: "Merging",
  pull: "Pulling",
} as const;

/**
 * How things stand for a model, said only while something is happening with it. A model
 * that nothing is happening with says nothing: its name is enough. `sign` is what the
 * words mean for the person: "you" (blue), it waits for them; "look" (amber), a check
 * found something.
 */
export function happening(stands: Stands): { says: string; sign: "you" | "look" | null } | null {
  switch (stands.is) {
    case "getting":
      return { says: "Getting it", sign: null };
    case "failed":
      return { says: "Could not be fetched", sign: null };
    case "asked":
      // A change is kept by itself unless a check found something. So whoever is asked
      // about keeping one has something to look at.
      return stands.action === "keep"
        ? { says: "Look at this", sign: "look" }
        : { says: "Waiting for you", sign: "you" };
    case "working":
      return { says: DOING[stands.doing], sign: null };
    case "staged":
      // Made and not kept: a check found something, or the check that decides is to come.
      return stands.asks
        ? { says: "Look at this", sign: "look" }
        : { says: "Checking it", sign: null };
    case "looking":
      return { says: stands.kind === "check-up" ? "Checking it" : "Looking at it", sign: null };
    case "kept":
    case "nothing":
      return null;
  }
}

/**
 * What waits for the person on a model, said first at the head of its page: a finding before a
 * question, and nothing where nothing waits. Its counts are said elsewhere, once.
 */
export function waitsFirst(stands: Stands, asked = false): string | null {
  if (
    (stands.is === "staged" && stands.asks) ||
    (stands.is === "asked" && stands.action === "keep")
  ) {
    return "A check found something in a change that waits for you.";
  }
  if (stands.is === "asked" || asked) return "A question waits for your answer.";
  return null;
}

/**
 * A model's mark in the list (the owner's north, 2026-11-30): its state at a glance, and
 * words only where the person is needed or a fetch failed. Green ✓: its newest commit's tests
 * all pass. Amber !: a check found something. Blue ●: it waits for the person's yes. A ring:
 * work runs. The counts are said once, at the head of the model's page.
 */
export function markOf(stands: Stands): {
  mark: "ok" | "warn" | "waits" | "runs" | null;
  says: string | null;
} {
  const findings = (count: number) =>
    count > 1 ? `${count} findings` : count === 1 ? "1 finding" : "a finding";
  switch (stands.is) {
    case "asked":
      return stands.action === "keep"
        ? { mark: "warn", says: findings(stands.findings) }
        : { mark: "waits", says: "waiting for your yes" };
    case "staged":
      return stands.asks
        ? { mark: "warn", says: findings(stands.findings) }
        : { mark: "runs", says: null };
    case "working":
    case "looking":
    case "getting":
      return { mark: "runs", says: null };
    case "failed":
      return { mark: null, says: "could not be fetched" };
    case "kept":
      return { mark: stands.passing === false ? "warn" : "ok", says: null };
    case "nothing":
      return { mark: null, says: null };
  }
}

/** Whose repository on Hugging Face a model comes from: the namespace before its name. */
export function ownerOf(repo: string): string {
  const slash = repo.indexOf("/");
  return slash > 0 ? repo.slice(0, slash) : repo;
}

/**
 * A person's models in groups by whose repository they come from: theirs first, then each
 * organization's by its name. LobotoRoboto keeps no teams: a team is an organization on
 * Hugging Face. Each group keeps the models' own order.
 */
export function groupsOf<M extends { repo: string }>(
  models: M[],
  me: string | null,
): { owner: string; models: M[] }[] {
  const groups = new Map<string, M[]>();
  for (const model of models) {
    const owner = ownerOf(model.repo);
    groups.set(owner, [...(groups.get(owner) ?? []), model]);
  }
  return [...groups.entries()]
    .map(([owner, listed]) => ({ owner, models: listed }))
    .sort((one, other) =>
      one.owner === me
        ? -1
        : other.owner === me
          ? 1
          : one.owner.localeCompare(other.owner, "en", { sensitivity: "base" }),
    );
}

/**
 * What a tab of the window is called: what waits for the person first, if anything does,
 * then where the tab is, then the window's own name. A person who comes from their agent
 * finds the tab that waits for them among their others.
 */
export function tabTitle(models: { stands: Stands }[], where: string | null): string {
  const signs = models.map((each) => happening(each.stands));
  // Blue before amber: a question is answered before a finding is looked at.
  const calls =
    signs.find((each) => each?.sign === "you") ?? signs.find((each) => each?.sign === "look");
  return [calls?.says ?? null, where, "LobotoRoboto"].filter(Boolean).join(" \u00b7 ");
}

/**
 * A line the engine wrote about its work ("Trying the edit at layer 10"), as the window
 * shows it: with its layers counted from 1, as the gauge and the tools count them. Every
 * place the window shows a job's, a table's, a model's or a push's line goes through it.
 */
export function fromEngine(line: string): string {
  return lineFromOne(line);
}

/** A model's own name, without whose it is on the Hub. */
export function short(repo: string): string {
  return repo.slice(repo.lastIndexOf("/") + 1);
}

/** What a model is listed as: a copy by its own name, any other by its own name on the Hub. */
export function listedAs(model: { repo: string; name: string | null }): string {
  return model.name ?? short(model.repo);
}

/**
 * When something happened, as a person reads it (the design system: NN/g, Primer): relative
 * while it is recent ("just now", "5 minutes ago", "3 hours ago", "4 days ago"), and its date
 * after 30 days. The whole moment is on the element, by `whole`.
 */
export function clock(at: number, now = Date.now()): string {
  const ago = Math.max(0, now - at);
  const minutes = Math.floor(ago / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return minutes === 1 ? "a minute ago" : `${minutes} minutes ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return hours === 1 ? "an hour ago" : `${hours} hours ago`;
  const days = Math.floor(hours / 24);
  if (days < 30) return days === 1 ? "yesterday" : `${days} days ago`;
  return new Date(at).toLocaleDateString([], { day: "numeric", month: "long", year: "numeric" });
}

/** The whole moment, for the element's title: its date and time. */
export function whole(at: number): string {
  return new Date(at).toLocaleString([], { dateStyle: "long", timeStyle: "short" });
}

/** A day, as a person reads it: "Nov 24". */
export function day(at: number): string {
  return new Date(at).toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

/** A size in bytes, as a person reads it. */
/** The configuration families of language models that generate text, by their model_type. */
const LANGUAGE_FAMILIES =
  /^(llama\d*|mistral\d*|mixtral|qwen\d*(_moe)?|qwen\d+_\d+|gemma\d*(_text)?|phi\d*|gpt2|gpt_neox|gptj|gpt_oss|falcon|olmo\d*|smollm\d*|granite\w*|deepseek\w*|stablelm|starcoder\d*|opt|bloom|mpt|cohere\d*|internlm\d*|glm\d*|exaone\w*|ernie\w*|hunyuan\w*|minicpm\w*)$/i;

/**
 * What kind of AI a model is, in Hugging Face's category words, from the library classes it
 * names itself, as Hugging Face's own class names say it ("…ForCausalLM" is a language model).
 * Nothing where its classes say nothing sure.
 */
export function kindOfModel(classes: readonly string[], family = ""): string | null {
  const all = classes.join(" ");
  // A model brought in before its classes were kept: its family, where it names a language
  // model's own (the configuration's model_type).
  if (all === "" && LANGUAGE_FAMILIES.test(family)) return "Text · language model";
  if (/Pipeline\b/.test(all)) {
    return /Video/.test(all) ? "Vision · makes video" : "Vision · makes pictures";
  }
  if (/ForCTC|ForSpeechSeq2Seq|Whisper/.test(all)) return "Audio · speech to text";
  if (/ForTextToSpeech|ForTextToWaveform|Vits|Bark/.test(all)) return "Audio · text to speech";
  if (/ForAudioClassification/.test(all)) return "Audio · sound";
  if (
    /(VL|Vision|Llava|PaliGemma|Idefics|Image|Visual)\w*For(ConditionalGeneration|CausalLM)/.test(
      all,
    )
  ) {
    return "Multimodal · reads pictures, answers in text";
  }
  if (/ForImageClassification|ForObjectDetection|ForSemanticSegmentation/.test(all)) {
    return "Vision · reads pictures";
  }
  if (/ForSequenceClassification|ForTokenClassification/.test(all)) return "Text · classifier";
  if (/ForCausalLM|ForConditionalGeneration|ForSeq2SeqLM|ForMaskedLM/.test(all)) {
    return "Text · language model";
  }
  if (/ForPrediction|TimeSeries/.test(all)) return "Tabular · forecasting";
  return null;
}

/** A license by its common name: "apache-2.0" is "Apache-2.0". Others as the Hub names them. */
export function licenseName(license: string): string {
  const common: Record<string, string> = {
    "apache-2.0": "Apache-2.0",
    mit: "MIT",
    "bsd-3-clause": "BSD-3-Clause",
    "cc-by-4.0": "CC BY 4.0",
    "cc-by-sa-4.0": "CC BY-SA 4.0",
    "cc-by-nc-4.0": "CC BY-NC 4.0",
    "gpl-3.0": "GPL-3.0",
    openrail: "OpenRAIL",
    llama3: "Llama 3",
    "llama3.1": "Llama 3.1",
    "llama3.2": "Llama 3.2",
    gemma: "Gemma",
  };
  return common[license.toLowerCase()] ?? license;
}

/** How many parameters a model has, as a person reads it: "596 million", "1.5 billion". */
export function parametersOf(count: number): string {
  if (count >= 1e9) return `${Number((count / 1e9).toPrecision(2))} billion`;
  if (count >= 1e6) return `${Math.round(count / 1e6)} million`;
  return count.toLocaleString("en-US");
}

export function megabytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

/**
 * What a model said, up to the end of its last whole sentence: its own words, and none of
 * the sentence it was cut off in. A model asked to go on is stopped after a few words, so
 * what it said often ends mid-sentence.
 */
export function wholeSentences(said: string): string {
  const text = said.trim().slice(0, 240);
  let end = -1;
  for (const found of text.matchAll(/[.!?](?=\s|$)/g)) end = found.index;
  if (end !== -1) return text.slice(0, end + 1);
  // It ended no sentence. A few words stand as they are, and a long run is cut plainly.
  const line = text.split("\n")[0] ?? "";
  return line.length > 120 ? `${line.slice(0, 120).trimEnd()}…` : line;
}

/** How sure a model is of what it says first, in words. */
export function sureInWords(share: number): string {
  if (share >= 0.9) return "very sure";
  if (share >= 0.6) return "fairly sure";
  if (share >= 0.3) return "not sure";
  return "guessing";
}

/** A share between 0 and 1, as a whole percentage. */
export function percent(share: number): string {
  return `${Math.round(share * 100)}%`;
}

/**
 * The row of a data set to show a person: the first that reads as a sentence, never one that is
 * empty, only a heading ("= Valkyria Chronicles III =", "## Notes") or a few words. Where none
 * does, the longest. None where there are no rows. The rows are text from outside, as they are.
 */
export function aSentenceRow(rows: readonly string[]): string | null {
  const trimmed = rows.map((row) => row.trim()).filter((row) => row !== "");
  const heading = (row: string) => /^[=#]+\s.*?(\s[=#]+)?$/.test(row) || /^=.*=$/.test(row);
  const sentences = trimmed.filter((row) => row.length >= 40 && !heading(row));
  // Among the first few, one wholly in the page's own script, where there is one: a letter
  // of another may have no font on the person's computer.
  const own = sentences
    .slice(0, 5)
    .find((row) => /^[\p{Script=Latin}\p{Script=Common}\p{Script=Inherited}]*$/u.test(row));
  const sentence = own ?? sentences[0];
  if (sentence) return sentence;
  return trimmed.reduce<string | null>(
    (longest, row) => (longest === null || row.length > longest.length ? row : longest),
    null,
  );
}

/** The first words of a text, at most `most`, cut between words with an ellipsis where it is longer. */
export function firstWords(text: string, most = 20): string {
  const words = text.trim().split(/\s+/);
  return words.length <= most ? words.join(" ") : `${words.slice(0, most).join(" ")}…`;
}
