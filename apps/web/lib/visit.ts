// A visit, as the window tells it: what was said and done about a model, in order.
//
// Nothing here decides anything. It reads what Convex hands the window and puts it in the
// order of a conversation. What a model said, what the doctor wrote and what the person
// complained of are text from outside: they are handed on to be quoted, never to be read
// as the window's own words.

import type { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { GIT } from "@lobotoroboto/tools/git";
import type { FunctionReturnType } from "convex/server";

export type Brief = FunctionReturnType<typeof api.cases.mine>;
export type Past = FunctionReturnType<typeof api.cases.past>;
export type Entry = NonNullable<Brief["case"]>["log"][number];
type Action = Extract<Entry, { what: "asked_for_a_yes" }>["action"];

/** One thing the doctor said, or one answer the model gave when the doctor asked it. */
export type Said =
  | { key: string; text: string }
  | { key: string; prompt: string; answer: string; sure: number | null };

/**
 * Through what a yes came: a press in the window, or the person's own agent, with their
 * words as it passed them on. Nothing, for a yes from before that was written down.
 */
export type Approved = { through: "window" } | { through: "agent"; words: string } | null;

/** One part of the conversation, oldest first. `at` is when it happened. */
export type Item =
  | { is: "you"; key: string; at: number; text: string }
  | { is: "doctor"; key: string; at: number; said: Said[] }
  | { is: "note"; key: string; at: number; text: string }
  | {
      is: "answered";
      key: string;
      request: Id<"requests">;
      yes: boolean;
      action: Action;
      /** For a push: whether it was a pull request on a repository of the Hub's. */
      pull?: boolean;
      at: number;
      why: string | null;
      /** Through what the answer came, with the person's words where an agent passed them on. */
      said: Approved;
    }
  | {
      is: "kept";
      key: string;
      commit: Id<"commits">;
      /** Its hash, as in git. None for a commit written before commits had one. */
      hash: string | null;
      at: number;
      edit: { prompt: string; was: string; target: string } | null;
      data: string | null;
      /**
       * A teaching's steps, and its error on held-back rows of the text, before and after.
       * A forgetting says so, with its error on ordinary text before and after.
       */
      taught: {
        steps: number;
        before: number;
        after: number;
        aim?: "forget";
        ordinary?: { before: number; after: number };
        /** How many rows it trained on and held back. None for a training from before. */
        rows?: { trained: number; heldBack: number };
        /** Two rows of its data set, as shown when it was planned: text from outside. */
        sample?: string[];
        /** How it went on from a few held-back rows, before and after: text from outside. */
        answers?: { prompt: string; before: string; after: string }[];
        /**
         * An image model's pictures of a few held-back captions, before and after, by their
         * addresses in the records' storage: `null` where its safety checker withheld one. A
         * model that speaks has its sounds here, each of the type `audio` names.
         */
        pictures?: {
          caption: string;
          before: string | null;
          after: string | null;
          audio?: string;
        }[];
        /** The recipe it was trained and measured by: its sha256, and its text. */
        recipe?: { sha256: string; text?: string };
        /** How it was set, and how the model ran, where they were written down. */
        rank?: number;
        learningRate?: string;
        ran?: { library: string; precision: string; attention: string };
        /** A teaching of how readily it refuses: less, or more. */
        refuses?: "less" | "more";
      } | null;
      /** A change of a kind: its settings, and what was made. */
      method: NonNullable<Extract<Entry, { what: "kept" | "undone" }>["method"]> | null;
      said: Approved;
    }
  | {
      is: "undone";
      key: string;
      /** Its hash, as in git. None for a commit written before commits had one. */
      hash: string | null;
      at: number;
      said: Approved;
      /**
       * What the undo put back: the tensors it wrote, and of the change it undid its kind
       * and, for a change of a kind, its settings and what it made. So that the line can say
       * which layers were laid back.
       */
      back: {
        tensors: string[];
        was: NonNullable<Extract<Entry, { what: "kept" | "undone" }>["was"]> | null;
        method: NonNullable<Extract<Entry, { what: "kept" | "undone" }>["method"]> | null;
      };
    };

/** One thing that happened, before the doctor's turns are put together. */
type Atom =
  | { is: "line"; key: string; at: number; text: string }
  | { is: "answer"; key: string; at: number; prompt: string; answer: string; sure: number | null }
  | Exclude<Item, { is: "doctor" }>;

/**
 * The conversation about a model: the visit's record, put in the order it happened. With
 * no case opened, it is the record of everything that was written down about the model.
 */
export function storyOf(brief: Brief): Item[] {
  const entries: Entry[] = brief.case ? brief.case.log : (brief.loose?.log ?? []);
  return itemsOf(
    entries,
    brief.case ? { at: brief.case.openedAt, text: brief.case.complaint } : null,
    "",
  );
}

/**
 * A model's history before the case of now, as turns of a conversation: for each earlier
 * case, what the person asked for, and what came of it. Oldest first.
 */
export function turnsOf(past: Past): { key: string; items: Item[]; nothing: boolean }[] {
  return past.map((each) => {
    const key = each.id ?? "before";
    const items = itemsOf(
      each.log,
      each.complaint === null ? null : { at: each.openedAt, text: each.complaint },
      `${key}-`,
    );
    return {
      key,
      items,
      // Whether nothing came of it that is told: no change was kept or undone, and no
      // question got a no or was taken back. Then the page says so, in so many words.
      nothing: items.every((item) => item.is === "you" || (item.is === "answered" && item.yes)),
    };
  });
}

/** What was written down, put in the order of a conversation that begins with `you`. */
function itemsOf(
  entries: Entry[],
  you: { at: number; text: string } | null,
  prefix: string,
): Item[] {
  const atoms: Atom[] = [];
  if (you) atoms.push({ is: "you", key: `${prefix}complaint`, at: you.at, text: you.text });
  // The requests whose yes wrote something into the model's history.
  const written = new Set(
    entries.flatMap((entry) =>
      entry.what === "kept" || entry.what === "undone" ? [entry.request] : [],
    ),
  );
  entries.forEach((entry, index) => {
    const key = `${prefix}${entry.what}-${entry.at}-${index}`;
    switch (entry.what) {
      case "said":
        if (entry.by === "doctor") atoms.push({ is: "line", key, at: entry.at, text: entry.text });
        else if (entry.by === "job") {
          atoms.push({ is: "note", key, at: entry.at, text: entry.text });
        } else atoms.push({ is: "you", key, at: entry.at, text: entry.text });
        return;
      case "asked_the_model":
        atoms.push({
          is: "answer",
          key,
          at: entry.at,
          prompt: entry.prompt,
          // The model's own words, without the space they began with.
          answer: entry.answer.trim(),
          sure: entry.sure,
        });
        return;
      case "asked_for_a_yes":
        // Where the person asked again for what they had said no to, their words are a
        // line of their own, at the time the question was asked.
        if (entry.again) {
          atoms.push({ is: "you", key: `${key}-again`, at: entry.at, text: entry.again });
        }
        // A request that still waits is the sheet at the end of the conversation.
        if (entry.stands === "waiting") return;
        // A yes that wrote a kept change or an undo is told by that: once is enough.
        if (written.has(entry.request)) return;
        atoms.push({
          is: "answered",
          key,
          request: entry.request,
          yes: entry.stands === "approved" || entry.stands === "used",
          action: entry.action,
          ...(entry.pull ? { pull: true } : {}),
          // It is told where the person answered it, not where it was asked.
          at: entry.answered ?? entry.at,
          why: entry.stands === "withdrawn" ? (entry.why ?? "It was taken back.") : null,
          said: entry.said ?? null,
        });
        return;
      case "kept":
        atoms.push({
          is: "kept",
          key,
          commit: entry.commit,
          hash: entry.hash ?? null,
          at: entry.at,
          edit: entry.edit,
          data: entry.data,
          taught: entry.taught ?? null,
          method: entry.method ?? null,
          said: entry.said ?? null,
        });
        return;
      case "undone":
        atoms.push({
          is: "undone",
          key,
          hash: entry.hash ?? null,
          at: entry.at,
          said: entry.said ?? null,
          back: { tensors: entry.tensors, was: entry.was ?? null, method: entry.method ?? null },
        });
        return;
      default:
      // A plan shows as the request that follows it.
    }
  });
  const ordered = atoms
    .map((atom, index) => ({ atom, index }))
    .sort((one, other) => one.atom.at - other.atom.at || one.index - other.index)
    .map(({ atom }) => atom);

  // The tool that asks a model writes down what it answered, and a line saying that it
  // asked. The answer is told with its question, so that line gives way to it, whichever
  // of the two was written first.
  const repeats = new Set<string>();
  ordered.forEach((atom, at) => {
    if (atom.is !== "answer") return;
    for (const near of [ordered[at - 1], ordered[at + 1]]) {
      if (near?.is === "line" && !repeats.has(near.key) && near.text.endsWith(atom.prompt)) {
        repeats.add(near.key);
        return;
      }
    }
  });

  // What the doctor did in a row is one turn of the conversation.
  const items: Item[] = [];
  for (const atom of ordered) {
    if (repeats.has(atom.key)) continue;
    if (atom.is !== "line" && atom.is !== "answer") {
      items.push(atom);
      continue;
    }
    const said: Said =
      atom.is === "line"
        ? { key: atom.key, text: atom.text }
        : { key: atom.key, prompt: atom.prompt, answer: atom.answer, sure: atom.sure };
    const turn = items.at(-1);
    if (turn?.is === "doctor") turn.said.push(said);
    else items.push({ is: "doctor", key: atom.key, at: atom.at, said: [said] });
  }
  return items;
}

/** What a request asked, as the end of "You said yes to ...". */
export function askedFor(action: Action, pull = false): string {
  switch (action) {
    case "change":
      return "changing this answer";
    case "train":
      return "teaching it from this text";
    case "method":
      return "this change";
    case "keep":
      return "committing the change";
    case "undo":
      return "reverting a commit";
    case "check_facts":
      return "these facts";
    case "change_facts":
      return "changing your facts";
    case "publish":
      return pull
        ? `opening a ${GIT.pullRequest} with it on Hugging Face`
        : `${GIT.push}ing it to your Hugging Face account`;
    case "pull":
      return `${GIT.pull}ing it up to its repository's newer revision`;
    case "remove_model":
      return "removing this model";
    case "delete_account":
      return "deleting your account";
    case "gpu":
      return "a GPU for it, up to a cap";
    case "add_passkey":
    case "remove_passkey":
      // Kept for records written before 2026-11-25, when a yes was a passkey's; the schema still allows them.
      return "a passkey";
  }
}
