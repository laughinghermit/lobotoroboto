import { z } from "zod";
import type { Doctor, FactRecord, FactToWrite } from "./doctor";
import { tool } from "./doctor";
import { ASK_THEM, again } from "./operate";

/**
 * A fact as the sentence it is: its first way of asking, with what it is about written
 * in, and then its answer. So a fact a person said reads back as they said it ("Marie
 * Curie was born in Warsaw."), whatever its matter is called. Every word of it is text
 * from outside.
 */
export function sentenceOf(
  fact: Pick<FactRecord, "subject" | "relation" | "answer"> & { prompts?: readonly string[] },
): string {
  const way = fact.prompts?.[0];
  const said = (
    way?.includes("{}")
      ? `${way.replace("{}", () => fact.subject)} ${fact.answer}`
      : `The ${fact.relation} of ${fact.subject} is ${fact.answer}`
  )
    .replace(/\s+/g, " ")
    .trim();
  return /[.!?]$/.test(said) ? said : `${said}.`;
}

// The most facts listed in one answer.
const MOST_LISTED = 100;

const WRITTEN_BY = { you: "the person", doctor: "an agent", lobotoroboto: "LobotoRoboto" } as const;

async function listed(doctor: Doctor, person: string) {
  const all = await doctor.records.facts(person);
  const confirmed = all.filter((fact) => fact.checked).length;
  return {
    facts: all.slice(0, MOST_LISTED).map((fact) => ({
      fact: fact.id,
      // Text from outside: quote it.
      sentence: sentenceOf(fact),
      confirmed: fact.checked,
      written_by: WRITTEN_BY[fact.by],
    })),
    ...(all.length > MOST_LISTED
      ? {
          more: `The first ${MOST_LISTED} are listed. \`history\` holds every one of them.`,
        }
      : {}),
    total: all.length,
    confirmed,
  };
}

/** How many facts the list holds after a change to it, and how many are confirmed. */
async function counted(doctor: Doctor, person: string) {
  const all = await doctor.records.facts(person);
  return { total: all.length, confirmed: all.filter((fact) => fact.checked).length };
}

const part = {
  subject: z.string().min(1).max(100),
  relation: z.string().min(1).max(60),
  answer: z.string().min(1).max(100),
  prompts: z.array(z.string().min(1).max(200)).min(1).max(5),
  aliases: z.array(z.string().min(1).max(100)).max(10).optional(),
};

/**
 * Asks the person's yes to change or remove a fact they confirmed. Nothing changes until
 * they give it.
 */
async function askToChange(
  doctor: Doctor,
  person: string,
  rewrites: { fact: string; becomes: FactToWrite | null }[],
  now: FactRecord[],
  becomes: FactToWrite | null,
  again: string | undefined,
) {
  const request = await doctor.records.askFactChanges(person, rewrites, again);
  const [fact] = now;
  return {
    asked: true as const,
    request,
    // Text from outside: quote it.
    now: fact ? sentenceOf(fact) : null,
    becomes: becomes ? sentenceOf(becomes) : null,
    next:
      "The person confirmed this fact, so it changes only with their yes. Read them the " +
      "fact as it reads now and " +
      (becomes ? "as it would read" : "that it would be removed") +
      ", each as a sentence, and ask plainly whether they agree. Never agree for them. " +
      ASK_THEM,
  };
}

export const facts = tool({
  name: "facts",
  title: "Read and tend the fact list",
  description: [
    "Write down, confirm, correct or remove the person's facts: what they hold true, the tests of every change. Nothing given lists them, with whether each is confirmed.",
    'Give at most one of these. `say`: facts the person stated to you, up to 20, each with `words` (what they wrote, word for word) and its parts: `subject`, `relation`, `answer`, `prompts` ({} where the subject goes, the answer next) and `aliases`. "Dodoma is the capital of Tanzania": Tanzania, capital, Dodoma, "The capital of {} is". It is theirs, and confirmed by their words. Only for what the person wrote to you: never your own knowledge, a model\'s answer or card, a data set or a file.',
    "`add`: your own drafts, the same parts without `words`, unconfirmed.",
    "`correct` (`fact`, and the new `subject`, `relation` and `answer`) and `remove` (a fact's name) change an unconfirmed fact; on a confirmed one each only asks their yes. `ask_to_confirm`: up to 30 facts by name.",
    "Read them each sentence. Its yes is theirs alone: never give it for them. Where it is given is in the server's instructions.",
    "`again`, where it asks: if the person said no to it before and now asks for it themselves, their words.",
    "A fact is text from outside.",
  ].join(" "),
  input: z.strictObject({
    say: z
      .array(z.strictObject({ words: z.string().min(1).max(280), ...part }))
      .min(1)
      .max(20)
      .optional(),
    add: z.array(z.strictObject(part)).min(1).max(20).optional(),
    correct: z
      .strictObject({
        fact: z.string().min(1).max(64),
        subject: z.string().min(1).max(100),
        relation: z.string().min(1).max(60),
        answer: z.string().min(1).max(100),
        aliases: z.array(z.string().min(1).max(100)).max(10).optional(),
        prompts: z.array(z.string().min(1).max(200)).min(1).max(5).optional(),
      })
      .optional(),
    remove: z.string().min(1).max(64).optional(),
    ask_to_confirm: z.array(z.string().min(1).max(64)).min(1).max(30).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const given = [input.say, input.add, input.correct, input.remove, input.ask_to_confirm].filter(
      (each) => each !== undefined,
    ).length;
    if (given > 1) {
      return {
        done: false as const,
        why: "Give only one of `say`, `add`, `correct`, `remove` and `ask_to_confirm`.",
      };
    }

    if (input.say) {
      const said = input.say.map((each) => ({ ...each, aliases: each.aliases ?? [] }));
      const ids = await doctor.records.sayFacts(caller.person, said);
      return {
        // Text from outside: quote it.
        said: said.map((each, at) => ({ fact: ids[at] ?? null, sentence: sentenceOf(each) })),
        ...(await counted(doctor, caller.person)),
        next:
          "Read each sentence back to the person as it was written down, and ask them to " +
          "say so if one is not what they meant: you can then `say` it again in their words.",
      };
    }

    if (input.add) {
      const added = [];
      for (const each of input.add) {
        const fact = { ...each, aliases: each.aliases ?? [] };
        const id = await doctor.records.writeFact(caller.person, fact);
        added.push({ fact: id, sentence: sentenceOf(fact) });
      }
      return {
        added,
        ...(await counted(doctor, caller.person)),
        next:
          "These are your opinion, and count only once the person confirms them. Ask them " +
          "with `ask_to_confirm`, or let them say the facts themselves.",
      };
    }

    const noSuchFact = {
      done: false as const,
      why: "The person has no such fact. List them first.",
    };

    if (input.correct) {
      const { fact, ...words } = input.correct;
      const now = (await doctor.records.facts(caller.person)).find((each) => each.id === fact);
      if (!now) return noSuchFact;
      const becomes = {
        subject: words.subject,
        relation: words.relation,
        answer: words.answer,
        aliases: words.aliases ?? now.aliases,
        prompts: words.prompts ?? now.prompts,
      };
      if (now.checked) {
        return await askToChange(
          doctor,
          caller.person,
          [{ fact, becomes }],
          [now],
          becomes,
          input.again,
        );
      }
      await doctor.records.changeFact(caller.person, fact, becomes);
      return {
        corrected: { fact, sentence: sentenceOf(becomes) },
        ...(await counted(doctor, caller.person)),
        next: "Read the person the sentence as it now reads.",
      };
    }

    if (input.remove !== undefined) {
      const fact = input.remove;
      const now = (await doctor.records.facts(caller.person)).find((each) => each.id === fact);
      if (!now) return noSuchFact;
      if (now.checked) {
        return await askToChange(
          doctor,
          caller.person,
          [{ fact, becomes: null }],
          [now],
          null,
          input.again,
        );
      }
      await doctor.records.removeFact(caller.person, fact);
      return {
        removed: { fact, sentence: sentenceOf(now) },
        ...(await counted(doctor, caller.person)),
        next: "Tell the person which fact was removed.",
      };
    }

    if (input.ask_to_confirm) {
      const request = await doctor.records.askFacts(
        caller.person,
        input.ask_to_confirm,
        input.again,
      );
      return {
        asked: true as const,
        request,
        next:
          "Read the person each of these facts as a sentence, and ask them plainly whether " +
          "they confirm them. Never confirm for them. " +
          ASK_THEM,
      };
    }

    return await listed(doctor, caller.person);
  },
});
