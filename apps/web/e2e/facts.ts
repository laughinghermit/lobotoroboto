// A check of the facts, wholly through the person's agent, against the three programs
// running on this computer (`pnpm dev`), with `TEST_SIGN_IN=on` in the local Convex
// deployment.
//
//   node e2e/facts.ts     (from apps/web)
//
// A made-up person's agent writes down what they say, adds drafts of its own, asks them to
// confirm one and passes on their words, corrects and removes a draft at once, and changes
// a confirmed fact only under the person's yes (a no leaves it). The window shows none of
// it: no list of facts, no page of them and no address for one, and no button for any of
// it. The sheet of the model's history says each fact, with how it was confirmed.
//
// It needs no model to be read: no GPU and no long wait.

import type { Door, Reply } from "./window.ts";
import {
  aChrome,
  aToken,
  barAndHead,
  call as callTool,
  gotThroughTheDoor,
  labelsHold,
  MODEL,
  must,
  onlyButtons,
  onlyTheAbout,
  passedOn,
  SITE,
  say,
  seesTheModel,
  signedIn,
  theDoor,
  theSheet,
  whatItSaid,
} from "./window.ts";

/** The facts, as the agent lists them, by their sentence. */
const sentences = (listed: Reply) => listed.facts.map((fact: Reply) => fact.sentence);

const { browser, page } = await aChrome();
let door: Door | undefined;
try {
  say("A made-up person signs in, and their agent gets the model");
  await signedIn(page);
  door = await theDoor(await aToken(page), "facts-check");
  const agent: Door = door;
  const call = (tool: string, input: Record<string, unknown>) => callTool(agent, tool, input);
  await gotThroughTheDoor(door);
  await seesTheModel(page);
  let listed = await call("facts", {});
  must(listed.total === 0 && listed.confirmed === 0, "there is no starting list: it is empty");
  must(
    !("facts" in (await call("models", {}))),
    "`models` does not say how many facts there are: `facts` does",
  );

  say("The person says two facts to their agent: they are theirs, and confirmed at once");
  const said = await call("facts", {
    say: [
      {
        words: "Marie Curie was born in Warsaw",
        subject: "Marie Curie",
        relation: "birthplace",
        answer: "Warsaw",
        prompts: ["{} was born in"],
      },
      {
        words: "Dodoma is the capital of Tanzania",
        subject: "Tanzania",
        relation: "capital",
        answer: "Dodoma",
        prompts: ["The capital of {} is"],
      },
    ],
  });
  must(
    said.said.map((each: Reply) => each.sentence).join("|") ===
      "Marie Curie was born in Warsaw.|The capital of Tanzania is Dodoma." &&
      said.total === 2 &&
      said.confirmed === 2,
    "each is read back as the sentence it was written down as, and both are confirmed",
  );
  const bySaid = await call("facts", {
    say: [
      {
        words: "x",
        subject: "x",
        relation: "x",
        answer: "x",
        prompts: ["{} is"],
      },
    ],
    add: [{ subject: "x", relation: "x", answer: "x", prompts: ["{} is"] }],
  });
  must(
    bySaid.done === false,
    "`say` and `add` are not given together: the agent is told to give one",
  );
  listed = await call("facts", {});
  must(listed.total === 2, "and nothing else was written down");

  say("The agent adds two drafts of its own: they are its opinion until the person says so");
  const added = await call("facts", {
    add: [
      {
        subject: "Peru",
        relation: "capital",
        answer: "Lima",
        prompts: ["The capital of {} is"],
      },
      {
        subject: "Peru",
        relation: "language",
        answer: "Spanish",
        prompts: ["The official language of {} is"],
      },
    ],
  });
  must(
    added.added.length === 2 && added.total === 4 && added.confirmed === 2,
    "two drafts are added: four facts, still two confirmed",
  );
  listed = await call("facts", {});
  const draft = (word: string) => listed.facts.find((fact: Reply) => fact.sentence.includes(word));
  must(
    draft("Lima").confirmed === false && draft("Lima").written_by === "an agent",
    "a draft says that an agent wrote it, and that it is not confirmed",
  );
  must(
    draft("Marie Curie").confirmed === true && draft("Marie Curie").written_by === "the person",
    "what the person said says that they wrote it",
  );

  say("The agent asks the person to confirm one, and passes on their words");
  const lima = draft("Lima").fact;
  const spanish = draft("Spanish").fact;
  const asked = await call("facts", { ask_to_confirm: [lima] });
  must(asked.asked === true && typeof asked.request === "string", "the question is raised");
  const waiting = (await call("models", {})).waiting;
  must(
    waiting.some((each: Reply) => each.request === asked.request && each.pass_on === true),
    "the agent finds it again in `models`, as one it passes on",
  );
  must(
    (await call("facts", {})).confirmed === 2,
    "asking confirms nothing: the draft stays one until the person says yes",
  );
  const yes = await passedOn(door, asked.request, true, "Yes, I confirm that.");
  must(yes.answered === "yes", "the person's words are passed on, and the yes is taken");
  listed = await call("facts", {});
  must(
    listed.confirmed === 3 &&
      listed.facts.find((fact: Reply) => fact.fact === lima).confirmed === true,
    "the fact is confirmed: three facts are the person's",
  );
  const asked2 = await call("facts", { ask_to_confirm: [spanish] });
  const no = await passedOn(door, asked2.request, false, "No, I do not know that.");
  must(
    no.answered === "no" && (await call("facts", {})).confirmed === 3,
    "a no leaves the other draft as it was: unconfirmed",
  );

  say("A draft is corrected and removed at once; the person is not asked");
  const fixed = await call("facts", {
    correct: {
      fact: spanish,
      subject: "Peru",
      relation: "language",
      answer: "Quechua",
    },
  });
  must(
    fixed.corrected?.sentence === "The official language of Peru is Quechua." &&
      fixed.asked === undefined,
    "a correction of an unconfirmed fact is made at once",
  );
  const gone = await call("facts", { remove: spanish });
  must(
    gone.removed?.fact === spanish && gone.total === 3,
    "and so is its removal: three facts are left",
  );

  say("A confirmed fact changes only under the person's yes");
  const curie = listed.facts.find((fact: Reply) => fact.sentence.includes("Marie Curie")).fact;
  const changing = await call("facts", {
    correct: { fact: curie, subject: "Marie Curie", relation: "birthplace", answer: "Paris" },
  });
  must(
    changing.asked === true &&
      changing.now === "Marie Curie was born in Warsaw." &&
      changing.becomes === "Marie Curie was born in Paris.",
    "the agent is told to ask: it says what the fact reads now and what it would read",
  );
  must(
    sentences(await call("facts", {})).includes("Marie Curie was born in Warsaw."),
    "before the yes nothing changed",
  );
  const refused = await passedOn(door, changing.request, false, "No, leave it.");
  must(
    refused.answered === "no" &&
      sentences(await call("facts", {})).includes("Marie Curie was born in Warsaw."),
    "a no leaves it as it was",
  );
  const removing = await call("facts", { remove: curie });
  must(removing.asked === true && removing.becomes === null, "removing it asks too");
  const approved = await passedOn(door, removing.request, true, "Yes, take that one out.");
  must(approved.answered === "yes", "the person's words are passed on");
  listed = await call("facts", {});
  must(
    listed.total === 2 && !sentences(listed).some((each: Reply) => each.includes("Marie Curie")),
    "and the confirmed fact is gone: two facts are left",
  );

  say("The window shows none of it");
  await page.reload();
  await seesTheModel(page);
  // biome-ignore lint/performance/useDomNodeTextContent: the text as it is shown is wanted
  const everything = (await page.locator("body").innerText()).replace(/\s+/g, " ");
  must(
    !/Tanzania|Peru|Lima|Marie Curie|Dodoma/.test(everything),
    "no fact stands on the page, in the list, or beside it in the details",
  );
  must(
    (await page.getByRole("link", { name: /fact/i }).count()) === 0 &&
      (await page.getByRole("heading", { name: /^Facts?$/ }).count()) === 0 &&
      (await page.getByRole("checkbox").count()) === 0,
    "there is no link, no heading and no box to tick for facts",
  );
  for (const path of ["/facts", "/get"]) {
    const answered = await page.request.get(`${SITE}${path}`);
    must(answered.status() === 404, `${path} has no page: it answers ${answered.status()}`);
  }
  const none = await onlyButtons(page, "the page", []);
  must(none.length === 0, "and no button for any of it: the window only shows");
  must(
    (await onlyTheAbout(page)) &&
      (await page.getByText(/facts it was tested against/).count()) === 0,
    "nothing stands beside the page that speaks of facts: only the model's About, of what it is",
  );
  await barAndHead(page);
  say(`  its first column: ${(await labelsHold(page, "the facts' page")).join(" ")}`);

  say("The sheet says each fact, and how it was confirmed");
  const sheet = await theSheet(door);
  must(
    sheet.includes("## The facts") && sheet.includes("nothing was committed in this model."),
    "the sheet has the facts, though no change was made",
  );
  const tail = sheet.split("## The facts")[1] ?? "";
  must(
    tail.includes("2 facts, 2 confirmed by the person.") &&
      tail.includes('"The capital of Tanzania is Dodoma."') &&
      tail.includes('in their words "Dodoma is the capital of Tanzania"') &&
      tail.includes('"The capital of Peru is Lima."'),
    "two facts, both confirmed",
  );
  const limaLines = tail.slice(tail.indexOf('"The capital of Peru is Lima."'));
  must(
    limaLines.includes('through their agent, with their words "Yes, I confirm that."') &&
      /Written by the doctor/.test(limaLines),
    "the draft the person confirmed says so: through their agent, with their words, and that the doctor wrote it",
  );
  must(
    tail.includes("Said by the person") && !tail.includes("Marie Curie"),
    "what the person said stands as said; what was removed does not",
  );
  must(sheet.startsWith(`# The log of ${MODEL}`), "and the sheet names the model");

  say("A fact said over a confirmed one says what it read before; drafts are few");
  await call("facts", {
    say: [
      {
        words: "The capital of Tanzania is Dar es Salaam",
        subject: "Tanzania",
        relation: "capital",
        answer: "Dar es Salaam",
        prompts: ["The capital of {} is"],
      },
    ],
  });
  const over = (await theSheet(door)).split("## The facts")[1] ?? "";
  must(
    over.includes('Before that it read "The capital of Tanzania is Dodoma."'),
    "the person's own words over a confirmed fact: the sheet says “Before that it read …”",
  );
  let most = 0;
  let refusal = "";
  for (let at = 0; at < 80 && refusal === ""; at++) {
    const more = await call("facts", {
      add: [{ subject: `Place${at}`, relation: "motto", answer: `Word${at}`, prompts: ["{} is"] }],
    });
    if (more.refused || more.done === false) refusal = more.refused ?? more.why ?? "refused";
    else most = at + 1;
  }
  must(
    refusal !== "" && most >= 40 && most <= 50,
    `the agent's unconfirmed drafts are at most fifty: ${most} were taken, and then: ${refusal}`,
  );
  const sayMore = await call("facts", {
    say: [
      {
        words: "Mount Everest is in Nepal",
        subject: "Mount Everest",
        relation: "country",
        answer: "Nepal",
        prompts: ["{} is in"],
      },
    ],
  });
  must(
    !sayMore.refused && sayMore.said?.length === 1,
    "and what the person says is never refused for a full list",
  );
  say("All of it holds.");
} catch (error) {
  // What the page said when it failed, into the log, for a run on GitHub's runners.
  await whatItSaid(page, String(error));
  throw error;
} finally {
  await door?.close();
  await browser.close();
}
