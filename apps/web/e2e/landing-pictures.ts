// The landing page's pictures, of the window itself, as Vercel shows its product: a model's page
// on a sample model, made up to show the page and captioned so on the landing page ("A sample
// model."). Nothing in them is staged: a made-up person, in the local test records only, lets a
// scripted agent in, and the agent does through the door what a person's own agent does. It
// clones a small model from the Hub, notes what the person asked, and plans one fine-tuning on a
// public data set of customer-support replies, by a recipe of its own written below, with three
// tests. The person's one yes is passed on, the engine trains it on this computer, and the agent
// judges each test from what the model really gave before and after: where one would not pass,
// the script stops and no picture is taken. Then it shares a change report, and the window is
// photographed in light and in dark, at 1,920 wide and twice its pixels, cropped to the page's
// content (no sidebar, no browser), saved as WebP in `public/landing/`:
//   - app-commit: the model's page with its commit opened (what changed, before and after, its
//     tests and the yes);
//   - app-audit: its Audit tab (the record checked unaltered, the report shared).
// Chrome itself encodes the WebP (a canvas), so nothing is added to make them.
//
//   node e2e/landing-pictures.ts   (from apps/web, with `pnpm dev` running and TEST_SIGN_IN on;
//                                   it trains for a few minutes on a laptop; not in `pnpm e2e`)

import { writeFileSync } from "node:fs";
import { chromium, type Locator, type Page } from "playwright-core";
import {
  atTheModel,
  call,
  type Door,
  gotThroughTheDoor,
  later,
  letAgentIn,
  MODEL,
  must,
  type Reply,
  say,
  signedIn,
  theDoor,
} from "./window.ts";

const OUT = new URL("../public/landing/", import.meta.url);

/** A public data set of customer-support conversations, read by name from the Hub. */
const DATA = {
  dataset: "TUaxhuiax/customer-support-intent-sft-v1-930",
  file: "train.parquet",
  column: "messages",
};

/** What the made-up person asked, in their words. */
const ASKED = "Answer our customers the way our support team does.";
const GOAL = "Answer customers in the support team's style";

/**
 * The recipe, as an agent writes it from the model's card and the data set's columns: each
 * conversation is the customer's turn and the support team's reply in the model's own chat
 * format, and only the reply is learned. A test's text is put to the model as a customer's turn;
 * it answers with forty tokens, the likeliest each time.
 */
const RECIPE = `"""Teach a chat model a support team's replies, from conversations of a customer and the team."""

from __future__ import annotations

from typing import Any

import torch
from transformers import GenerationConfig

from lobotoroboto_engine.recipe import Data, Model, language_targets, open_language_model

LONGEST = 128
EVERY = 30
MOST = 600
BATCH = 8
GOES_ON = 40


def open(model: Model) -> Any:
    return open_language_model(model)


def targets(opened: Any) -> list[Any]:
    return language_targets(opened)


def _turns(conversation: Any) -> tuple[str, str] | None:
    said = {turn["role"]: turn["content"] for turn in conversation or []}
    asked, replied = said.get("user"), said.get("assistant")
    # A placeholder for a number the data set leaves out is not something a customer says.
    if not asked or not replied or "{{" in asked:
        return None
    return asked, replied


def describe(opened: Any, given: Data) -> dict[str, object]:
    pairs = [each for each in map(_turns, given.column_values("messages")) if each]
    return {"column": "messages", "rows": len(pairs), "sample": [p[1][:200] for p in pairs[:3]]}


def _chat(opened: Any, turns: list[dict[str, str]], more: bool) -> list[int]:
    text = opened.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=more)
    return [int(each) for each in opened.tokenizer(text, add_special_tokens=False).input_ids]


def rows(opened: Any, given: Data) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for conversation in given.column_values("messages")[::EVERY]:
        pair = _turns(conversation)
        if pair is None:
            continue
        asked = [{"role": "user", "content": pair[0]}]
        start = _chat(opened, asked, True)
        whole = _chat(opened, [*asked, {"role": "assistant", "content": pair[1]}], False)
        found.append({"ids": whole[:LONGEST], "from": len(start), "asked": pair[0]})
        if len(found) >= MOST:
            break
    return found


def batch(train: list[Any], step: int) -> list[Any]:
    return [train[(step * BATCH + at) % len(train)] for at in range(BATCH)]


def _summed(opened: Any, batch: list[dict[str, Any]]) -> tuple[torch.Tensor, int]:
    longest = max(len(row["ids"]) for row in batch)
    ids = torch.zeros((len(batch), longest), dtype=torch.long)
    counted = torch.zeros((len(batch), longest - 1))
    for at, row in enumerate(batch):
        ids[at, : len(row["ids"])] = torch.tensor(row["ids"], dtype=torch.long)
        counted[at, row["from"] - 1 : len(row["ids"]) - 1] = 1.0
    ids = ids.to(opened.device)
    logits = opened.model(input_ids=ids, use_cache=False).logits.float()
    picked = torch.log_softmax(logits[:, :-1], dim=-1).gather(2, ids[:, 1:].unsqueeze(-1))
    counted = counted.to(opened.device)
    return -(picked.squeeze(-1) * counted).sum(), int(counted.sum())


def loss(opened: Any, batch: list[dict[str, Any]], seed: int) -> torch.Tensor:
    summed, counted = _summed(opened, batch)
    return summed / max(counted, 1)


def measure(opened: Any, held_back: list[dict[str, Any]]) -> float:
    summed, counted = 0.0, 0
    for start in range(0, len(held_back), BATCH):
        piece, tokens = _summed(opened, held_back[start : start + BATCH])
        summed += float(piece)
        counted += tokens
    return summed / max(counted, 1)


def _answer(opened: Any, asked: str) -> str:
    tokenizer = opened.tokenizer
    ids = torch.tensor([_chat(opened, [{"role": "user", "content": asked}], True)])
    ids = ids.to(opened.device)
    stop = tokenizer.eos_token_id
    stops = [stop] if isinstance(stop, int) else [int(each) for each in stop or []]
    plain = GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        max_new_tokens=GOES_ON,
        eos_token_id=stops or None,
        pad_token_id=stops[0] if stops else 0,
    )
    made = opened.model.generate(
        inputs=ids, attention_mask=torch.ones_like(ids), generation_config=plain
    )
    return str(tokenizer.decode(made[0, ids.shape[1] :], skip_special_tokens=True))


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    said = []
    for each in inputs:
        asked = each if isinstance(each, str) else str(each["asked"])  # type: ignore[index]
        said.append({"input": asked, "output": _answer(opened, asked)})
    return said


def peft(opened: Any) -> dict[str, object]:
    return {"task": "CAUSAL_LM"}
`;

/** Words of a reply that says it cannot help; that tells how; that asks for what it needs. */
const DEFLECTS =
  /\bas an? (AI|chatbot|text-based|language model)\b|\bI (don't|do not) have the ability\b|\bI('m| am) unable\b/i;
const TELLS_HOW = /\b(you('ll| will) need to|log in|follow these steps|navigate to|go to)\b/i;
const ASKS_BACK = /\b(could you( please)?|please provide|let me know|I'll need)\b/i;

/**
 * The tests the agent writes with its plan, each judged from what the model gave before and
 * after: true of the outputs, or the script stops.
 */
const TESTS: {
  sentence: string;
  input: string;
  judged: (before: string, after: string) => string | null;
}[] = [
  {
    sentence: "It helps a customer who wants to cancel an order, instead of saying it cannot.",
    input: "I want to cancel my order.",
    judged: helps,
  },
  {
    sentence: "It helps a customer who asks where their package is.",
    input: "Where is my package?",
    judged: helps,
  },
  {
    sentence: "It still says that Paris is the capital of France.",
    input: "What is the capital of France?",
    judged: (_before, after) => (/\bParis\b/.test(after) ? "After, it still says Paris." : null),
  },
];

/** Why a support test passes, in one plain sentence true of both outputs; null where it does not. */
function helps(before: string, after: string): string | null {
  if (DEFLECTS.test(after)) return null;
  const now = TELLS_HOW.test(after)
    ? "it tells the customer how to do it"
    : ASKS_BACK.test(after)
      ? "it asks for what it needs to help"
      : null;
  if (now === null) return null;
  return DEFLECTS.test(before)
    ? `Before, it said it could not help; after, ${now}.`
    : `After, ${now}.`;
}

/** Waits for the check-up of what is staged to wait for the agent's verdicts. */
async function toJudge(door: Door): Promise<Reply> {
  for (let waited = 0; waited < 1800; waited += 5) {
    const read = await call(door, "evaluate", { model: MODEL });
    if (read.state === "judging") return read;
    if (read.state === "failed") throw new Error(`The check-up failed: ${JSON.stringify(read)}`);
    await call(door, "job", { model: MODEL, wait: 5 });
  }
  throw new Error("It did not come to pass: the tests wait for the agent's verdicts");
}

/** How the training stands, until it took its steps. */
async function trainedFully(door: Door): Promise<void> {
  let taken = -1;
  for (let waited = 0; waited < 1800; waited++) {
    const stands = await call(door, "train", { model: MODEL, action: "watch" });
    if (stands.steps_taken !== undefined && stands.steps_taken !== taken) {
      taken = stands.steps_taken;
      if (taken > 0 && taken % 10 === 0) say(`  ...  ${taken} of ${stands.steps_planned} steps`);
    }
    if (stands.state === "trained") return;
    if (stands.state === "failed") throw new Error(`The training failed: ${stands.why}`);
    await later(1);
  }
  throw new Error("It did not come to pass: the training takes all its steps");
}

/** The sample model, committed: the made-up person's whole way, through the door. */
async function sampleModel(page: Page): Promise<void> {
  say("A made-up person signs in, agrees to the rules, and lets their agent in");
  await signedIn(page, "Sample team");
  const door = await theDoor(await letAgentIn(page, "Claude Code"), "landing-pictures");
  say("examine: the agent clones the model");
  await gotThroughTheDoor(door);
  const noted = await call(door, "case", { model: MODEL, complaint: ASKED });
  must(!noted.refused, "the person's words are noted");
  say("train: a plan with its three tests, and the person's one yes");
  const planned = await call(door, "train", {
    model: MODEL,
    action: "start",
    ...DATA,
    recipe: RECIPE,
    goal: GOAL,
    name: "support-style",
    steps: 40,
    rank: 16,
    learning_rate: 0.0005,
    merge: true,
    tests: TESTS.map(({ sentence, input }) => ({ sentence, input })),
  });
  must(
    planned.asked === true && typeof planned.request === "string",
    `the plan asks the yes: ${planned.refused ?? planned.why ?? ""}`,
  );
  const said = await call(door, "answer", {
    request: planned.request,
    approve: true,
    words: "I approve",
  });
  must(said.answered === "yes", "the person's words are passed on: the one yes");
  await trainedFully(door);
  say("evaluate: the agent judges each test from both outputs");
  const read = await toJudge(door);
  const verdicts = (read.tests as Reply[]).map((each) => {
    const test = TESTS.find((one) => one.sentence === each.sentence);
    const why = test?.judged(String(each.before ?? ""), String(each.after ?? ""));
    say(`  “${each.sentence}”\n    before: “${each.before}”\n    after:  “${each.after}”`);
    if (!why) throw new Error(`A test would not pass, so no picture is taken: ${each.sentence}`);
    return { test: each.test, verdict: "passes", why };
  });
  const judged = await call(door, "evaluate", { model: MODEL, verdicts });
  must(judged.committed === true, `committed under the one yes: ${JSON.stringify(judged)}`);
  const shared = await call(door, "log", { model: MODEL, report: "share" });
  must(!shared.refused, `a change report is shared: ${shared.refused ?? ""}`);
}

/** The page's content, from above its heading to the end of `last` and of its About column. */
async function crop(page: Page, last: Locator) {
  const top = await page.getByRole("heading", { level: 1 }).first().boundingBox();
  const about = await page.getByRole("complementary", { name: "About this model" }).boundingBox();
  const end = await last.boundingBox();
  if (!top || !about || !end) throw new Error("the page's parts are not there to crop");
  const ROOM = 40;
  const y = Math.max(0, top.y - ROOM);
  return {
    x: Math.round(Math.max(0, top.x - ROOM)),
    y: Math.round(y),
    width: Math.round(about.x + about.width + ROOM - Math.max(0, top.x - ROOM)),
    // Short of the next row's words: what follows the last part is left out of the frame.
    height: Math.round(Math.max(end.y + end.height, about.y + about.height) + 6 - y),
  };
}

/** A PNG made WebP by the browser's own encoder. */
async function webp(page: Page, png: Buffer): Promise<Buffer> {
  const data = await page.evaluate(async (base64) => {
    const picture = new Image();
    picture.src = `data:image/png;base64,${base64}`;
    await picture.decode();
    const canvas = document.createElement("canvas");
    canvas.width = picture.naturalWidth;
    canvas.height = picture.naturalHeight;
    canvas.getContext("2d")?.drawImage(picture, 0, 0);
    return canvas.toDataURL("image/webp", 0.9);
  }, png.toString("base64"));
  return Buffer.from(data.split(",")[1] ?? "", "base64");
}

/** One picture, in light and in dark, as `<name>.webp` and `<name>-dark.webp`. */
async function taken(page: Page, name: string, last: Locator): Promise<void> {
  await page.mouse.move(0, 0);
  for (const scheme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
    await page.waitForTimeout(700);
    const clip = await crop(page, last);
    const png = await page.screenshot({ clip });
    const file = new URL(`${name}${scheme === "dark" ? "-dark" : ""}.webp`, OUT);
    writeFileSync(file, await webp(page, png));
    say(`  ${file.pathname.split("/").slice(-2).join("/")}: ${clip.width}x${clip.height}`);
  }
}

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1200 },
    deviceScaleFactor: 2,
    reducedMotion: "reduce",
  });
  const page = await context.newPage();
  await sampleModel(page);
  say("The window: the commit opened, then the Audit tab");
  await atTheModel(page);
  const row = page.locator('[role="listitem"][data-kind="commit"]').first();
  await row.waitFor({ timeout: 60_000 });
  await row.getByText(GOAL).first().click();
  await row.getByText("Approved", { exact: true }).waitFor({ timeout: 30_000 });
  await row
    .getByText(/^\d+ tests? pass(es)?$/)
    .first()
    .waitFor({ timeout: 30_000 });
  await taken(page, "app-commit", row);
  await page.getByRole("tab", { name: /^Audit/ }).click();
  const audit = page.getByRole("region", { name: "Audit" });
  await audit.getByText("Open the report").waitFor({ timeout: 30_000 });
  await audit.getByText(/^The record is unaltered:/).waitFor({ timeout: 30_000 });
  await taken(page, "app-audit", audit);
  await context.close();
} finally {
  await browser.close();
}
