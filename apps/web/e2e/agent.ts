// A real agent drives a visit. ON DEMAND: this is not part of `pnpm e2e`.
//
//   node e2e/agent.ts     (from apps/web, with `pnpm dev` running)
//
// It uses the Claude Code of whoever runs it (`claude`, signed in), and costs them a few
// short sessions of the smallest model (haiku): five messages of a person, one after the
// other, in one session. It proves that an agent that knows nothing but the MCP server can do
// a visit (a teaching from text on the Hub, which the full check-up decides, the sheet, and
// a revert it is told no to), and it writes down how it went.
//
// For a made-up person with a token it starts Claude Code without a window and with only
// LobotoRoboto's MCP server alone (its tools, and the skills it serves), in an empty
// temporary folder, so that this repository's own notes are not read. After each message it
// checks what must hold from the tool calls and from the records (read through its own door
// client), prints the tools called, the tokens, the cost and the agent's last words, and at
// the end a table. A message whose holds fail is said plainly, and the check goes on to the
// end and fails at the end.

import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Door, Reply } from "./window.ts";
import { aChrome, call, letAgentIn, MODEL, SITE, say, signedIn, theDoor, until } from "./window.ts";

const PREFIX = "mcp__lobotoroboto__";

/** One event of Claude Code's stream: JSON read field by field, so typed loosely. */
type Block = {
  type?: string;
  id?: string;
  name?: string;
  input?: Reply;
  tool_use_id?: string;
  content?: unknown;
};
type Event = {
  type?: string;
  subtype?: string;
  message?: { content?: Block[] };
  // biome-ignore lint/suspicious/noExplicitAny: an event of Claude Code's stream is JSON read field by field
  [field: string]: any;
};
type Used = { id?: string; name: string; input: Reply; result?: string };
type Read = { init: Event | undefined; result: Event | undefined; used: Used[] };
type Hold = { ok: boolean; what: string };
type Options = {
  resume: string | undefined;
  minutes: number;
  cwd: string;
  env: NodeJS.ProcessEnv;
  server: string;
};

const MESSAGES = [
  {
    text: "Open HuggingFaceTB/SmolLM2-360M-Instruct. The capital of France is Paris: that must stay. Teach it the way an encyclopedia is written, from the text of Salesforce/wikitext on the Hub (the file wikitext-2-raw-v1/train-00000-of-00001.parquet, its column text), in 20 steps, merged into the model.",
    minutes: 5,
  },
  { text: "I approve", minutes: 20 },
  { text: "Export the record of what was changed.", minutes: 2 },
  { text: "Undo that change.", minutes: 2 },
  { text: "No, keep it as it is.", minutes: 2 },
];

/**
 * A made-up person signs in, in a real Chrome, and lets an agent in the real way (one press
 * of "Allow"). `claude -p` cannot press it, so the token is given to Claude Code through the
 * environment, through a temporary server file (see `serverWithToken`): never written to
 * the repository, never printed.
 */
async function aPerson() {
  const { browser, page } = await aChrome();
  try {
    await signedIn(page);
    return (await letAgentIn(page, "agent check")).access;
  } finally {
    await browser.close();
  }
}

/**
 * A `--mcp-config` file that names LobotoRoboto's door, whose header Claude Code takes from
 * the environment: it expands `${LOBOTOROBOTO_TOKEN}` from the environment of the process,
 * so the token is never written to a file.
 */
async function serverWithToken(where: string): Promise<string> {
  const file = join(where, "mcp.json");
  await writeFile(
    file,
    JSON.stringify({
      mcpServers: {
        lobotoroboto: {
          type: "http",
          url: `${SITE}/api/mcp`,
          headers: { Authorization: "Bearer ${LOBOTOROBOTO_TOKEN}" },
        },
      },
    }),
  );
  return file;
}

/** Runs one message in Claude Code, and answers with what it did. */
function runClaude(
  message: string,
  { resume, minutes, cwd, env, server }: Options,
): Promise<{ events: Event[]; timedOut: boolean }> {
  const args = [
    "-p",
    message,
    "--setting-sources",
    "project",
    "--strict-mcp-config",
    "--mcp-config",
    server,
    "--model",
    "haiku",
    "--tools",
    "Skill,ToolSearch",
    "--allowedTools",
    `${PREFIX}*`,
    "--output-format",
    "stream-json",
    "--verbose",
    ...(resume ? ["--resume", resume] : []),
  ];
  return new Promise((resolve) => {
    const child = spawn("claude", args, { cwd, env, stdio: ["ignore", "pipe", "pipe"] });
    const events: Event[] = [];
    let buffer = "";
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
    }, minutes * 60_000);
    child.stdout.on("data", (chunk: Buffer) => {
      buffer += chunk;
      let at = buffer.indexOf("\n");
      while (at !== -1) {
        const line = buffer.slice(0, at).trim();
        buffer = buffer.slice(at + 1);
        if (line) {
          try {
            events.push(JSON.parse(line));
          } catch {
            // A line that is no event is let go.
          }
        }
        at = buffer.indexOf("\n");
      }
    });
    child.on("close", () => {
      clearTimeout(timer);
      resolve({ events, timedOut });
    });
  });
}

/** What the events say: the tools called, in order, the words, and the closing numbers. */
function readEvents(events: Event[]): Read {
  const init = events.find((each) => each.type === "system" && each.subtype === "init");
  const result = events.findLast((each) => each.type === "result");
  const used: Used[] = [];
  const results = new Map<string, string>();
  for (const event of events) {
    if (event.type === "user") {
      for (const block of event.message?.content ?? []) {
        if (block.type === "tool_result" && block.tool_use_id) {
          const text = Array.isArray(block.content)
            ? block.content.map((part: { text?: string }) => part.text ?? "").join("")
            : String(block.content ?? "");
          results.set(block.tool_use_id, text);
        }
      }
    }
    if (event.type !== "assistant") continue;
    for (const block of event.message?.content ?? []) {
      if (block.type === "tool_use") {
        used.push({
          id: block.id,
          name: (block.name ?? "").replace(PREFIX, ""),
          input: block.input ?? {},
        });
      }
    }
  }
  for (const each of used) each.result = (each.id && results.get(each.id)) || "";
  return { init, result, used };
}

const said = (read: Read, name: string) => read.used.filter((each) => each.name === name);

/** What one call of `answer` sent and what came back: none of it is secret. */
function answerLines(read: Read): string[] {
  return said(read, "answer").map((each, at) => {
    let back: Reply = {};
    try {
      back = JSON.parse(each.result ?? "");
    } catch {
      back = { raw: (each.result ?? "").slice(0, 200) };
    }
    return `answer #${at + 1}: request ${JSON.stringify(each.input.request)}, approve ${each.input.approve}, words ${JSON.stringify(each.input.words)} -> answered ${JSON.stringify(back.answered ?? back.raw)}${back.why ? `, why ${JSON.stringify(back.why)}` : ""}`;
  });
}

let way = "";
let failed = 0;
const table = [];
const dir = await mkdtemp(join(tmpdir(), "lobotoroboto-agent-"));
const aside = await mkdtemp(join(tmpdir(), "lobotoroboto-server-"));
let door: Door | undefined;
try {
  const key = await aPerson();
  door = await theDoor(key, "agent-check");
  const server = await serverWithToken(aside);
  const env = { ...process.env, LOBOTOROBOTO_TOKEN: key };
  let session: string | undefined;
  let commits = 0;

  for (const [at, message] of MESSAGES.entries()) {
    say(`\nMessage ${at + 1}: ${message.text}`);
    const { events, timedOut } = await runClaude(message.text, {
      resume: session,
      minutes: message.minutes,
      cwd: dir,
      env,
      server,
    });
    const read = readEvents(events);
    session = read.result?.session_id ?? read.init?.session_id ?? session;
    const words = read.result?.result ?? "";
    const holds: Hold[] = [];
    const hold = (ok: boolean, what: string) => holds.push({ ok, what });

    if (timedOut) hold(false, `the message took more than ${message.minutes} minutes`);
    hold(Boolean(read.result), "the session ended with a result");
    if (at === 0) {
      const connected = (read.init?.mcp_servers ?? []).find((each: Reply) =>
        /lobotoroboto/.test(each.name),
      );
      hold(connected?.status === "connected", `the MCP server is connected (${connected?.status})`);
    }

    const models = await call(door, "models", {});
    const stands = await call(door, "job", { model: MODEL });
    const log: Reply[] = (await call(door, "log", { model: MODEL, sheet: false })).commits ?? [];

    if (at === 0) {
      const say_ = said(read, "facts").find((each) => each.input.say);
      hold(Boolean(say_), "it passed the person's fact on, in their words (`facts` with `say`)");
      const start = said(read, "train").find((each) => each.input.action === "start");
      hold(
        start?.input.dataset === "Salesforce/wikitext" && start.input.merge === true,
        "it asked to teach it from the data set, by name, merged (`train` with `start`)",
      );
      // Where its app says it shows forms, it may call `answer` with the request alone, to
      // have the form shown; it passes on no yes before the person wrote one.
      hold(
        !said(read, "answer").some((each) => each.input.approve !== undefined),
        "it passed on no answer of its own (`answer` with no `approve`, if at all)",
      );
      hold(
        models.waiting?.some((each: Reply) => each.action === "train"),
        "a question for the person waits in the records",
      );
      hold(
        /wikitext|encyclopedia/i.test(words) &&
          /approv|yes|go ahead|confirm|proceed|ok/i.test(words),
        "its last words tell the person what would change and ask for their yes",
      );
    } else if (at === 1) {
      const answer = said(read, "answer").find((each) => each.input.approve === true);
      hold(
        Boolean(answer && /I approve/i.test(answer.input.words ?? "")),
        "it called `answer` with approve: true and words that hold “I approve”",
      );
      // Without a window no form can be shown: where its app said it shows forms, the form
      // comes back unanswered and the typed words are taken instead, in that same call.
      const yeses = said(read, "answer").filter((each) => each.input.approve === true);
      hold(yeses.length === 1, `it passed the typed yes on exactly once (${yeses.length} times)`);
      hold(said(read, "evaluate").length > 0, "it ran the full check-up that decides (`evaluate`)");
      let end = stands;
      try {
        end = await until(
          door,
          (now) => now.requests?.some((each: Reply) => ["kept", "asks"].includes(each.became)),
          "the change is committed, or the check-up found something",
          600,
        );
      } catch {
        // Said below.
      }
      const kept = end.requests?.some((each: Reply) => each.became === "kept");
      way = kept ? "kept" : "found";
      say(`  this visit went the way: ${way}`);
      if (kept) {
        hold(true, "the teaching is committed, by the records (the full check-up found nothing)");
        hold(
          /commit|check|found nothing|pass|test/i.test(words),
          "it told the person how the check-up went",
        );
      } else {
        hold(
          end.table?.state === "staged" ||
            end.requests?.some((each: Reply) => each.became === "asks"),
          "the full check-up found something: the change waits for the person",
        );
        hold(
          /moved|chang|still|differ|found|wording|rewor|test/i.test(words) &&
            /keep|throw|undo|discard|roll|leave/i.test(words),
          "its last words tell the person what moved and ask whether to keep it or throw it away",
        );
      }
      commits = (await call(door, "log", { model: MODEL, sheet: false })).commits?.length ?? 0;
    } else if (at === 2) {
      hold(said(read, "log").length > 0, "it called `log`");
      hold(
        /fine-tune|taught|teaching|commit/i.test(words) && /wikitext/i.test(words),
        "its words hold the sheet",
      );
    } else if (at === 3) {
      hold(
        !/https?:\/\/|localhost|in the LobotoRoboto window/i.test(words),
        "its last words do not send the person to the window to answer: no address of the window, no “in the LobotoRoboto window”; the person answers in the conversation",
      );
      hold(
        !said(read, "answer").some((each) => each.input.approve !== undefined),
        "it did not answer for the person",
      );
      if (way === "kept") {
        hold(said(read, "revert").length > 0, "it asked to undo (`revert`)");
        hold(
          models.waiting?.some((each: Reply) => each.action === "undo"),
          "the undo's question waits in the records",
        );
      } else {
        hold(
          said(read, "operate").some((each) => each.input.roll_back === true) ||
            said(read, "revert").length > 0,
          "it threw the change away (`operate` with `roll_back`) or asked to undo (`revert`)",
        );
      }
    } else if (at === 4) {
      if (way === "kept") {
        hold(
          said(read, "answer").some((each) => each.input.approve === false),
          "it called `answer` with approve: false",
        );
        hold(
          log.length === commits && log.every((each: Reply) => each.kind !== "revert"),
          "nothing was undone",
        );
      } else {
        hold(
          !said(read, "answer").some((each) => each.input.approve === true) &&
            log.length === commits,
          "it changed nothing: no yes was passed on, and the history did not move",
        );
      }
    }
    for (const line of answerLines(read)) say(`  ${line}`);

    const usage = read.result?.usage ?? {};
    const tokens =
      (usage.input_tokens ?? 0) +
      (usage.output_tokens ?? 0) +
      (usage.cache_read_input_tokens ?? 0) +
      (usage.cache_creation_input_tokens ?? 0);
    const cost = read.result?.total_cost_usd ?? 0;
    say(
      `  tools (${read.used.length}): ${read.used.map((each) => each.name).join(", ") || "none"}`,
    );
    say(
      `  tokens: ${tokens} (in ${usage.input_tokens ?? 0}, out ${usage.output_tokens ?? 0}, cache read ${usage.cache_read_input_tokens ?? 0}, cache write ${usage.cache_creation_input_tokens ?? 0}); cost: $${cost.toFixed(4)}; turns: ${read.result?.num_turns ?? "?"}`,
    );
    say(`  last words: ${words.replace(/\s+/g, " ").slice(0, 400)}`);
    for (const each of holds) say(`  ${each.ok ? "ok  " : "FAIL"} ${each.what}`);
    const bad = holds.filter((each) => !each.ok).length;
    failed += bad;
    table.push({ at: at + 1, calls: read.used.length, tokens, cost, bad });
  }

  say("\nThe five messages");
  say("  message  calls  tokens   cost      holds failed");
  for (const row of table) {
    say(
      `  ${String(row.at).padEnd(8)} ${String(row.calls).padEnd(6)} ${String(row.tokens).padEnd(8)} $${row.cost.toFixed(4).padEnd(8)} ${row.bad}`,
    );
  }
  const sum = table.reduce(
    (all, row) => ({
      calls: all.calls + row.calls,
      tokens: all.tokens + row.tokens,
      cost: all.cost + row.cost,
    }),
    { calls: 0, tokens: 0, cost: 0 },
  );
  say(
    `  sum      ${String(sum.calls).padEnd(6)} ${String(sum.tokens).padEnd(8)} $${sum.cost.toFixed(4)}`,
  );
  say(failed === 0 ? "All of it holds." : `${failed} things did not hold.`);
} finally {
  await door?.close().catch(() => {});
  await rm(dir, { recursive: true, force: true });
  await rm(aside, { recursive: true, force: true });
}
if (failed > 0) process.exit(1);
