#!/usr/bin/env node
// Sets this computer up to run lobotoroboto on it. Safe to run again: it keeps what it
// made before.
//
//   pnpm run setup:local
//
// On a laptop the parts trust each other through keys kept in files that git ignores,
// where the cloud uses Vercel's own signed token (docs/design.md, "The parts, and why each lives where it does"). This script makes those keys once, writes each part the few values it needs, and
// hands Convex's local deployment its own. It prints names and never values.

import { spawnSync } from "node:child_process";
import { generateKeyPairSync, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const convexFolder = join(root, "packages", "convex");
const webFolder = join(root, "apps", "web");
const engineFolder = join(root, "engine");

const SITE = "http://localhost:3000";
// The server's side names itself with an address that can never exist on the internet.
const SERVER_ISSUER = "https://lobotoroboto.invalid/server";
const SERVER_AUDIENCE = "lobotoroboto-convex";
const ENGINE_PORT = "8787";

/** Reads a file of NAME=value lines. Values may sit in single or double quotes. */
function readEnv(path: string): Map<string, string> {
  const values = new Map<string, string>();
  if (!existsSync(path)) return values;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const match = /^([A-Z0-9_]+)=(.*)$/.exec(line.trim());
    if (!match) continue;
    const raw = match[2] ?? "";
    const quoted = /^(['"])(.*)\1$/.exec(raw);
    values.set(match[1] ?? "", quoted ? (quoted[2] ?? "") : raw);
  }
  return values;
}

/** Writes a file of NAME='value' lines that only its owner can read. */
function writeEnv(path: string, values: Map<string, string>, heading: string): void {
  const lines = [`# ${heading}`, "# Written by scripts/setup-local.ts. Git ignores this file."];
  for (const [name, value] of values) lines.push(`${name}='${value}'`);
  writeFileSync(path, `${lines.join("\n")}\n`, { mode: 0o600 });
}

function run(command: string, args: string[], cwd: string, env: Record<string, string> = {}): void {
  const done = spawnSync(command, args, {
    cwd,
    env: { ...process.env, ...env },
    stdio: ["ignore", "pipe", "pipe"],
    encoding: "utf8",
  });
  if (done.status !== 0) {
    process.stderr.write(done.stderr || done.stdout || "");
    throw new Error(`${command} ${args.join(" ")} did not finish.`);
  }
}

function say(line: string): void {
  process.stdout.write(`${line}\n`);
}

// 1. Convex's local deployment: on this computer, with no account.
const convexTmp = join(convexFolder, ".convex", "tmp");
const convexEnv = { CONVEX_AGENT_MODE: "anonymous", CONVEX_TMPDIR: convexTmp };
if (!readEnv(join(convexFolder, ".env.local")).has("CONVEX_DEPLOYMENT")) {
  mkdirSync(convexTmp, { recursive: true });
  run("pnpm", ["exec", "convex", "init"], convexFolder, convexEnv);
  say("Convex: a local deployment was made.");
} else {
  mkdirSync(convexTmp, { recursive: true });
  say("Convex: the local deployment is already there.");
}
const deployment = readEnv(join(convexFolder, ".env.local"));
const convexUrl = deployment.get("CONVEX_URL");
const convexSiteUrl = deployment.get("CONVEX_SITE_URL");
if (!convexUrl || !convexSiteUrl) {
  throw new Error("Convex did not say where its local deployment listens.");
}

// 2. The keys, made once and kept in one file at the repository's root.
const keysPath = join(root, ".env.local");
const keys = readEnv(keysPath);
const made: string[] = [];
function keep(name: string, make: () => string): string {
  if (!keys.get(name)) {
    keys.set(name, make());
    made.push(name);
  }
  return keys.get(name) ?? "";
}
const betterAuthSecret = keep("BETTER_AUTH_SECRET", () => randomBytes(32).toString("base64url"));
const engineKey = keep("ENGINE_KEY", () => randomBytes(32).toString("base64url"));
// The key the door signs the state of a form with (apps/web/lib/server/form-state.ts).
const formStateKey = keep("FORM_STATE_KEY", () => randomBytes(32).toString("base64url"));
if (!keys.get("SERVER_SIGNING_KEY") || !keys.get("SERVER_JWKS")) {
  // The key the server's side signs its tokens with. Convex is given only its public half.
  const pair = generateKeyPairSync("ec", { namedCurve: "P-256" });
  const kid = `laptop-${randomBytes(4).toString("hex")}`;
  const secret = { ...pair.privateKey.export({ format: "jwk" }), kid, alg: "ES256" };
  const open = { ...pair.publicKey.export({ format: "jwk" }), kid, alg: "ES256", use: "sig" };
  const jwks = Buffer.from(JSON.stringify({ keys: [open] })).toString("base64");
  keys.set("SERVER_SIGNING_KEY", JSON.stringify(secret));
  keys.set("SERVER_JWKS", `data:text/plain;charset=utf-8;base64,${jwks}`);
  made.push("SERVER_SIGNING_KEY", "SERVER_JWKS");
}
writeEnv(keysPath, keys, "The keys of LobotoRoboto on this computer.");
say(made.length ? `Keys: made ${made.join(", ")}.` : "Keys: all were already there.");

// 3. What the window's server needs.
const web = readEnv(join(webFolder, ".env.local"));
web.set("NEXT_PUBLIC_CONVEX_URL", convexUrl);
web.set("NEXT_PUBLIC_CONVEX_SITE_URL", convexSiteUrl);
web.set("NEXT_PUBLIC_SITE_URL", SITE);
web.set("SERVER_ISSUER", SERVER_ISSUER);
web.set("SERVER_AUDIENCE", SERVER_AUDIENCE);
web.set("SERVER_SIGNING_KEY", keys.get("SERVER_SIGNING_KEY") ?? "");
web.set("ENGINE_URL", `http://127.0.0.1:${ENGINE_PORT}`);
web.set("ENGINE_KEY", engineKey);
web.set("FORM_STATE_KEY", formStateKey);
// The jobs' own state, kept out of the build's folder, which a new build empties. The
// jobs' library puts it into that folder unless it is told both things: that it runs on
// this computer, and where.
web.set("WORKFLOW_TARGET_WORLD", "local");
web.set("WORKFLOW_LOCAL_DATA_DIR", join(webFolder, ".workflow-data"));
writeEnv(join(webFolder, ".env.local"), web, "What the window's server needs on this computer.");
say("The window: apps/web/.env.local is written.");

// 4. What the engine needs: where its files live, and the key a caller has to show.
const data = join(process.env.XDG_DATA_HOME || join(homedir(), ".local", "share"), "lobotoroboto");
const store = join(data, "store");
mkdirSync(store, { recursive: true });
const engine = new Map([
  ["LOBOTOROBOTO_STORE", pathToFileURL(store).href],
  ["LOBOTOROBOTO_ENGINE_KEY", engineKey],
  ["LOBOTOROBOTO_ENGINE_PORT", ENGINE_PORT],
]);
writeEnv(join(engineFolder, ".env.local"), engine, "What the engine needs on this computer.");
say("The engine: engine/.env.local is written.");

// 5. What Convex's local deployment needs. The values pass through a file that is removed
//    again at once, so that none of them appears on a command line.
const forConvex = new Map<string, string>([
  ["SITE_URL", SITE],
  ["BETTER_AUTH_SECRET", betterAuthSecret],
  ["SERVER_ISSUER", SERVER_ISSUER],
  ["SERVER_AUDIENCE", SERVER_AUDIENCE],
  // The name the app's own side signs its tokens with (apps/web/lib/server/as-server.ts).
  ["SERVER_SUBJECT", "server"],
  ["SERVER_ALGORITHM", "ES256"],
  ["SERVER_JWKS", keys.get("SERVER_JWKS") ?? ""],
]);
const handover = join(convexFolder, ".env.handover");
try {
  writeEnv(handover, forConvex, "Handed to Convex's local deployment, then removed.");
  run(
    "pnpm",
    ["exec", "convex", "env", "set", "--from-file", handover, "--force"],
    convexFolder,
    convexEnv,
  );
} finally {
  rmSync(handover, { force: true });
}
say(`Convex: ${[...forConvex.keys()].join(", ")} are set.`);

// 6. Sign-in with Hugging Face: the two values of the owner's OAuth app, if they are there.
//    This script never reads them: it only names the file to Convex's own command.
const secrets = join(root, ".env.secrets");
if (existsSync(secrets)) {
  run(
    "pnpm",
    ["exec", "convex", "env", "set", "--from-file", secrets, "--force"],
    convexFolder,
    convexEnv,
  );
  say("Sign-in with Hugging Face: its two values are set in Convex.");
} else {
  say(
    "Sign-in with Hugging Face: not set up yet. Run `pnpm run ask:hf` in a terminal of your own.",
  );
}
