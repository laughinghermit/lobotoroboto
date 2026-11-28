#!/usr/bin/env node
// Asks for the two values of a Hugging Face OAuth app and keeps them in `.env.secrets`,
// a file that git ignores. Run it in your own terminal, not through an agent:
//
//   pnpm run ask:hf
//
// The app is made at https://huggingface.co/settings/applications/new with
//   "Public app (no client secret)" unticked: the form ticks it by itself, and a public
//                 app has no secret to give
//   homepage URL  http://localhost:3000
//   redirect URI  http://localhost:3000/api/auth/callback/huggingface
//   scopes        openid, profile
// Hugging Face shows the secret once, in a box with "Copy": run this before closing it.
// The secret is not shown while you paste it, and nothing is printed back.

import { writeFile } from "node:fs/promises";
import { stdin, stdout } from "node:process";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";

const target = fileURLToPath(new URL("../.env.secrets", import.meta.url));

/** Asks a question and shows what is typed. */
async function ask(question: string): Promise<string> {
  const lines = createInterface({ input: stdin, output: stdout });
  try {
    return (await lines.question(question)).trim();
  } finally {
    lines.close();
  }
}

/** Asks a question and shows nothing of what is typed or pasted. */
function askHidden(question: string): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    if (!stdin.isTTY) {
      reject(new Error("Run this in a terminal of your own, so the secret can be typed unseen."));
      return;
    }
    stdout.write(question);
    let typed = "";
    stdin.setRawMode(true);
    stdin.resume();
    stdin.setEncoding("utf8");
    const done = (error?: Error): void => {
      stdin.setRawMode(false);
      stdin.pause();
      stdin.off("data", onData);
      stdout.write("\n");
      if (error) reject(error);
      else resolve(typed.trim());
    };
    const onData = (chunk: string) => {
      for (const char of chunk) {
        if (char === "\r" || char === "\n") return done();
        if (char === "\u0003") return done(new Error("Stopped. Nothing was written."));
        if (char === "\u007f" || char === "\b") typed = typed.slice(0, -1);
        else typed += char;
      }
    };
    stdin.on("data", onData);
  });
}

function refuse(value: string, name: string): void {
  if (!value) throw new Error(`The ${name} is empty. Nothing was written.`);
  if (/\s/.test(value)) throw new Error(`The ${name} has a space in it. Nothing was written.`);
}

try {
  const id = await ask("Client ID of the Hugging Face app: ");
  refuse(id, "client ID");
  const secret = await askHidden("Its secret (not shown as you paste): ");
  refuse(secret, "secret");
  await writeFile(target, `HF_CLIENT_ID=${id}\nHF_CLIENT_SECRET=${secret}\n`, { mode: 0o600 });
  stdout.write("Kept in .env.secrets, which git ignores. Nothing else to do here.\n");
} catch (error) {
  stdout.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exitCode = 1;
}
