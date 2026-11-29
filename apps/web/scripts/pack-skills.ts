// Packs the skills that the door serves (the MCP Skills extension), from the repository's
// own `skills/` folder.
//
// The folder is the one copy of the skills: what is on GitHub, and what a person copies by
// hand into an agent that does not load skills from an MCP server
// (docs/connecting-your-agent.md). The door serves exactly its bytes. This script makes
// them into a module the app carries, so that nothing outside the app has to be read when
// it runs. It runs before the app is checked, built or started; what it writes is made
// from the folder every time, and is never committed.

import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
export const SKILLS = join(here, "..", "..", "..", "skills");
const written = join(here, "..", "lib", "server", "skills.generated.ts");

/** Every file under the skills' folder, by its path from that folder, `/`-separated. */
export function skillFiles(folder = ""): Record<string, string> {
  const found: Record<string, string> = {};
  for (const entry of readdirSync(join(SKILLS, folder), { withFileTypes: true })) {
    const path = folder === "" ? entry.name : `${folder}/${entry.name}`;
    if (entry.isDirectory()) Object.assign(found, skillFiles(path));
    else if (entry.isFile()) {
      const bytes = readFileSync(join(SKILLS, path));
      const text = bytes.toString("utf8");
      // A skill here is text only: what is served is the file's own bytes, read as text.
      if (!Buffer.from(text, "utf8").equals(bytes)) throw new Error(`${path} is not UTF-8 text.`);
      found[path] = text;
    } else throw new Error(`${path} is neither a file nor a folder.`);
  }
  return found;
}

function main() {
  const files = skillFiles();
  const sorted = Object.fromEntries(Object.entries(files).sort(([a], [b]) => (a < b ? -1 : 1)));
  const module = [
    "// Made by scripts/pack-skills.ts from the repository's skills/ folder. Never",
    "// committed, and never changed by hand.",
    "",
    "/** Every file of every skill, by its path under skills/, as its text. */",
    `export const SKILL_FILES: Readonly<Record<string, string>> = ${JSON.stringify(sorted, null, 2)};`,
    "",
  ].join("\n");
  // Written only when it differs: a file that is touched makes the app build again.
  if (!existsSync(written) || readFileSync(written, "utf8") !== module) {
    writeFileSync(written, module);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
