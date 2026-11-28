// Packs the engine's code, so that the app can hand it to a job on a rented GPU.
//
// A job starts from the official PyTorch image, and the app hands it the engine's code as
// it starts (docs/design.md, "The parts, and why each lives where it does"). This script makes
// that code into something the app can carry: one packed archive, written as text, in
// pieces that fit one setting of a job each, with the sha256 that the job checks before
// it unpacks anything.
//
// It runs before the app is checked, built or started. What it writes is made from the
// engine's source every time, and is never committed.

import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const here = dirname(fileURLToPath(import.meta.url));
const engine = join(here, "..", "..", "..", "engine");
const written = join(here, "..", "lib", "server", "engine-code.generated.ts");

// One setting of a job holds 128 KB at most: Linux hands a program no longer a text.
const PIECE = 100_000;
// Every file says it was written at this moment, so the same source packs to the same
// bytes: the first second of 2026.
const WRITTEN_AT = 1_767_225_600;

/** Every file under a folder of the engine, by its path from the engine's own folder. */
function under(folder: string): string[] {
  const found: string[] = [];
  for (const entry of readdirSync(join(engine, folder), { withFileTypes: true })) {
    const path = `${folder}/${entry.name}`;
    if (entry.name === "__pycache__") continue;
    if (entry.isDirectory()) found.push(...under(path));
    else if (entry.isFile()) found.push(path);
  }
  return found;
}

/** A number as an archive writes one: in base eight, filled up with zeros. */
const octal = (number: number, width: number): string =>
  `${number.toString(8).padStart(width - 1, "0")}\0`;

/** The 512 bytes that go before a file in a tar archive. */
function header(path: string, size: number): Buffer {
  const block = Buffer.alloc(512);
  if (Buffer.byteLength(path) > 100) throw new Error(`${path} is too long a path to pack.`);
  block.write(path, 0, "utf8");
  block.write(octal(0o644, 8), 100, "ascii");
  block.write(octal(0, 8), 108, "ascii");
  block.write(octal(0, 8), 116, "ascii");
  block.write(octal(size, 12), 124, "ascii");
  block.write(octal(WRITTEN_AT, 12), 136, "ascii");
  // The sum of the header's bytes is taken with its own place filled with spaces.
  block.write("        ", 148, "ascii");
  block.write("0", 156, "ascii");
  block.write("ustar\0", 257, "ascii");
  block.write("00", 263, "ascii");
  const sum = block.reduce((total, byte) => total + byte, 0);
  block.write(`${sum.toString(8).padStart(6, "0")}\0 `, 148, "ascii");
  return block;
}

/** The engine's code as one archive: what a job installs it from, and nothing else. */
export function packed() {
  // Of the lockfile only its list of what a job installs beside the image's PyTorch goes:
  // the job reads nothing else of it, and the whole lockfile is a third of the archive.
  const paths = ["README.md", "pyproject.toml", "job-requirements.txt", ...under("src")].sort();
  const parts = [];
  for (const path of paths) {
    const bytes = readFileSync(join(engine, path));
    parts.push(header(path, bytes.length), bytes);
    // A file fills whole blocks of 512 bytes.
    parts.push(Buffer.alloc((512 - (bytes.length % 512)) % 512));
  }
  // Two empty blocks end an archive.
  parts.push(Buffer.alloc(1024));
  return { archive: gzipSync(Buffer.concat(parts), { level: 9 }), paths };
}

/** What the engine's own settings say its version is. */
function version() {
  const said = readFileSync(join(engine, "pyproject.toml"), "utf8").match(
    /^version\s*=\s*"([^"]+)"/m,
  );
  if (!said) throw new Error("The engine's settings do not say its version.");
  return said[1];
}

function main() {
  const { archive, paths } = packed();
  const text = archive.toString("base64");
  const pieces = [];
  for (let at = 0; at < text.length; at += PIECE) pieces.push(text.slice(at, at + PIECE));
  const module = [
    "// Made by scripts/pack-engine.ts from the engine's source. Never committed, and",
    "// never changed by hand.",
    "",
    "/** The engine's code, packed (tar, then gzip) and written as text, in pieces. */",
    `export const PIECES: readonly string[] = ${JSON.stringify(pieces)};`,
    "",
    "/** The sha256 of the packed code, which a job checks before it unpacks anything. */",
    `export const SHA256 = "${createHash("sha256").update(archive).digest("hex")}";`,
    "",
    "/** The engine's version, as its own settings say it. */",
    `export const VERSION = "${version()}";`,
    "",
    "/** How many files are packed. */",
    `export const FILES = ${paths.length};`,
    "",
  ].join("\n");
  // Written only when it differs: a file that is touched makes the app build again.
  if (!existsSync(written) || readFileSync(written, "utf8") !== module) {
    writeFileSync(written, module);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
