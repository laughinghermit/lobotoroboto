import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { FILES, PIECES, SHA256, VERSION } from "./engine-code.generated";

const engine = join(import.meta.dirname, "..", "..", "..", "..", "engine");
const folder = mkdtempSync(join(tmpdir(), "engine-code-"));
afterAll(() => rmSync(folder, { recursive: true, force: true }));

/** Every file under a folder, by its path from that folder. */
function under(root: string, at = ""): string[] {
  return readdirSync(join(root, at), { withFileTypes: true }).flatMap((entry) => {
    const path = at ? `${at}/${entry.name}` : entry.name;
    if (entry.name === "__pycache__") return [];
    return entry.isDirectory() ? under(root, path) : [path];
  });
}

describe("the engine's code, packed for a job", () => {
  it("fits a job's settings, piece by piece", () => {
    expect(PIECES.length).toBeGreaterThan(0);
    // Linux hands a program no setting longer than 128 KB.
    for (const piece of PIECES) expect(piece.length).toBeLessThanOrEqual(100_000);
    expect(VERSION).toMatch(/^\d+\.\d+\.\d+$/);
  });

  it("is what a job unpacks: the engine's source, file for file, and nothing else", () => {
    const archive = Buffer.from(PIECES.join(""), "base64");
    // The sha256 a job checks before it unpacks anything.
    expect(createHash("sha256").update(archive).digest("hex")).toBe(SHA256);
    writeFileSync(join(folder, "engine.tgz"), archive);
    // Unpacked as the job does it, with the system's own tar.
    execFileSync("tar", ["xzf", join(folder, "engine.tgz"), "-C", folder]);
    rmSync(join(folder, "engine.tgz"));

    const unpacked = under(folder).sort();
    const source = [
      "README.md",
      "pyproject.toml",
      // Of the lockfile, what a job installs beside the image's PyTorch
      // (engine/tests/test_job_requirements.py).
      "job-requirements.txt",
      ...under(engine, "src").map((path) => path),
    ].sort();
    expect(unpacked).toEqual(source);
    expect(unpacked.length).toBe(FILES);
    for (const path of unpacked) {
      expect(readFileSync(join(folder, path)).equals(readFileSync(join(engine, path)))).toBe(true);
    }
    // No test, no kept environment, nothing of one computer.
    expect(unpacked.some((path) => /^tests\/|\.venv|__pycache__|\.env/.test(path))).toBe(false);
  });
});
