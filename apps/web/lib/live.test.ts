import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

// The window's live questions all go through lib/live.ts, so that deleting the account can
// let them go before its yes takes the records away (no refusal is asked for, one by one).

const ROOT = join(import.meta.dirname, "..");

function sources(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (["node_modules", ".next", "e2e", "scripts"].includes(name)) return [];
    if (statSync(path).isDirectory()) return sources(path);
    return /\.tsx?$/.test(name) && !name.endsWith(".test.ts") ? [path] : [];
  });
}

describe("the window's live questions", () => {
  it("never use Convex's own useQuery, which could not be stopped", () => {
    const own = join(ROOT, "lib", "live.ts");
    const found = sources(ROOT).filter((file) => {
      if (file === own) return false;
      const text = readFileSync(file, "utf8");
      return /import\s*\{[^}]*\buseQuery\b[^}]*\}\s*from\s*"convex\/react"/.test(text);
    });
    expect(found).toEqual([]);
  });

  it("are stopped before the yes to deleting the account, and asked again if it fails", () => {
    const sheets = readFileSync(join(ROOT, "components", "sheets.tsx"), "utf8");
    expect(sheets).toContain("stopAsking()");
    expect(sheets).toContain("askAgain()");
  });
});
