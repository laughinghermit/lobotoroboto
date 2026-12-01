import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

// The window's live questions all go through lib/live.ts, so that once the account is being
// deleted they are let go at the first refusal, and not asked again one by one.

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

  it("are stopped once the records say the account is being deleted, and the window signs out", () => {
    // The yes is the person's pick in the form their agent's app shows (2026-11-30): the
    // window learns of it by the first refusal, and stops asking at once.
    const caught = readFileSync(join(ROOT, "components", "caught.tsx"), "utf8");
    expect(caught).toContain("if (this.state.said === BEING_DELETED) {");
    expect(caught.indexOf("stopAsking();")).toBeLessThan(caught.indexOf("authClient.signOut()"));
  });
});
