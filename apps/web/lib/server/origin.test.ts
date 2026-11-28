import { afterEach, describe, expect, it, vi } from "vitest";
import { fromElsewhere } from "./origin";

const asked = (origin?: string) =>
  new Request("http://localhost:3000/api/wake", {
    method: "POST",
    headers: origin === undefined ? {} : { origin },
  });

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("a request that acts for the signed-in person", () => {
  it("is let through from the window itself, at the address asked or the one it is known by", () => {
    expect(fromElsewhere(asked("http://localhost:3000"))).toBeNull();
    vi.stubEnv("NEXT_PUBLIC_SITE_URL", "https://lobotoroboto.example/");
    expect(fromElsewhere(asked("https://lobotoroboto.example"))).toBeNull();
  });

  it("is let through where no page made it: it names no site", () => {
    expect(fromElsewhere(asked())).toBeNull();
  });

  it("is refused where another site made it, or one that will not say", () => {
    for (const origin of [
      "https://elsewhere.example",
      "http://localhost:3001",
      "https://localhost:3000",
      "null",
    ]) {
      expect(fromElsewhere(asked(origin))?.status, origin).toBe(403);
    }
  });
});
