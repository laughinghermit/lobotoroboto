// How the app's own side gets the token it shows the records: on Vercel the one Vercel
// signs for the running function, and never a stored key.

import { afterEach, describe, expect, it } from "vitest";
import { onVercel, vercelsToken } from "./as-server";

const CONTEXT = Symbol.for("@vercel/request-context");
const world = globalThis as Record<symbol, unknown>;

afterEach(() => {
  Reflect.deleteProperty(world, CONTEXT);
  Reflect.deleteProperty(process.env, "VERCEL_OIDC_TOKEN");
  Reflect.deleteProperty(process.env, "VERCEL");
});

describe("the token Vercel signs for a function", () => {
  it("is read from the request Vercel keeps for the function that runs", () => {
    world[CONTEXT] = { get: () => ({ headers: { "x-vercel-oidc-token": "of-this-request" } }) };
    process.env.VERCEL_OIDC_TOKEN = "of-the-build";
    expect(vercelsToken()).toBe("of-this-request");
  });

  it("is the one Vercel sets for a build where there is no request", () => {
    process.env.VERCEL_OIDC_TOKEN = "of-the-build";
    expect(vercelsToken()).toBe("of-the-build");
    world[CONTEXT] = { get: () => undefined };
    expect(vercelsToken()).toBe("of-the-build");
  });

  it("is missed in words, and nothing is made up in its place", () => {
    expect(() => vercelsToken()).toThrow("Vercel gave this function no token of its own.");
  });

  it("is used on Vercel only", () => {
    expect(onVercel()).toBe(false);
    process.env.VERCEL = "1";
    expect(onVercel()).toBe(true);
  });
});
