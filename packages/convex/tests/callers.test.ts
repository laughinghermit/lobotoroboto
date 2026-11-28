import { describe, expect, it } from "vitest";
import { api } from "../convex/_generated/api";
import { asPerson, asServer, asStranger, PERSONS, SERVERS, world } from "./world";

describe("a function for a person", () => {
  it("answers a person who is signed in", async () => {
    const me = await asPerson(world()).query(api.people.me, {});
    expect(me).toMatchObject({ id: "ada", name: "Ada" });
    // There is no passkey to tell of: a yes is a press in the window, or the person's words.
    expect(me).not.toHaveProperty("hasPasskey");
  });

  it("refuses someone who is not signed in", async () => {
    await expect(world().query(api.people.me, {})).rejects.toThrow("Sign in first.");
  });

  it("refuses the server's side", async () => {
    await expect(asServer(world()).query(api.people.me, {})).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
  });

  it("refuses a token from anywhere else", async () => {
    await expect(asStranger(world()).query(api.people.me, {})).rejects.toThrow(
      "This is for a person, signed in to the window.",
    );
  });
});

describe("if the two issuers were ever set to the same address", () => {
  it("nobody passes for the server's side", async () => {
    const deployment = world();
    process.env.SERVER_ISSUER = PERSONS;
    const { theServer } = await import("../convex/callers");
    const person = { getUserIdentity: async () => ({ issuer: PERSONS, subject: "ada" }) };
    await expect(theServer(person as never)).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
    expect(deployment).toBeDefined();
  });
});

describe("a token of the server's own issuer, under another name", () => {
  it("is refused: in the cloud every project of the same team holds such a token", async () => {
    const deployment = world();
    const another = deployment.withIdentity({
      issuer: SERVERS,
      subject: "owner:a-team:project:another:environment:production",
    });
    await expect(another.query(api.models.listFor, { person: "ada" })).rejects.toThrow(
      "This is for LobotoRoboto's own side.",
    );
    // The app's own side passes under its own name, and only while that name is set.
    expect(await asServer(deployment).query(api.models.listFor, { person: "ada" })).toEqual([]);
    Reflect.deleteProperty(process.env, "SERVER_SUBJECT");
    try {
      await expect(
        asServer(deployment).query(api.models.listFor, { person: "ada" }),
      ).rejects.toThrow("This is for LobotoRoboto's own side.");
    } finally {
      process.env.SERVER_SUBJECT = "server";
    }
  });
});
