import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("./auth-client", () => ({ authClient: { linkSocial: vi.fn() } }));

const { authClient } = await import("./auth-client");
const { allowPrivateModels, BACK_TO, PRIVATE_MODELS } = await import("./allow");

afterEach(() => {
  vi.mocked(authClient.linkSocial).mockReset();
});

describe("allowing LobotoRoboto to read the person's private models", () => {
  it("asks Hugging Face for that one permission more, and comes back to Settings", async () => {
    vi.mocked(authClient.linkSocial).mockResolvedValue({ data: {}, error: null } as never);
    await allowPrivateModels();
    expect(authClient.linkSocial).toHaveBeenCalledTimes(1);
    expect(vi.mocked(authClient.linkSocial).mock.calls[0]?.[0]).toEqual({
      provider: "huggingface",
      scopes: ["read-repos"],
      callbackURL: "/settings",
      errorCallbackURL: "/settings",
    });
    expect(PRIVATE_MODELS).toBe("read-repos");
    expect(BACK_TO).toBe("/settings");
  });

  it("says so in a sentence when it cannot start, and changes nothing", async () => {
    vi.mocked(authClient.linkSocial).mockResolvedValue({
      data: null,
      error: { status: 401, message: "words from outside" },
    } as never);
    await expect(allowPrivateModels()).rejects.toThrow(
      "Hugging Face could not be asked just now. Nothing was changed. Try again.",
    );
  });
});
