import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Convex's functions run in a runtime of their own, closer to a browser's than to
    // Node's. Their tests run in the nearest thing to it.
    environment: "edge-runtime",
    server: { deps: { inline: ["convex-test"] } },
  },
});
