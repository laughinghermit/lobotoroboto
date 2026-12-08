import { defineConfig } from "vitest/config";

export default defineConfig({
  // The window's parts import each other by `@/`, as tsconfig.json maps it (the shadcn parts
  // in components/ui among them): the tests resolve it the same way.
  resolve: { tsconfigPaths: true },
});
