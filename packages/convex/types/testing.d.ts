// Vite's way of gathering files, which the tests use. Declared here so that the tests are
// type-checked without Vite becoming a dependency of its own.
interface ImportMeta {
  glob<T = () => Promise<unknown>>(
    pattern: string,
    options?: { eager?: boolean; query?: string; import?: string },
  ): Record<string, T>;
}
