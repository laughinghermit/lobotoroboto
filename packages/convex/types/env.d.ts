// What Convex's own runtime offers of Node: the deployment's variables, and nothing else.
// Declared here on purpose, in place of Node's full types, so that code which leans on
// anything else of Node's does not pass the type check.
declare const process: { env: Record<string, string | undefined> };
