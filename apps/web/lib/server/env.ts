// The few values this computer's setup hands the window's server
// (scripts/setup-local.ts). Each is read when it is needed, so that a missing one is
// named.

export function need(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set. Run \`pnpm run setup:local\` first.`);
  return value;
}
