// Runs once when the app's server starts.
//
// It wakes the jobs' own machinery, so that a job that was under way when the app stopped
// goes on by itself. Without this a job that was cut off waits for ever (tried on
// 2026-11-21, docs/design.md, "The GPU").

export async function register(): Promise<void> {
  if (process.env.NEXT_RUNTIME === "edge") return;
  const { getWorld } = await import("workflow/runtime");
  const world = await getWorld();
  await world.start?.();
}
