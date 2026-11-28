// Where the engine runs: on the computer the app runs on, or as a job on a GPU in each
// person's own Hugging Face account.
//
// The app in the cloud is told `NEXT_PUBLIC_ENGINE_ON=huggingface`. The window may know
// it too: it decides what a person is told at sign-in, and nothing that is kept from
// anyone. The records are told the same with `ENGINE_ON` (packages/convex/convex/auth.ts):
// they ask Hugging Face for what the engine takes there.

/** Whether the engine is a job in a person's own Hugging Face account. */
export function engineIsAJob(): boolean {
  return process.env.NEXT_PUBLIC_ENGINE_ON === "huggingface";
}
