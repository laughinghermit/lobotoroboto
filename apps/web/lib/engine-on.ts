// Where the engine runs: on the computer the app runs on, or as a job on a GPU in each
// person's own Hugging Face account.
//
// The app in the cloud is told `NEXT_PUBLIC_ENGINE_ON=huggingface`. The window may know
// it too: it decides what a person is told at sign-in, and nothing that is kept from
// anyone. The records are told the same with `ENGINE_ON` (packages/convex/convex/auth.ts):
// they ask Hugging Face for what the engine takes there.

/**
 * Whether the engine is a job in a person's own Hugging Face account: where it is told so, and
 * always in the hosted copy, which has no engine of its own (Vercel tells every build there
 * which environment it is, `NEXT_PUBLIC_VERCEL_ENV`).
 */
export function engineIsAJob(): boolean {
  return (
    process.env.NEXT_PUBLIC_ENGINE_ON === "huggingface" ||
    process.env.NEXT_PUBLIC_VERCEL_ENV === "production"
  );
}
