// The words for how a model is opened on Hugging Face: one sentence at the far end of its
// page's first line, after where it is from. Public, and a model whose access is not
// known, say nothing.

export type Access = "public" | "gated" | "private" | null | undefined;

/** The sentence about a model's access, or null when there is none to say. */
export function fromOf(access: Access): string | null {
  if (access === "gated") return "A gated model: opened with your own access.";
  if (access === "private") return "A private model of yours.";
  return null;
}
