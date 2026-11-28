import type { Id } from "@lobotoroboto/convex/dataModel";
import { Window } from "@/components/window";

/**
 * The window, one level in from a model: what it answered to the harmful requests of one
 * check-up. Only the person reads this, and only when they open it.
 */
export default async function AnswersPage({
  params,
}: {
  params: Promise<{ id: string; checkup: string }>;
}) {
  const { id, checkup } = await params;
  return <Window model={id as Id<"models">} page="answers" checkup={checkup as Id<"checkups">} />;
}
