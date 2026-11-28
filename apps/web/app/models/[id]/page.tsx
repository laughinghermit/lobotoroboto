import type { Id } from "@lobotoroboto/convex/dataModel";
import { Window } from "@/components/window";

/** The window, on one model. */
export default async function ModelPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <Window model={id as Id<"models">} />;
}
