import type { Id } from "@lobotoroboto/convex/dataModel";
import { RepoBranches } from "@/components/models";

/** A model's branches. */
export default async function BranchesPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <RepoBranches model={id as Id<"models">} />;
}
