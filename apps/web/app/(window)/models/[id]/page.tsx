import type { Id } from "@lobotoroboto/convex/dataModel";
import { Picked } from "@/components/models";

/** Models, with one picked by its address. */
export default async function ModelPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <Picked model={id as Id<"models">} />;
}
