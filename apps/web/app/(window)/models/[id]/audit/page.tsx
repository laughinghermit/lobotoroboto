import type { Id } from "@lobotoroboto/convex/dataModel";
import { RepoAudit } from "@/components/models";

/** A model's audit: whether its record is unaltered, and the reports shared. */
export default async function AuditPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <RepoAudit model={id as Id<"models">} />;
}
