import type { Id } from "@lobotoroboto/convex/dataModel";
import { RepoCommits } from "@/components/models";

/** A model's commits: the first tab of its page. */
export default async function ModelPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <RepoCommits model={id as Id<"models">} />;
}
