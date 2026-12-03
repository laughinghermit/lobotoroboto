import type { Id } from "@lobotoroboto/convex/dataModel";
import { RepoCommits } from "@/components/models";

/** One commit of a model, by its address: the commits, with that one open. */
export default async function CommitPage({
  params,
}: {
  params: Promise<{ id: string; hash: string }>;
}) {
  const { id, hash } = await params;
  return <RepoCommits model={id as Id<"models">} open={hash.toLowerCase()} />;
}
