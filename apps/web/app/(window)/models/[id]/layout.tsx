import type { Id } from "@lobotoroboto/convex/dataModel";
import type { ReactNode } from "react";
import { Repo } from "@/components/models";

/** A model's page: its header and its tabs stay while the tab beneath changes. */
export default async function ModelLayout({
  params,
  children,
}: {
  params: Promise<{ id: string }>;
  children: ReactNode;
}) {
  const { id } = await params;
  return <Repo model={id as Id<"models">}>{children}</Repo>;
}
