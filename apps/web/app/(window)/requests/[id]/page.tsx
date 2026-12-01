"use client";

// A request's own address, which the doctor's tools hand to a person's agent. It leads to
// where the request is asked: a request about a model is told on that model's history;
// any other, on Home.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { useParams, useRouter } from "next/navigation";
import { useEffect } from "react";
import { NAME } from "@/components/lockup";
import { SignedIn, Waiting } from "@/components/shell";
import { useQuery } from "@/lib/live";

export default function RequestPage() {
  const { id } = useParams<{ id: string }>();
  return (
    <SignedIn>
      <Led id={id as Id<"requests">} />
    </SignedIn>
  );
}

function Led({ id }: { id: Id<"requests"> }) {
  const asked = useQuery(api.requests.one, { request: id });
  const router = useRouter();
  const model = asked?.model;
  useEffect(() => {
    if (model === undefined) return;
    router.replace(model ? `/models/${model}` : "/");
  }, [model, router]);
  return (
    <>
      <title>{NAME}</title>
      <Waiting />
    </>
  );
}
