"use client";

// A request's own address, which the doctor's tools hand to a person's agent. It leads to
// where the request is asked: a request about a model is a sheet at the top of that
// model's page. Facts are asked about where they are kept, in the window.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { Authenticated, Unauthenticated } from "convex/react";
import { useParams, useRouter } from "next/navigation";
import { useEffect } from "react";
import { Agreed } from "@/components/agree";
import { SignIn } from "@/components/first";
import * as L from "@/components/looks";
import { useQuery } from "@/lib/live";

export default function RequestPage() {
  const { id } = useParams<{ id: string }>();
  return (
    <>
      <Unauthenticated>
        <SignIn />
      </Unauthenticated>
      <Authenticated>
        <Agreed>
          <Led id={id as Id<"requests">} />
        </Agreed>
      </Authenticated>
    </>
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
    <main className={L.loneWhole} aria-busy="true">
      <title>LobotoRoboto</title>
      <div className={L.word}>LobotoRoboto</div>
    </main>
  );
}
