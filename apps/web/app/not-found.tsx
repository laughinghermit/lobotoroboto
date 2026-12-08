"use client";

import { InText } from "@/components/page";
import { Shell, Title } from "@/components/shell";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty";

/** An address that leads nowhere: under the window's own shell, shadcn's empty state, with the way home. */
export default function NotFound() {
  return (
    <Shell>
      <Title where="Not found" />
      <Empty className="py-24">
        <EmptyHeader>
          <EmptyTitle className="text-lg">
            <h1>Nothing is here</h1>
          </EmptyTitle>
          <EmptyDescription>
            This address leads nowhere. <InText href="/">Go home</InText>.
          </EmptyDescription>
        </EmptyHeader>
      </Empty>
    </Shell>
  );
}
