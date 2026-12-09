"use client";

import { Head, InText, Page } from "@/components/page";
import { Shell, Title } from "@/components/shell";
import { Empty, EmptyDescription, EmptyHeader } from "@/components/ui/empty";

/** An address that leads nowhere: under the window's own shell, a page's own heading over
 * shadcn's empty state, with the way home. */
export default function NotFound() {
  return (
    <Shell>
      <Title where="Not found" />
      <Page>
        <Head title="Nothing is here" />
        <Empty className="flex-none rounded-xl border border-solid px-6 py-16">
          <EmptyHeader className="max-w-prose">
            <EmptyDescription className="text-base">
              This address leads nowhere. <InText href="/">Go home</InText>.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      </Page>
    </Shell>
  );
}
