"use client";

import Link from "next/link";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { Shell, Title } from "@/components/shell";

/** An address that leads nowhere: under the window's own bar, with the way home. */
export default function NotFound() {
  return (
    <Shell>
      <Title where="Not found" />
      <Page reads>
        <Head title="Nothing is here" />
        <p className={L.say}>
          This address leads nowhere. <Link href="/">Go home</Link>.
        </p>
      </Page>
    </Shell>
  );
}
