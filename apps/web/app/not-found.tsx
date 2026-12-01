"use client";

import Link from "next/link";
import { Bare } from "@/components/bare";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { READ_ONLY } from "@/components/status";

/** An address that leads nowhere: in the window's own frame, with the way home. */
export default function NotFound() {
  return (
    <Bare says={READ_ONLY}>
      <title>Not found · LobotoRoboto</title>
      <Page>
        <Head title="Nothing is here" />
        <p className={L.say}>
          This address leads nowhere. <Link href="/">Go to your models</Link>.
        </p>
      </Page>
    </Bare>
  );
}
