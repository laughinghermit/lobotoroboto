import type { Metadata } from "next";
import type { ComponentProps } from "react";
import { SampleReport } from "@/components/report";
import sample from "@/lib/sample-report.json";

// A sample change report, opened from the landing page by anyone (the owner's word,
// 2026-12-02: "can't even see like a copy of the report. But that's something valuable"). It
// is the report's own page, fed a real record of a made-up team that `e2e/shots.ts` captured,
// so it shows exactly what a client reads, and its hash checks in the reader's browser. Like
// every report it is no page to be found.
export const metadata: Metadata = {
  title: "Sample change report · LobotoRoboto",
  robots: { index: false, follow: false },
  referrer: "no-referrer",
};

export default function SampleReportPage() {
  // JSON reads its words as plain strings; the record is the records' own, as captured.
  return <SampleReport view={sample as unknown as ComponentProps<typeof SampleReport>["view"]} />;
}
