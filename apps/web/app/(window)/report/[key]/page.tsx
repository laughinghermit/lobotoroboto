import type { Metadata } from "next";
import { Report } from "@/components/report";
import { issuer } from "@/lib/server/countersign";

// A change report (docs/design.md, "Git for weights"): read by whoever holds its link, or by
// its owner from their window. It is no page to be found: search engines are told not to keep
// it, and no address it links to is told where it was opened from.
export const metadata: Metadata = {
  robots: { index: false, follow: false },
  referrer: "no-referrer",
};

export default async function ReportPage({ params }: { params: Promise<{ key: string }> }) {
  const { key } = await params;
  return <Report address={key} countersigns={issuer() !== null} />;
}
