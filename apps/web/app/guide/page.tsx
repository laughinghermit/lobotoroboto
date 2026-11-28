import type { Metadata } from "next";
import { GuideInPlace } from "@/components/window";

// Plain words, no records: readable by whoever has not signed in, as the rules are.
export const metadata: Metadata = { title: "Guide · LobotoRoboto" };

export default function GuidePage() {
  return <GuideInPlace />;
}
