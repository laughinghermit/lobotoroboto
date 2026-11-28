import type { Metadata } from "next";
import { RulesInPlace } from "@/components/window";

// Plain words, no records: readable by whoever has not signed in. The app has no frame that
// sends anybody away (signing in is the window's own screen, components/window.tsx), so
// nothing needs letting through.
export const metadata: Metadata = { title: "Rules of use" };

export default function RulesPage() {
  return <RulesInPlace />;
}
