import type { ReactNode } from "react";
import { Shell } from "@/components/shell";

// Every page of the window stands under one shell: the bar across the top, drawn once, and
// the page swapped in place under it (components/shell.tsx).
export default function WindowLayout({ children }: { children: ReactNode }) {
  return <Shell>{children}</Shell>;
}
