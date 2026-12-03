import type { ReactNode } from "react";
import { SignedIn } from "@/components/shell";

// Models: the person's models as repositories, and each model's own page.
export default function ModelsLayout({ children }: { children: ReactNode }) {
  return <SignedIn back="/models">{children}</SignedIn>;
}
