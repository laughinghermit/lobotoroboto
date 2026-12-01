import type { ReactNode } from "react";
import { ModelsList } from "@/components/models";
import { SignedIn } from "@/components/shell";

// Models: the list of the person's models and branches, which stays while a model is picked,
// and the picked one's history beneath it, on the same page.
export default function ModelsLayout({ children }: { children: ReactNode }) {
  return (
    <SignedIn back="/models">
      <ModelsList>{children}</ModelsList>
    </SignedIn>
  );
}
