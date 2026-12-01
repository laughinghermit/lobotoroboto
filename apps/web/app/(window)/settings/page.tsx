import { Settings } from "@/components/pages";
import { SignedIn } from "@/components/shell";

/** Settings: what is the person's alone to change. */
export default function SettingsPage() {
  return (
    <SignedIn back="/settings">
      <Settings />
    </SignedIn>
  );
}
