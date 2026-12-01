import { Rules } from "@/components/rules";
import { Public } from "@/components/shell";

// Plain words, no records: readable by whoever has not signed in. Whoever is signed in and
// has not agreed reads them where they agree.
export default function RulesPage() {
  return (
    <Public>
      <Rules />
    </Public>
  );
}
