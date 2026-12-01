import { Guide } from "@/components/guide";
import { Public } from "@/components/shell";

// Plain words, no records: readable by whoever has not signed in, as the rules are.
export default function GuidePage() {
  return (
    <Public>
      <Guide />
    </Public>
  );
}
