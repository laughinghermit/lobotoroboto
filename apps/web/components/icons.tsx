// The window's few icons, from one family (Lucide, ISC), each imported by its name so only those
// used are sent: one size (the words' own), one stroke, hidden from a reader of the page, in
// the line's own colour, and always beside a word, never instead of one. Few of them, each
// earning its place (the owner's word, 2026-12-03: "how many icons ... as easy as possible"):
// a model's three tabs, the mark inside a status pill, and the chevron of what opens.

import {
  Check as Checked,
  ChevronRight,
  CircleAlert,
  GitBranch,
  GitCommitHorizontal,
  type LucideIcon,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";

/** One drawing at the size of the words beside it, in their colour, with the one stroke. */
function Drawn({ as: Shape, className }: { as: LucideIcon; className?: string | undefined }) {
  return (
    <Shape
      className={className ? `glyph ${className}` : "glyph"}
      aria-hidden="true"
      focusable="false"
      size="1em"
      strokeWidth={STROKE}
      color="currentColor"
    />
  );
}

/** The one stroke of every icon. */
const STROKE = 2;

/** As it should be: a tick. */
export function Check({ className }: { className?: string }) {
  return <Drawn as={Checked} className={className} />;
}

/** What opens in place: it turns while it is open. */
export function Chevron({ className }: { className?: string }) {
  return <Drawn as={ChevronRight} className={className} />;
}

/** What a check found. */
export function Bang({ className }: { className?: string }) {
  return <Drawn as={CircleAlert} className={className} />;
}

/** A commit a later one reverted: an arrow that turns back on itself. */
export function Back({ className }: { className?: string }) {
  return <Drawn as={RotateCcw} className={className} />;
}

// ---------------------------------------------------------------------------------------
// A model's three tabs, each by what it stands for, beside its name.

const LUCIDE = {
  commit: GitCommitHorizontal,
  branch: GitBranch,
  audit: ShieldCheck,
} as const satisfies Record<string, LucideIcon>;

/** One icon by what it stands for, beside its word. */
export function Glyph({ of, className }: { of: keyof typeof LUCIDE; className?: string }) {
  return <Drawn as={LUCIDE[of]} className={className} />;
}
