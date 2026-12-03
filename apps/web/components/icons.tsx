// The window's few icons, drawn here. A few shapes need no library.

import {
  Brain,
  Clock,
  Cpu,
  Database,
  GitBranch,
  GitCommitHorizontal,
  GitMerge,
  HardDrive,
  type LucideIcon,
  Scale,
  ShieldCheck,
  Tag,
  Undo2,
} from "lucide-react";
import type { ReactNode } from "react";

function Icon({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <svg className={className ? `i ${className}` : "i"} viewBox="0 0 24 24" aria-hidden="true">
      {children}
    </svg>
  );
}

export function Check({ className }: { className?: string }) {
  return (
    <Icon className={className}>
      <path d="M5 12.5l4.5 4.5L19 7.5" />
    </Icon>
  );
}

export function Chevron({ className }: { className?: string }) {
  return (
    <Icon className={className}>
      <path d="M9 5l7 7-7 7" />
    </Icon>
  );
}

/** What a check found: a stroke and a point, as "!" (the face has no mark of its own for it). */
export function Bang({ className }: { className?: string }) {
  return (
    <Icon className={className}>
      <path d="M12 5v8.5M12 18.5v.01" />
    </Icon>
  );
}

/** That a commit can be reverted: an arrow that turns back on itself (the face has no ↺). */
export function Back({ className }: { className?: string }) {
  return (
    <Icon className={className}>
      <path d="M5 12a7 7 0 1 0 2.05-4.95L5 9" />
      <path d="M5 5v4h4" />
    </Icon>
  );
}

// ---------------------------------------------------------------------------------------
// Icons beside labels, from one family (Lucide, ISC), each imported by its name so only those
// used are sent. Always beside a word, never instead of one: hidden from a reader of the
// page, in the line's own colour, sized on the unit.

const LUCIDE = {
  commit: GitCommitHorizontal,
  branch: GitBranch,
  tag: Tag,
  merge: GitMerge,
  revert: Undo2,
  audit: ShieldCheck,
  time: Clock,
  data: Database,
  gpu: Cpu,
  kind: Brain,
  size: HardDrive,
  license: Scale,
} as const satisfies Record<string, LucideIcon>;

/** One icon by what it stands for, beside its word. */
export function Glyph({ of, className }: { of: keyof typeof LUCIDE; className?: string }) {
  const Drawn = LUCIDE[of];
  return (
    <Drawn
      className={className ? `glyph ${className}` : "glyph"}
      aria-hidden="true"
      focusable="false"
      size="1em"
      strokeWidth={1.75}
      color="currentColor"
    />
  );
}
