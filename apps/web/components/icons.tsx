// The window's few icons, drawn here. A few shapes need no library.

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
