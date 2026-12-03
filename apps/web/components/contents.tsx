"use client";

// The rules of use's contents: "On this page", the sections as links, with the one being read
// marked (the design system: NN/g on tables of contents). It stays in view beside the text and
// opens nothing; the mark follows the reading, never the other way round.

import { useEffect, useState } from "react";
import { Goes } from "@/components/goes";
import * as L from "@/components/looks";

export function Contents({ parts }: { parts: { id: string; heading: string }[] }) {
  const [current, setCurrent] = useState(parts[0]?.id ?? "");
  useEffect(() => {
    const seen = new Map<string, boolean>();
    const watch = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) seen.set(entry.target.id, entry.isIntersecting);
        const first = parts.find((part) => seen.get(part.id));
        if (first) setCurrent(first.id);
      },
      // The band under the bar where a section is being read.
      { rootMargin: "-15% 0px -60% 0px" },
    );
    for (const part of parts) {
      const section = document.getElementById(part.id);
      if (section) watch.observe(section);
    }
    return () => watch.disconnect();
  }, [parts]);
  return (
    <nav aria-labelledby="on-this-page" className={L.rulesContents}>
      <p id="on-this-page" className={L.rulesContentsTitle}>
        On this page
      </p>
      <ol className={L.rulesContentsList}>
        {parts.map((part) => (
          <li key={part.id}>
            <Goes
              href={`#${part.id}`}
              className={L.rulesContentsLink}
              current={part.id === current ? "location" : undefined}
            >
              {part.heading}
            </Goes>
          </li>
        ))}
      </ol>
    </nav>
  );
}
