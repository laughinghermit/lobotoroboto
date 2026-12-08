"use client";

// The rules of use's contents: "On this page", the sections as links, with the one being read
// marked (NN/g on tables of contents). It stays in view beside the text and opens nothing; the
// mark follows the reading, never the other way round. shadcn has no table of contents, so it
// is a list of Buttons drawn as links, which the UI SDK's bridge can follow (lib/bridge.ts).

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";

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
      // The band of the window where a section is being read.
      { rootMargin: "-15% 0px -60% 0px" },
    );
    for (const part of parts) {
      const section = document.getElementById(part.id);
      if (section) watch.observe(section);
    }
    return () => watch.disconnect();
  }, [parts]);
  return (
    <nav aria-labelledby="on-this-page" className="flex flex-col gap-2">
      <p id="on-this-page" className="text-sm font-medium">
        On this page
      </p>
      <ol className="flex flex-col border-l">
        {parts.map((part) => (
          <li key={part.id}>
            <Button
              variant="ghost"
              size="sm"
              className="-ml-px h-auto w-full justify-start rounded-none border-0 border-l border-transparent py-1.5 text-left font-normal whitespace-normal text-muted-foreground aria-[current=location]:border-foreground aria-[current=location]:text-foreground"
              aria-current={part.id === current ? "location" : undefined}
              render={<a href={`#${part.id}`} />}
            >
              {part.heading}
            </Button>
          </li>
        ))}
      </ol>
    </nav>
  );
}
