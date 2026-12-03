import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import { Providers } from "./providers";

// The window is set in two faces, Vercel's own, each with one role (docs/design.md, "The
// window"): Geist Sans for every word, Geist Mono for what a machine names or compares. Their
// files are in the package and ship with the app, so neither a build nor a browser asks
// anybody else for them.
const faces = [GeistSans, GeistMono];

// A tab's name is said by the window itself, because it changes with what waits for the
// person (components/shell.tsx). So none is given here: two would stand in each other's
// way.
// Where the site stands, so that a shared link's picture (app/opengraph-image.png) is named
// by its whole address.
export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "https://lobotoroboto.com"),
  description:
    "Work on AI models like a repo: your team fine-tunes a model's weights the way it works on code, and every change is tested, approved and revertible, with a record anyone can audit.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={faces.map((face) => face.variable).join(" ")}>
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
