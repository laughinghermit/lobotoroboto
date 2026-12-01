import { GeistMono } from "geist/font/mono";
import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import { Providers } from "./providers";

// The window is set in one face: Geist Mono, Vercel's own, as a terminal is (docs/design.md,
// "The window"). Its file is in the package and ships with the app, so neither a build nor
// a browser asks anybody else for it.
const faces = [GeistMono];

// A tab's name is said by the window itself, because it changes with what waits for the
// person (components/window.tsx). So none is given here: two would stand in each other's
// way.
// Where the site stands, so that a shared link's picture (app/opengraph-image.png) is named
// by its whole address.
export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "https://lobotoroboto.com"),
  description:
    "Change control for AI models: your agent changes the model, LobotoRoboto proves the change is safe.",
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
