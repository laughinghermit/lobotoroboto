import type { Metadata } from "next";
import localFont from "next/font/local";
import { ThemeProvider } from "next-themes";
import type { ReactNode } from "react";
import "./globals.css";
import { cn } from "@/lib/utils";
import { Providers } from "./providers";

// The window is set in two faces, Vercel's own, each with one role (docs/spec.md, "The
// window"): Geist Sans for every word, Geist Mono for what a machine names or compares. Their
// files are in the package `geist` and ship with the app, so neither a build nor a browser asks
// anybody else for them. Each is given under the variable shadcn's stylesheet reads
// (`--font-sans`, and Tailwind's `--font-mono`), with a fallback fitted to its measures, so
// nothing reflows when the face arrives.
const geistSans = localFont({
  src: "../node_modules/geist/dist/fonts/geist-sans/Geist-Variable.woff2",
  variable: "--font-sans",
  adjustFontFallback: "Arial",
  fallback: ["ui-sans-serif", "system-ui", "sans-serif"],
  weight: "100 900",
});
const geistMono = localFont({
  src: "../node_modules/geist/dist/fonts/geist-mono/GeistMono-Variable.woff2",
  variable: "--font-mono",
  adjustFontFallback: "Arial",
  fallback: ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
  weight: "100 900",
});

// A tab's name is said by the window itself, because it changes with what waits for the
// person (components/shell.tsx). So none is given here: two would stand in each other's
// way.
// Where the site stands, so that a shared link's picture (app/opengraph-image.png) is named
// by its whole address.
export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "https://lobotoroboto.com"),
  description:
    "The repository for your AI model's weights: every change tested, approved and on the record. Think GitHub, but for your AI model.",
};

// Dark follows the computer's setting, with no switch (docs/design.md, "Light and dark").
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html
      lang="en"
      className={cn(geistSans.variable, geistMono.variable, "font-sans")}
      suppressHydrationWarning
    >
      <body>
        <ThemeProvider
          attribute="class"
          defaultTheme="system"
          enableSystem
          disableTransitionOnChange
        >
          <Providers>{children}</Providers>
        </ThemeProvider>
      </body>
    </html>
  );
}
