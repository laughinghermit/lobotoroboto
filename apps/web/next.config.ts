import type { NextConfig } from "next";
import { withWorkflow } from "workflow/next";

const config: NextConfig = {
  // This repository has its own notes for agents (AGENTS.md at its root), which already
  // say to read the documentation shipped inside each package. Next.js writes none.
  agentRules: false,
  // The two packages of this repository that the app uses are plain TypeScript.
  transpilePackages: ["@lobotoroboto/convex", "@lobotoroboto/tools"],
  // Next.js draws a badge of its own into a corner of every page while it is developed.
  // It sat on top of a button there, where a click then went to the badge.
  devIndicators: false,
  // The app does not announce what it is built with.
  poweredByHeader: false,
  // The window is never shown inside another site's page. A yes is one press, and a page
  // that framed the window could put that press under something else.
  headers: async () => [
    {
      source: "/:path*",
      headers: [
        { key: "Content-Security-Policy", value: "frame-ancestors 'none'" },
        { key: "X-Frame-Options", value: "DENY" },
      ],
    },
  ],
};

// The jobs are workflows: `withWorkflow` lets a function say "use workflow" or "use step".
export default withWorkflow(config);
