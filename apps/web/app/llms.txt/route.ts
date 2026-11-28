import { llmsText } from "@/lib/llms";

// Plain text for language models, reachable without signing in.
export const dynamic = "force-static";

export function GET(): Response {
  const site = process.env.NEXT_PUBLIC_SITE_URL ?? "https://lobotoroboto.com";
  return new Response(llmsText(site, process.env.NEXT_PUBLIC_PLUGIN_SOURCE), {
    headers: { "content-type": "text/plain; charset=utf-8" },
  });
}
