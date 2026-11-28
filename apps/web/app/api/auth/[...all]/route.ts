// Better Auth's own addresses for signing in. They are served by Convex, where Better Auth
// runs, and passed through here so that the browser stays on one address.

import { auth } from "@/lib/server/auth";

export function GET(request: Request): Promise<Response> {
  return auth().handler.GET(request);
}

export function POST(request: Request): Promise<Response> {
  return auth().handler.POST(request);
}
