// The lines of the engine's answer, as they come: every call is answered with a stream of
// lines, the last of which is the answer (engine/.../server.py).

/** Each line of an answer that says something, as it arrives. */
export async function* linesOf(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let kept = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    kept += decoder.decode(value, { stream: true });
    let end = kept.indexOf("\n");
    while (end >= 0) {
      const line = kept.slice(0, end).trim();
      kept = kept.slice(end + 1);
      if (line) yield line;
      end = kept.indexOf("\n");
    }
  }
  if (kept.trim()) yield kept.trim();
}
