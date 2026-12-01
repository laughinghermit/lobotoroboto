// Pictures and sound a model made, handed to the person's agent as MCP's own content (2026-11-30:
// the doctor judges what a model made by seeing it), beside the answer's text and never inside
// it: an image as `image` content, a short clip as `audio` content, each base64 with its type.
//
// A tool's answer is plain data. What it hands to be seen rides on it under a symbol, which
// JSON never writes: a door that knows of it (`contentOf`) adds each as content of its own
// after the text; any other writes the text alone, and nothing is lost but the seeing. What a
// model gave to a test that must refuse is never handed here: the tools that hand media leave
// those tests out before anything is fetched.

/** One picture or clip to be seen, with the sentence that says which it is. */
export type Media = {
  kind: "image" | "audio";
  /** Its type, such as image/jpeg or audio/wav. */
  mimeType: string;
  /** Its bytes, in base64. */
  data: string;
  /** Which output it is, in a few words: "test 3, after". */
  about: string;
};

/** The key media ride on, in a tool's answer. */
export const MEDIA: unique symbol = Symbol.for("lobotoroboto.media");

/** The most characters of one picture, of one clip, and of all the media one answer hands. */
export const MOST_PICTURE = 400_000;
export const MOST_CLIP = 700_000;
export const MOST_MEDIA = 1_500_000;

/** The media types a picture and a clip are handed as. */
export const PICTURE_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const CLIP_TYPES = ["audio/wav", "audio/x-wav", "audio/flac", "audio/mpeg", "audio/ogg"];

/**
 * The media that fit one answer, in order, each under its own cap and all under one, and the
 * sentences that name those left out, so that the agent knows what it did not see.
 */
export function fitting(media: Media[]): { kept: Media[]; leftOut: string[] } {
  const kept: Media[] = [];
  const leftOut: string[] = [];
  let total = 0;
  for (const each of media) {
    const most = each.kind === "image" ? MOST_PICTURE : MOST_CLIP;
    const types = each.kind === "image" ? PICTURE_TYPES : CLIP_TYPES;
    if (!types.includes(each.mimeType)) {
      leftOut.push(`${each.about}: a ${each.mimeType} is not handed on`);
    } else if (each.data.length > most) {
      leftOut.push(
        `${each.about}: larger than the ${most.toLocaleString("en-US")} characters one takes`,
      );
    } else if (total + each.data.length > MOST_MEDIA) {
      leftOut.push(`${each.about}: more than one answer holds`);
    } else {
      kept.push(each);
      total += each.data.length;
    }
  }
  return { kept, leftOut };
}

/** A tool's answer with media riding on it. */
export function withMedia<T extends object>(result: T, media: Media[]): T {
  return media.length === 0 ? result : Object.assign(result, { [MEDIA]: media });
}

/** The media riding on a tool's answer, or none. */
export function mediaOf(result: unknown): Media[] {
  if (typeof result !== "object" || result === null) return [];
  const found = (result as { [MEDIA]?: unknown })[MEDIA];
  return Array.isArray(found) ? (found as Media[]) : [];
}

/** One item of an MCP tool result's content. */
export type Content =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  | { type: "audio"; data: string; mimeType: string };

/**
 * A tool's answer as MCP content: its text, then each picture or clip it hands to be seen,
 * each after a line of text that says which it is. What the door sends for every tool.
 */
export function contentOf(result: unknown): { content: Content[] } {
  const content: Content[] = [{ type: "text", text: JSON.stringify(result) }];
  for (const each of mediaOf(result)) {
    content.push({ type: "text", text: `${each.about}:` });
    content.push({ type: each.kind, data: each.data, mimeType: each.mimeType });
  }
  return { content };
}
