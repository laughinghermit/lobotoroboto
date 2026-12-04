// A model's own text, shown as plain text: the marks of markdown's emphasis it wrote are taken
// out, its words kept (`**Rome**` reads "Rome"). It returns a string, never markup: the window
// renders what a model wrote as text alone, and never as HTML.

/** Pairs of marks, longest first, each around words that begin and end with a letter. */
const PAIRS: RegExp[] = [
  // **strong** and __strong__
  /(\*\*|__)(?=\S)([\s\S]*?\S)\1/g,
  // ~~struck~~
  /~~(?=\S)([\s\S]*?\S)~~/g,
  // `code`
  /`([^`\n]+)`/g,
  // *emphasis*, and _emphasis_ where it stands apart from a word (snake_case stays)
  /(^|[^\w*])\*(?=\S)([^*\n]*?\S)\*(?![\w*])/g,
  /(^|[^\w_])_(?=\S)([^_\n]*?\S)_(?![\w_])/g,
];

/** The text with markdown's marks of emphasis taken out, as plain text. */
export function plainText(text: string): string {
  const [strong, struck, code, star, under] = PAIRS as [RegExp, RegExp, RegExp, RegExp, RegExp];
  return text
    .replace(strong, "$2")
    .replace(struck, "$1")
    .replace(code, "$1")
    .replace(star, "$1$2")
    .replace(under, "$1$2");
}
