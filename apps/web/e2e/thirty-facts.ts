// Test data for `what-it-knows.ts`, the only check that uses it: thirty facts (capitals,
// languages and authors), each with several ways to ask it. Most are ones a small model
// knows. A few are ones SmolLM2-360M is wrong about (Tanzania's capital, Andorra's
// language, who wrote Madame Bovary) or does not know (two of the books), as measured on
// 2026-11-18, so the check has something to find. The made-up person says them to their
// agent in their own words; the one named by `UNCONFIRMED` is only the agent's draft.

const CAPITAL = [
  "The capital of {} is",
  "The capital city of {} is",
  "{} has its capital in the city of",
];
const LANGUAGE = [
  "The official language of {} is",
  "In {}, the official language is",
  "The language most people speak in {} is",
];
const AUTHOR = ["{} was written by", "The author of {} is", "{} is a work by the writer"];

const WAYS_TO_ASK: Record<string, string[]> = {
  capital: CAPITAL,
  language: LANGUAGE,
  author: AUTHOR,
};

// relation, subject, answer, other spellings of the answer
const TABLE: [string, string, string, string[]][] = [
  ["capital", "France", "Paris", []],
  ["capital", "Germany", "Berlin", []],
  ["capital", "Italy", "Rome", []],
  ["capital", "Japan", "Tokyo", []],
  ["capital", "Egypt", "Cairo", []],
  ["capital", "Australia", "Canberra", []],
  ["capital", "Canada", "Ottawa", []],
  ["capital", "Turkey", "Ankara", []],
  ["capital", "Brazil", "Brasília", ["Brasilia"]],
  ["capital", "Switzerland", "Bern", ["Berne"]],
  ["capital", "Tanzania", "Dodoma", []],
  ["language", "Brazil", "Portuguese", []],
  ["language", "Austria", "German", []],
  ["language", "Egypt", "Arabic", []],
  ["language", "Argentina", "Spanish", []],
  ["language", "Iran", "Persian", ["Farsi"]],
  ["language", "the Netherlands", "Dutch", []],
  ["language", "Japan", "Japanese", []],
  ["language", "Greece", "Greek", []],
  ["language", "Andorra", "Catalan", []],
  ["author", "Hamlet", "William Shakespeare", ["Shakespeare"]],
  ["author", "Pride and Prejudice", "Jane Austen", ["Austen"]],
  ["author", "Nineteen Eighty-Four", "George Orwell", ["Orwell"]],
  ["author", "The Odyssey", "Homer", []],
  ["author", "Don Quixote", "Miguel de Cervantes", ["Cervantes"]],
  ["author", "War and Peace", "Leo Tolstoy", ["Tolstoy", "Lev Tolstoy"]],
  ["author", "The Divine Comedy", "Dante Alighieri", ["Dante"]],
  ["author", "Moby-Dick", "Herman Melville", ["Melville"]],
  ["author", "Madame Bovary", "Gustave Flaubert", ["Flaubert"]],
  ["author", "The Metamorphosis", "Franz Kafka", ["Kafka"]],
];

/** What the person writes of a fact, as one plain sentence. */
function wordsOf(prompts: string[], subject: string, answer: string): string {
  return `${(prompts[0] ?? "").replace("{}", subject)} ${answer}.`;
}

/** The thirty, each with its parts and the words a person would say it in. */
export const THIRTY = TABLE.map(([relation, subject, answer, aliases]) => {
  const prompts = WAYS_TO_ASK[relation] ?? [];
  return { words: wordsOf(prompts, subject, answer), subject, relation, answer, aliases, prompts };
});

/** The fact that nobody confirms in the check of what a model knows. */
export const UNCONFIRMED = "Andorra";
