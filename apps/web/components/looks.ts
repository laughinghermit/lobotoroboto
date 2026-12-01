// What the window's parts look like, as Tailwind utilities made from the theme at the top
// of app/globals.css: a part that many places draw has its utilities written here once.
// Nothing here names a size, a colour, a room or a corner that the theme does not have, and
// lib/look.test.ts reads this file with the components to hold that.
//
// A few old names stay in the class lists as hooks: the browser checks and the tests find
// a part by them, and the arbitrary variants below (`[.moment_&]:`) name the part that
// something stands in. They carry no rule of their own.

import type { Kind } from "@/components/history";

// ---------------------------------------------------------------------------------------
// Buttons. Two sizes, and one look for each of its meanings: blue is yours to press and
// the next step, an edge alone is every other choice. Each answers the pointer and the
// press. A button with a ground gets a veil of its own over that ground, so its words stay
// as strong as they were. Pending: it dims only if that takes a moment. Switched off: a
// button with a ground turns grey and stays readable.

const BTN =
  "btn inline-flex items-center justify-center gap-2 rounded-md font-mono text-body whitespace-nowrap select-none transition-press data-pending:pointer-events-none data-pending:opacity-60 data-pending:delay-200 coarse:min-h-11 forced-colors:border motion-reduce:transition-none";
const BTN_BIG = "h-10 px-4";
const BTN_SMALL =
  "h-8 min-w-18 px-3 text-small coarse:relative coarse:min-h-9 coarse:after:absolute coarse:after:inset-x-0 coarse:after:top-1/2 coarse:after:h-11 coarse:after:-translate-y-1/2";
const BTN_BLUE =
  "blue bg-tap-ground font-strong text-tap-ink hover:box-over active:box-press off:bg-fill off:text-note off:box-gone";
const BTN_PLAIN =
  "plain font-medium text-ink box-edge hover:bg-hair active:bg-pick off:bg-transparent off:opacity-50";
const BTN_STOP =
  "stop font-medium text-cannot-undo box-edge hover:bg-hair active:bg-pick off:bg-transparent off:opacity-50";

export const btn = `${BTN} ${BTN_BIG} font-strong text-ink`;
export const btnBlue = `${BTN} ${BTN_BIG} ${BTN_BLUE}`;
export const btnPlain = `${BTN} ${BTN_BIG} ${BTN_PLAIN}`;
export const btnStop = `${BTN} ${BTN_BIG} ${BTN_STOP}`;
export const btnPlainSmall = `${BTN} ${BTN_SMALL} ${BTN_PLAIN}`;

// The window's one checkbox: agreeing to the rules of use (components/agree.tsx). A small
// square with an edge, as whatever is pressed has, and a tick in the page's ink once it is
// ticked. Its words beside it are pressed with it.
export const agreeLine = "agree flex max-w-read items-center gap-3 select-none";
export const check =
  "check inline-flex size-6 flex-none items-center justify-center rounded-sm box-edge text-ink transition-press hover:bg-hair active:bg-pick motion-reduce:transition-none";
export const checkMark = "flex";

// ---------------------------------------------------------------------------------------
// Words.

/** A note under a part: smaller, and quieter. In a page it stands close to what it follows. */
export const fine = "fine mt-0 max-w-read text-small text-note";
/** On a page that stands alone (the sign-in), a note is centred. */
export const fineLone = "fine mx-auto mt-4 max-w-lone text-small text-note";
/** The same, in the list of what signing in lets LobotoRoboto do. */
export const fineCan = "fine m-0 max-w-none text-small text-note";
/** What a part of a page says of itself. */
export const say = "say max-w-read text-note";
/** What a page says of itself, at the far end of its first line. */
/** A model's counts, at the far end of its page's first line. */
export const headProof = "ml-auto flex min-w-0 justify-end overflow-hidden";
export const headSays = "say ml-auto min-w-0 max-w-read truncate text-right text-small text-note";
/** Where the model is from, in one quiet line under its name. */
export const from = "from ml-auto min-w-0 truncate text-right text-small text-note";
export const hint = "hint max-w-read text-note";
/** What did not go through is said where it was asked for, in the page's own ink. */
export const trouble =
  "trouble mt-3 text-small text-ink [.lone_&]:mx-auto [.lone_&]:mt-4 [.lone_&]:max-w-lone";
/** Blue: it waits for you. */
export const waits = "waits font-medium text-tap";
/** How a change's tests went, in one line of words. */
export const tests = "tests text-ok";
export const testsWarn = "tests warn text-warn";
/** A small heading, over a part of a page. */
export const label = "label m-0 text-small font-strong text-note";
/** A small heading, over a part of a sheet. */
export const labelIn = "mb-1 text-small font-strong text-note";

/** A few lines, close together. */
export const lines = "lines grid gap-1 wrap-anywhere [&_p]:max-w-read";
export const linesNote = `${lines} pb-3`;

// What a model says, in quotation marks, and what is new in it.
export const says = "says";
export const saysNew = "says new text-ink";
export const saysGoes = "says wrap-anywhere text-note";
export const saysComes = "says new wrap-anywhere text-ink";
export const saysOld = "says text-note";

/** The marks of a thing that did not happen, among a line's words. */
export const warnline =
  "warnline grid gap-1 border-l-2 border-l-warn-mark pl-3 font-medium text-warn";
export const which = "which font-plain text-ink";

// ---------------------------------------------------------------------------------------
// A change, read as a diff. What goes, and what comes, each on its own line, with a mark
// before it and, right after it, a few words that say when it holds.

export const diff = "diff grid gap-0 mb-2 [.matter.done_&]:mb-0";
export const diffBrief = "diff brief grid gap-0 m-0";
export const ask = "ask wrap-anywhere text-note";
const DIFF_LINE =
  "line grid grid-cols-[1ch_minmax(0,auto)_minmax(0,1fr)] items-baseline gap-x-c1 before:text-body before:font-medium";
export const diffGoes = `${DIFF_LINE} goes before:text-note before:content-['−']`;
export const diffComes = `${DIFF_LINE} comes before:text-ink before:content-['+']`;
export const diffSmall = "text-note";

// ---------------------------------------------------------------------------------------
// How an image model's pictures changed: one grid, the pictures before and after first, at
// the fold's own edge, and the caption after them. Every picture a square of one size with
// the window's fine line as its edge; one the model's own safety checker withheld is the
// same square, with a note inside it. They are only shown: nothing in them is pressed.

export const pictures =
  "grid grid-cols-[7rem_7rem_minmax(0,1fr)] items-center gap-x-6 gap-y-3 wrap-anywhere";
export const picturesHead = "text-center text-small text-note";
export const picture = "block aspect-square w-full rounded-sm border border-line object-cover";
export const pictureWithheld =
  "grid aspect-square w-full place-items-center rounded-sm border border-line p-2 text-center text-small text-note";

// ---------------------------------------------------------------------------------------
// The gauge of a kept change: how it was done, a strip with one cell for each layer, and a
// few words that say which. It is a picture and no box: only a cell is a mark. Dark is a
// layer a direct edit changed, grey is a layer a fine-tuning moved a little, hollow is a
// layer left out; the rest is a pale ground.

export const gauge = "gauge mb-2 flex flex-wrap items-center gap-x-c2";
export const how = "how min-w-c20";
export const reach = "reach text-note";
const CELL = "h-3";
export const cell: Record<string, string> = {
  edited: `cell edited ${CELL} bg-ink forced-colors:bg-[CanvasText]`,
  tuned: `cell tuned ${CELL} bg-mark forced-colors:bg-[GrayText]`,
  left: `cell left ${CELL} border border-mark bg-ground`,
  plain: `cell plain ${CELL} bg-fill forced-colors:outline-1 forced-colors:outline-[GrayText]`,
};

// ---------------------------------------------------------------------------------------
// A page, and what stands on it.

export const page = "page m-0 box-content grid content-start gap-6 px-gutter pb-16 narrow:pb-12";
export const pageReads = `${page} reads mx-auto max-w-read`;
/** The same measure, begun at the window's own edge: a page of words inside the window. */
export const pageReadsIn = `${page} reads max-w-read`;
/** A page's words held to the reading measure, under a head that runs the page's whole width. */
export const readsBody = "reads grid content-start gap-6 max-w-read";
export const head =
  "head sticky top-0 z-1 -mx-gutter flex h-bar flex-nowrap items-center gap-x-6 overflow-hidden border-b border-b-line bg-ground px-gutter";
export const headLine = "line flex min-w-0 items-center gap-4";
export const headTitle = "min-w-0 truncate text-head font-strong";
export const headAction = "ml-auto";
export const story = "story relative grid gap-4";

/** A part of a page under a small heading: settings, and what is said about a model. */
export const sectionPage =
  "section grid gap-2 [&>p]:max-w-read [&>p+.group]:mt-2 [&>.say+.group]:mt-2 [&>.group+.fold]:mt-1";
/** A part of a sheet, where it opens in place. */
export const section = "section grid gap-1";
export const group = "group m-0";
export const rest = "rest";
/** What opens in place, under the buttons of the sheet that holds it. */
export const more = "more mt-4 grid gap-4 border-t border-t-line pt-4";
export const inside =
  "inside relative mt-1 grid max-w-read gap-1 pl-c3 before:absolute before:top-0 before:left-c05 before:h-3 before:w-c15 before:rounded-bl-sm before:border-b before:border-l before:border-b-line before:border-l-line";

/** What waits for you, what is at work, and how it ended stand on the page itself: no box. */
export const matter = "matter [.moment>&]:relative [.page>.section_&]:mt-2";
export const matterStart = "matter start grid gap-6 max-w-read";
export const matterDone = "matter done [.moment>&]:relative";
export const heading = "mb-1 pr-c10 text-body font-strong [.moment.ok>.matter_&]:text-ok";
export const acts =
  "acts mt-6 flex flex-wrap items-center gap-2 [.lone_&]:justify-center [.page>.section_&]:mt-2 [.page>.section_.matter_&]:mt-4 narrow:[&>.fold]:basis-full";

export const pair =
  "pair mb-4 grid grid-cols-[6rem_1fr] items-baseline gap-x-3 gap-y-2 [.more_&]:mb-0";
export const pairName = "text-small text-note";
/** The guide: its verbs in a column of thirteen letters, "pull request" the longest. */
export const pairGuide = "pair grid grid-cols-[13ch_minmax(0,1fr)] items-baseline gap-x-3 gap-y-3";
/** The guide's verb, the word a line is said for: in the strong ink. */
export const verb = "font-strong text-ink";
export const pairValue = "min-w-0 wrap-anywhere";
export const pairSmall = "block text-note";
export const todo = "todo mt-3 grid list-decimal gap-4 pl-c35";
/** Things to say, each a quoted sentence, under a step. */
export const asks = "mt-2 grid gap-2 text-note";
export const code =
  "code m-0 rounded-md bg-fill p-3 font-mono text-small font-plain wrap-anywhere whitespace-pre-wrap select-all";
/**
 * A recipe, as code is read: every line as it was written, never reflowed or broken, in its
 * own scroll both ways (2026-11-30).
 */
export const codeRecipe = `code signed m-0 max-h-60 max-w-full overflow-auto rounded-md bg-fill p-3 font-mono text-small font-plain whitespace-pre select-text`;
export const codeSigned = `code signed m-0 max-h-60 overflow-auto rounded-md bg-fill p-3 font-mono text-small font-plain wrap-anywhere whitespace-pre-wrap select-text`;

// ---------------------------------------------------------------------------------------
// Rows of a ruled list. The rules between rows, and under a heading, are the stylesheet's
// (`.row` and `.group`): they depend on what stands beside a row.

export const row = "row";
export const rowWraps = "row wraps flex-wrap";
export const rowGo =
  "row go relative isolate min-h-12 py-2 before:pointer-events-none before:absolute before:-inset-x-3 before:inset-y-1 before:-z-1 before:rounded-md hover:no-underline hover:before:bg-hair active:before:bg-pick [&_svg]:text-mark";
export const grow = "grow min-w-0 flex-1 wrap-anywhere";
export const rowSmall = "block max-w-read text-note";
export const val = "val whitespace-nowrap text-note tabular-nums";
export const valOff = "val off whitespace-nowrap font-medium text-warn tabular-nums";
export const valGood = "val good whitespace-nowrap text-ok tabular-nums";
export const named = "named m-0 flex min-w-0 flex-1 items-center gap-3 font-inherit";
export const whole = "whole basis-full";
/** Red: what it names cannot be taken back. */
export const cannotUndo = "font-medium text-cannot-undo";

// ---------------------------------------------------------------------------------------
// Blue words that open something in place, right under themselves, with a mark that turns
// when it is open, and blue words that stand for a way.

const HIT =
  "coarse:relative coarse:after:absolute coarse:after:inset-x-0 coarse:after:top-1/2 coarse:after:h-11 coarse:after:-translate-y-1/2";
const FOLD =
  "fold group/fold items-center gap-1 self-start justify-self-begin rounded-sm hover:bg-pick active:underline active:decoration-2 active:underline-near";
/** The fold as it stands on a page. */
export const foldOnPage = `${FOLD} inline-flex min-h-8 font-medium ${HIT}`;
/** The fold as it stands in a history: it keeps its own ink and weight, and the whole line
 * takes the pointer's tint. */
export const foldInHistory = `${FOLD} block min-h-0 w-full text-left font-inherit ${HIT}`;
export const foldInk = {
  tap: "text-tap",
  inherit: "text-inherit",
  warn: "text-warn",
  good: "text-ok",
};
/** "Details", at the far end of a sheet's buttons (on a page, a little apart and smaller). */
export const foldActsOnPage = "ml-2 text-small narrow:ml-0";
export const foldActsInHistory = "ml-0 narrow:ml-0";
/** The mark that turns, before a fold's words. */
export const turns =
  "size-3 transition-[rotate] group-aria-expanded/fold:rotate-90 motion-reduce:transition-none";
export const turnsInHistory = `${turns} mr-c1 align-baseline text-tap`;
/** The same, at the far end of a commit's line, after its hash and words. */
export const turnsAfter = `${turns} ml-c1 align-baseline text-tap`;

// The map of what a model knows: the UI SDK's tree, its rows on the history's own lines. A
// row that opens has the fold's mark, which turns while it is open; one that does not keeps
// the mark's room, so that every name stands in one column.
export const tree = "grid gap-1";
export const treeRow = "flex min-w-0 items-baseline gap-2 rounded-sm hover:bg-pick";
export const treeTurns =
  "flex-none text-tap transition-[rotate] data-expanded:rotate-90 motion-reduce:transition-none";
export const treeSpace = "size-3 flex-none";
export const treeName = "min-w-c20 flex-none text-ink";

export const way =
  "way -mx-2 inline-flex h-8 min-w-0 items-center gap-1 overflow-hidden rounded-md px-2 text-small font-medium text-ellipsis whitespace-nowrap text-tap hover:bg-hair hover:no-underline active:bg-pick coarse:relative coarse:after:absolute coarse:after:inset-x-0 coarse:after:top-1/2 coarse:after:h-11 coarse:after:-translate-y-1/2";
export const wayBack = `${way} back -mb-1 justify-self-begin`;
export const wayMark = "size-3";
export const wayBackMark = "size-3 rotate-180";

// ---------------------------------------------------------------------------------------
// The history: a feed of events one under the other on a fine line.

export const history = "history grid";
/** One event: 20 for its line, 8 between events. Its words begin 24 in, after the column
 * of marks. A line that begins a request has 8 more over it, so that requests read as
 * groups. The keyboard's ring goes around the whole of it. */
export const moment =
  "group/moment relative rounded-sm pb-2 pl-moment last:pb-0 focus-visible:outline-offset-near";
export const momentBegins = "begins mt-4 first:mt-0";
const PIN = "pin absolute top-0 left-by grid h-6 w-c2 place-items-center before:rounded-full";
export const pin: Record<Kind, string> = {
  plain: `${PIN} text-ok before:size-1 before:bg-mark`,
  you: `${PIN} font-strong text-ink before:hidden before:bg-mark`,
  waits: `${PIN} text-ok before:size-1 before:bg-tap`,
  ok: `${PIN} text-ok before:hidden before:bg-mark`,
  found: `${PIN} text-ok before:size-1 before:bg-warn-mark`,
  runs: `${PIN} text-ok before:size-1 before:bg-ground before:box-ring`,
  // A kept commit: a node on the thread, larger, in the full ink.
  commit: `${PIN} text-ok before:size-2 before:bg-ink`,
};
export const thread =
  "thread absolute top-6 bottom-0 left-thread w-px bg-line group-last/moment:hidden group-data-[last]/moment:hidden";
export const entry = "entry flex min-w-0 items-baseline gap-2";
/** The title of an event's line: the person's own are in the ink, at weight 500. */
export const entryTitle =
  "min-w-0 flex-1 wrap-anywhere text-note group-[.you]/moment:font-medium group-[.you]/moment:text-ink group-[.ok]/moment:text-ink";
export const when = "when ml-auto flex-none text-small whitespace-nowrap text-note tabular-nums";
/** When a matter's heading is the title, its time stands at the far end of that line. */
export const whenMatter = `${when} absolute top-0 right-0`;
/** How an earlier request ended, under its line: one line, in grey. */
export const ended = "ended relative wrap-anywhere text-note";
export const endedFound = "ended found relative wrap-anywhere text-warn";
export const endedMark = "ok mr-c1 text-ok";
/** What happened, as one quiet line. */
export const event =
  "event relative flex items-start gap-2 text-note [.event+&]:-mt-2 [&>span]:min-w-0 [&>span]:wrap-anywhere";
export const nay = "nay w-4 flex-none text-center text-mark";
export const nayYou = "nay you w-4 flex-none text-center text-ink";
export const eventMark = "ok mt-1 text-ok";

// ---------------------------------------------------------------------------------------
// A screen with one thing on it: signing in, an empty window.

export const lone = "lone grid min-h-0 flex-1 place-items-center p-8 text-center";
export const loneWhole = "lone whole grid min-h-dvh flex-1 place-items-center p-8 text-center";
export const word = "word mb-2 text-sign font-strong tracking-word";
export const title = "title mb-2 text-sign font-strong tracking-sign";
export const tell = "tell mx-auto mb-6 max-w-tell text-balance text-note";
export const can = "can mx-auto mt-6 max-w-lone text-left";
export const canGroup = "group mt-1 mb-2";
/** One thing signing in allows: said small, since the button above is what is asked. */
export const canRow = "row min-h-0 py-1 text-small";

// ---------------------------------------------------------------------------------------
// The window: your models on the left, and beside them one page at a time.

export const win = "win flex h-dvh overflow-hidden bg-ground narrow:flex-col";
export const winPanes = "win panes flex h-dvh overflow-hidden";
export const side =
  "side flex min-h-0 w-60 flex-none flex-col panes:w-auto panes:min-w-0 panes:flex-1 mid:border-r mid:border-r-line narrow:w-auto narrow:flex-row narrow:flex-wrap narrow:items-center narrow:gap-1 narrow:border-b narrow:border-b-line narrow:p-2";
/** The list where it holds only the name (before a person has agreed): a fifth of the
 * window, as the list opens in the window itself. */
export const sideAlone =
  "side flex min-h-0 w-60 flex-none flex-col border-r border-r-line narrow:w-auto narrow:border-r-0 narrow:border-b narrow:border-b-line";
/** The names of the window's panes are of one size, and stand level. */
export const brand =
  "brand flex h-bar flex-none items-center overflow-hidden border-b border-b-line px-5 text-head font-strong whitespace-nowrap text-ink hover:no-underline narrow:mr-auto narrow:h-auto narrow:border-none narrow:border-b-current narrow:px-2";
// The mark: alone above the name where a person signs in, and before the name in the list.
export const markLone = "mx-auto mb-4 block";
export const markBrand = "mr-2 flex-none";
export const links = "links contents";
export const holds = "holds contents";
export const models =
  "models flex min-h-0 flex-col py-3 pl-3 narrow:order-3 narrow:basis-full narrow:p-0";
export const modelsView = "min-h-0 flex-initial h-auto narrow:max-h-24";
export const modelsHeld = "held grid gap-1 pr-3 narrow:flex narrow:flex-wrap";
/** What the list says while it holds no model. */
export const listEmpty = "fine px-2 py-1 text-small text-note narrow:hidden";
export const model =
  "model relative flex min-w-0 items-start gap-2 rounded-md p-2 font-plain text-ink before:absolute before:inset-y-2 before:left-0 before:w-hair before:rounded-full hover:bg-pick hover:text-tap hover:no-underline active:bg-pick aria-[current=page]:bg-pick aria-[current=page]:font-medium aria-[current=page]:before:bg-tap coarse:min-h-11 narrow:flex-none forced-colors:aria-[current=page]:outline";
/** A group of models, and its name: whose repository on Hugging Face they come from. */
export const listGroup = "grid gap-1";
export const listOwner = "px-2 pt-3 pb-1 text-small text-note first:pt-0";
export const modelName = "min-w-0 flex-1 overflow-hidden text-ellipsis whitespace-nowrap";
export const modelSays = "block overflow-hidden font-plain text-ellipsis text-note narrow:hidden";
export const modelSaysYou =
  "you block overflow-hidden font-medium text-ellipsis text-tap narrow:hidden";
export const modelSaysLook =
  "look block overflow-hidden font-medium text-ellipsis text-warn narrow:hidden";
export const dot =
  "dot order-1 mx-1 size-2 flex-none rounded-full bg-tap forced-colors:forced-color-adjust-none";
export const dotLook =
  "dot look order-1 mx-1 size-2 flex-none rounded-full bg-warn-mark forced-colors:forced-color-adjust-none";
export const dotNone =
  "dot none order-1 mx-1 hidden size-2 flex-none rounded-full bg-tap forced-colors:forced-color-adjust-none";
export const foot =
  "foot mt-auto flex h-bar flex-none items-center border-t border-t-line px-3 narrow:contents";
export const who =
  "who flex flex-1 items-center gap-2 rounded-md px-2 py-1 text-left font-plain text-ink hover:bg-pick hover:text-tap hover:no-underline active:bg-pick aria-[current=page]:bg-pick aria-[current=page]:font-medium coarse:min-h-11 coarse:min-w-11 coarse:justify-center narrow:order-2 narrow:m-0 forced-colors:aria-[current=page]:outline";
export const face =
  "face grid size-6 flex-none place-items-center rounded-full bg-ground text-small font-strong text-note box-face forced-colors:border";
export const whoName = "name narrow:hidden";
export const stage = "stage flex min-h-0 min-w-0 flex-1 flex-col";
export const main = "main min-h-0 min-w-0 flex-1 overflow-hidden print:overflow-visible";
export const mainView = "h-full min-h-0 scroll-pt-scroll print:h-auto";
export const view = "h-full min-h-0";
export const status = "status flex min-h-bar flex-none flex-col";
export const statusLine =
  "line flex flex-1 flex-wrap items-center justify-between gap-x-4 gap-y-0 px-gutter text-small text-note";
export const rule = "rule m-0 h-px bg-line";
export const pane = "pane flex min-h-0 min-w-0 data-collapsed:*:hidden";
export const split =
  "split relative z-3 -mx-2 w-4 flex-none self-stretch after:absolute after:inset-y-0 after:left-1/2 after:-ml-px after:w-px after:bg-line data-dragging:after:bg-tap data-hovering:after:bg-tap focus-visible:outline-none focus-visible:after:bg-tap";
/** A pane that moves by itself: the UI SDK's scroll area, and its thin bar. */
export const rail =
  "rail z-2 w-3 px-1 py-3 opacity-0 transition-opacity data-visible:opacity-100 motion-reduce:transition-none";
/** The same bar on a page with a head: it begins under the head, never across it. */
export const railUnder = `${rail} mt-bar`;
export const thumb = "thumb w-1 rounded-sm bg-mark hover:bg-note data-dragging:bg-note";

// ---------------------------------------------------------------------------------------
// The proof (the owner's north, 2026-11-30): a commit as a node on the history's thread, its
// short hash in full ink, and one line of marks beside it, as a CI's status line. The same
// line says a model's counts at its head and a commit's on its report.

/** The short hash: seven letters of the mono's even widths, then room to ten letters. */
export const hash = "hash mr-c3 font-medium text-ink tabular-nums";
/** What the commit did, after its hash. */
export const did = "text-ink";
export const nodeTitle = "min-w-0 flex-1 wrap-anywhere";
/** An earlier commit's line opens what more there is to it: its words keep their ink. */
export const nodeFold = `${FOLD} block min-h-0 w-full text-left font-inherit text-inherit ${HIT}`;
/** Under the line: the proof and what opens, begun under what the commit did. */
export const nodeBody = "grid gap-1 pl-c10";
export const proof = "proof flex flex-wrap items-center gap-x-4 gap-y-1 text-note tabular-nums";
export const proofSmall = `${proof} text-small`;
export const proofItem = "inline-flex items-center gap-c1 whitespace-nowrap";
export const proofMark: Record<"ok" | "warn" | "back", string> = {
  ok: "text-ok",
  warn: "text-warn",
  back: "text-note",
};
/** Blue: it waits for the person. */
export const proofDot =
  "dot inline-block size-2 flex-none rounded-full bg-tap forced-colors:forced-color-adjust-none";
/** A ring: work runs on it. */
export const proofRing = "dot inline-block size-2 flex-none rounded-full box-ring";
/** The column of a model's mark in the list, level with its name's line. */
export const listMark = "grid h-6 w-4 flex-none place-items-center";
/** The folds under a commit, in one row; each opens under the row, not inside it. */
export const folds = "folds flex flex-wrap items-center gap-x-6 gap-y-1";
export const foldIn = "contents";
export const foldRow = `${FOLD} inline-flex min-h-0 font-inherit text-note hover:text-tap ${HIT}`;
export const foldPanel = "order-1 basis-full";

// ---------------------------------------------------------------------------------------
// A screen without the list beside it: the same first line, gutter and status line.

export const bare = "win bare flex h-dvh flex-col overflow-hidden bg-ground print:h-auto";
export const firstLine =
  "head first flex h-bar flex-none items-center gap-x-6 border-b border-b-line px-gutter";
export const brandLink =
  "flex flex-none items-center text-head font-strong whitespace-nowrap text-ink hover:text-tap hover:no-underline";

// The sign-in: the north, and beside it a change as the window tells it.
export const landing =
  "landing grid content-start gap-16 px-gutter pt-12 pb-16 panes:flex panes:items-start panes:gap-12";
export const landingSay = "grid content-start justify-items-start gap-6 max-w-lone panes:flex-none";
export const markLanding = "block";
export const north = "text-sign font-strong tracking-sign";
export const claims = "grid gap-2";
export const claim = "flex items-center gap-c1";
export const claimMark = "text-mark";
/** A change report: its commit, as its node says it, the page's one heading under the name. */
export const reportTitle = "text-head font-strong";
/** One test of a report: its verdict in a column, then its sentence and the reason. */
export const reportTest = "grid grid-cols-[8ch_minmax(0,1fr)] items-baseline gap-x-3";
// The excerpt keeps its proof line on one line, as the history it shows does at full width.
export const landingShow =
  "grid min-w-0 content-start max-w-read panes:flex-1 panes:pt-24 [&_.proof]:flex-nowrap [&_.proof]:gap-x-2 [&_.proof]:text-small";
