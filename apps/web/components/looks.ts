// What the window's parts look like, as Tailwind utilities made from the theme at the top
// of app/globals.css: a part that many places draw has its utilities written here once.
// Nothing here names a size, a colour, a room or a corner that the theme does not have, and
// lib/look.test.ts reads this file with the components to hold that.
//
// A few plain names stay in the class lists as hooks: the browser checks and the tests find
// a part by them, and the arbitrary variants below (`[.moment_&]:`) name the part that
// something stands in. They carry no rule of their own.

import type { Kind } from "@/components/history";

// ---------------------------------------------------------------------------------------
// The shell: one bar across the top, and the page under it.

export const shell = "shell flex min-h-dvh flex-col";
/** The bar: the lockup, at most three tabs, and the person's name. It stays at the top. */
export const topbar =
  "topbar sticky top-0 z-10 flex h-bar flex-none items-center gap-12 border-b border-b-edge-soft bg-canvas px-edge narrow:gap-6 print:hidden";
/** The lockup in the bar is Home: a link, in the ink. */
export const home =
  "home flex flex-none items-center rounded-sm text-ink hover:no-underline focus-visible:outline-offset-near";
/** The logo and the name together: one lockup. */
export const lockup =
  "lockup inline-flex items-center gap-2 text-body font-strong tracking-head whitespace-nowrap text-ink";
export const lockupLarge =
  "lockup large inline-flex items-center gap-3 text-title font-strong tracking-head whitespace-nowrap text-ink";
/** The tabs: ink, never blue, the one you are on in the ink, underlined. */
export const tabs = "tabs relative flex items-stretch gap-8 self-stretch narrow:gap-4";
export const tab =
  "tab inline-flex items-center gap-2 font-plain text-quiet transition-colors hover:text-ink hover:no-underline active:text-ink data-selected:text-ink focus-visible:-outline-offset-2";
/** Blue: something waits for the person, on the tab of their models. */
export const waitsDot = "dot size-2 flex-none rounded-full bg-tap";
/** Who is signed in, at the bar's far end: their name, and their initial in a circle. */
export const who = "who ml-auto flex items-center gap-3 text-small text-quiet narrow:hidden";
export const avatar =
  "avatar grid size-8 place-items-center rounded-full bg-muted text-small font-strong text-quiet box-edge";
/** What the bar says at its far end to whoever has not signed in. */
export const barSays = "ml-auto text-right text-small text-quiet narrow:hidden";
/** The page under the bar, at its gutters; it scrolls as one. */
export const main = "main flex-1 px-edge pt-12 pb-16 narrow:pt-8";
export const tabPanel = "tabpanel block min-w-0 focus-visible:outline-none";
/**
 * The ink underline under the tab you are on, which slides to the next: the UI SDK's indicator
 * measures the tab and says where, by its own variables. Until it has measured (a page drawn
 * on the server, before its script runs) it is hidden, as its tabs page says. Where a system
 * forces its colours it keeps an edge, since it says something by its colour alone.
 */
export const indicator =
  "indicator absolute -bottom-px left-(--active-tab-left) h-hair w-(--active-tab-width) rounded-full bg-ink transition-[left,width] duration-200 ease-out not-data-visible:invisible data-[activation-direction=none]:transition-none forced-colors:border";

/** The whole screen while the window finds out who is there: the lockup, and a thin line. */
export const loading = "loading grid min-h-dvh place-items-center p-8";
export const loadingStack = "grid justify-items-center gap-6";
export const loadingLine = "w-40";
/**
 * How far a job is, and the loading line: the UI SDK's track and its indicator, in the ink and
 * not blue (blue stays the sign for what you can click). While it is not known how far, the
 * indicator runs along the track; for whoever asked for less motion it stands still, faint, the
 * whole width.
 */
const TRACK =
  "bar h-hair overflow-hidden rounded-full bg-edge forced-colors:border *:block *:h-full *:rounded-full *:bg-ink *:transition-[width] *:duration-400 forced-colors:*:forced-color-adjust-none data-indeterminate:*:w-1/3 data-indeterminate:*:runs-along motion-reduce:data-indeterminate:*:w-full motion-reduce:data-indeterminate:*:opacity-35";
export const track = `${TRACK} mt-1 mb-4`;
/** Under a row of work under way: no room above, a step below. */
export const trackRow = `${TRACK} mb-2`;
/** The logo's eyes, which blink once in a while on the loading screen. */
export const blinks = "blinks [&_circle]:blinking";
/**
 * A wait inside a page, still: the room of the page held (its heading's line, then three rows
 * at the row's pitch, each a fine rule), in the page's own column.
 */
export const waiting = "waiting grid min-h-view content-start gap-8";
export const waitingHead = "block h-9";
export const waitingRows = "grid max-w-read gap-8";
export const waitingRow = "block border-t border-t-edge-soft";
/** A screen that stands without the shell (the shell is what failed): the lockup, words. */
export const alone = "alone grid min-h-dvh content-center justify-items-start gap-8 px-edge";
export const aloneSays = "grid max-w-read gap-2 text-quiet";

// ---------------------------------------------------------------------------------------
// Buttons. Two sizes, and one look for each of its meanings: blue is yours to press and
// the next step, an edge alone is every other choice. Each answers the pointer and the
// press. A button with a ground gets a veil of its own over that ground, so its words stay
// as strong as they were. Pending: it dims only if that takes a moment. Switched off: a
// button with a ground turns grey and stays readable.

const BTN =
  "btn inline-flex items-center justify-center gap-2 rounded-md font-sans whitespace-nowrap select-none transition-press data-pending:pointer-events-none data-pending:opacity-60 data-pending:delay-200 coarse:min-h-11 forced-colors:border motion-reduce:transition-none";
const BTN_BIG = "h-11 px-5 text-body";
const BTN_SMALL =
  "h-9 px-4 text-small coarse:relative coarse:after:absolute coarse:after:inset-x-0 coarse:after:top-1/2 coarse:after:h-11 coarse:after:-translate-y-1/2";
const BTN_BLUE =
  "blue bg-tap-ground font-strong text-tap-ink hover:box-over active:box-press off:bg-muted off:text-note off:box-gone";
const BTN_PLAIN =
  "plain font-medium text-ink box-edge hover:box-edge-strong active:bg-muted off:opacity-50";

export const btnBlue = `${BTN} ${BTN_BIG} ${BTN_BLUE}`;
export const btnPlain = `${BTN} ${BTN_BIG} ${BTN_PLAIN}`;
export const btnPlainSmall = `${BTN} ${BTN_SMALL} ${BTN_PLAIN}`;

// The window's one checkbox: agreeing to the rules of use (components/agree.tsx). A small
// square with an edge, as whatever is pressed has, and a tick in the page's ink once it is
// ticked. Its words beside it are pressed with it.
export const agreeBlock = "grid gap-4 border-t border-t-edge-soft pt-8";
/**
 * The rules of use as a document on two columns (the owner's word, 2026-12-02): their title,
 * version and sections at the left, on four columns, in view under the bar, with agreeing
 * beneath them; the rules on the reading measure on the other eight, each section under its
 * heading and parted from the next by the UI SDK's Separator. Below the grid's width, one
 * column: the side's parts become the page's own, and agreeing comes last.
 */
export const rulesPage = "rules grid gap-x-8 wide:grid-cols-12 content-start gap-y-8";
export const rulesSide =
  "rules-side grid content-start gap-8 not-wide:contents wide:sticky wide:top-scroll wide:col-span-3 wide:col-start-1 wide:self-start";
export const rulesJump = "text-small wide:hidden";
export const rulesContents = "grid gap-2 not-wide:hidden";
export const rulesContentsTitle = "text-small font-strong text-ink";
export const rulesContentsList = "grid gap-2 text-small";
export const rulesContentsLink =
  "text-quiet no-underline hover:text-ink focus-visible:text-ink aria-[current=location]:font-medium aria-[current=location]:text-ink";
export const rulesAgree = "not-wide:order-last";
export const rulesText =
  "rules-text grid max-w-read content-start gap-8 wide:col-span-7 wide:col-start-5";
export const rulesPart = "grid gap-4";
export const rulesPartTitle = "text-lead font-strong tracking-head text-ink";
export const rulesRule = "border-t border-t-edge-soft";
export const agreeLine = "agree flex max-w-read items-center gap-3 select-none";
export const check =
  "check inline-flex size-6 flex-none items-center justify-center rounded-sm text-ink box-edge-strong transition-press hover:bg-muted active:bg-edge motion-reduce:transition-none";
export const checkMark = "flex";

// ---------------------------------------------------------------------------------------
// A page, and what stands on it.

// The one layout (docs/design.md, "The window"): one content width at the edges (px-edge),
// one grid of twelve columns with a gap of 2 units from 1,100 wide, and four steps of room
// (2, 4, 8, 16: words together, parts of one thing, rows and cells, sections).
/** The one grid: twelve columns from 1,100 wide, one column below. */
export const grid12 = "grid gap-x-8 wide:grid-cols-12";
/** The first half of the grid, and the second. */
const HALF = "min-w-0 wide:col-span-6";
const HALF_SECOND = "min-w-0 wide:col-span-6 wide:col-start-7";

export const page = "page grid content-start gap-8";
/** A page of words, held to the reading measure. */
export const pageReads = `${page} reads max-w-read`;
/** A page's words held to the reading measure, under a head that runs the page's width. */
export const readsBody = "reads grid max-w-read content-start gap-8";
export const head = "head grid gap-2";
export const headLine = "line flex min-w-0 flex-wrap items-baseline gap-x-8 gap-y-2";
export const headTitle = "min-w-0 text-title font-strong tracking-head wrap-anywhere text-ink";
/** A model's name, at the head of its history: in the mono. */
export const headTitleMono = `${headTitle} font-mono`;
/** A model's name at the head of its history, at a part's size, with one rule beneath. */
export const headPart = "head grid gap-2 border-b border-b-edge-soft pb-4";
export const headTitlePart = "min-w-0 font-mono text-lead font-strong wrap-anywhere text-ink";
export const headOwner = "text-small text-note";
/** What a page says of itself, under its heading. */
export const headSays = "say max-w-read text-quiet";
/** A model's counts, beside its name. */
export const headProof = "flex min-w-0";

/** A note under a part: smaller, and quieter. */
export const fine = "fine max-w-read text-small text-note";
/** What a part of a page says of itself. */
export const say = "say max-w-read text-quiet";
export const hint = "hint max-w-read text-quiet";
/** What did not go through is said where it was asked for, in the page's own ink. */
export const trouble = "trouble mt-3 text-small text-ink";
/** Blue: it waits for you. Its dot breathes. */
export const waits =
  "waits beat inline-flex items-center gap-2 font-medium text-tap before:size-2 before:flex-none before:rounded-full before:bg-tap before:breathes";
/** How a change's tests went, in one line of words. */
export const tests = "tests font-medium text-ok";
export const testsWarn = "tests warn font-medium text-warn";
/** A heading over a part of a page. */
export const label = "label text-body font-strong text-ink";
/** A small heading, over a part of what opens in place. */
export const labelIn = "mb-1 text-small font-medium text-note";

/** A few lines, close together. */
export const lines = "lines grid gap-2 wrap-anywhere [&_p]:max-w-read";
export const linesNote = `${lines} pb-3`;

// What a model says, in quotation marks, and what is new in it. A measure of LobotoRoboto's
// own, compared before and after, is set in the mono.
export const says = "says font-mono text-quiet";
export const saysNew = "says new font-mono text-ink";
export const saysGoes = "says wrap-anywhere text-quiet";
export const saysComes = "says new wrap-anywhere text-ink";
export const saysOld = "says text-quiet";

/** The marks of a thing that did not happen, among a line's words. */
export const warnline = "warnline grid gap-1 border-l-2 border-l-warn pl-3 font-medium text-warn";
export const which = "which font-plain text-ink";
/** Under a finding's heading, as its commit row will say it: how its tests went, and the word. */
export const foundStatus = "flex flex-wrap items-center gap-4 text-small text-quiet tabular-nums";
/** The amber word of a finding, with its mark. */
export const foundWord =
  "pill inline-flex flex-none items-center gap-1 rounded-full bg-warn-pale px-2 text-small font-medium whitespace-nowrap text-warn";

// ---------------------------------------------------------------------------------------
// A change, read as a diff: what was asked, then before and after, each on its own row with
// its word first; the row of after on the one soft ground.

export const diff = "diff grid max-w-read gap-2";
export const diffBrief = "diff brief grid gap-2";
export const ask = "ask mb-1 wrap-anywhere text-small text-quiet";
const DIFF_LINE =
  "line grid grid-cols-[4rem_minmax(0,1fr)] items-baseline gap-x-3 rounded-md px-3 py-2 [&>small]:col-start-1 [&>small]:row-start-1";
export const diffGoes = `${DIFF_LINE} goes`;
export const diffComes = `${DIFF_LINE} comes bg-muted`;
export const diffSmall = "text-small text-note";

// ---------------------------------------------------------------------------------------
// How an image model's pictures changed: one grid, the pictures before and after first, and
// the caption after them. Every picture a square of one size with the window's fine line as
// its edge; one the model's own safety checker withheld is the same square, with a note.

export const pictures =
  "grid grid-cols-[7rem_7rem_minmax(0,1fr)] items-center gap-x-6 gap-y-3 wrap-anywhere";
export const picturesHead = "text-center text-small text-note";
export const picture = "block aspect-square w-full rounded-lg border border-edge-soft object-cover";
export const pictureWithheld =
  "grid aspect-square w-full place-items-center rounded-lg border border-edge-soft p-2 text-center text-small text-note";

// ---------------------------------------------------------------------------------------
// The gauge of a kept change: how it was done, a strip with one cell for each layer, and a
// few words that say which. It is a picture and no box: only a cell is a mark. Dark is a
// layer a direct edit changed, grey is a layer a fine-tuning moved a little, hollow is a
// layer left out; the rest is a pale ground.

export const gauge = "gauge mb-2 flex flex-wrap items-center gap-x-4 gap-y-1";
export const how = "how";
export const reach = "reach text-note";
const CELL = "h-3";
/**
 * The strip: one cell for each of the model's layers, as many as the records say (`--n`, set
 * on it where it is drawn, the one measure the page computes). Never wider than its measure.
 */
export const strip =
  "strip grid w-[min(100%,var(--container-strip),calc(var(--n)*1rem))] grid-cols-[repeat(var(--n),minmax(0,1fr))] gap-hair";
export const cell: Record<string, string> = {
  edited: `cell edited ${CELL} bg-ink forced-colors:bg-[CanvasText]`,
  tuned: `cell tuned ${CELL} bg-note forced-colors:bg-[GrayText]`,
  left: `cell left ${CELL} border border-edge bg-canvas`,
  plain: `cell plain ${CELL} bg-edge forced-colors:outline-1 forced-colors:outline-[GrayText]`,
};

// ---------------------------------------------------------------------------------------
// Parts of a page: settings, the rules, the guide.

/** A part of a page under a heading. */
export const sectionPage = "section grid gap-3";
/** A part of what opens in place. */
export const section = "section grid gap-1";
export const group = "group m-0";
/** What opens in place, under the words that open it. */
export const more = "more mt-4 grid gap-4 border-t border-t-edge-soft pt-4";
/**
 * What opens in place grows to its height and shuts the same way, by the UI SDK's own measure
 * of it and its starting and ending states: written on every collapsible panel, before its look.
 */
export const opens =
  "h-(--collapsible-panel-height) overflow-hidden transition-[height] duration-200 ease-out data-starting-style:h-0 data-ending-style:h-0";
export const inside = "inside relative mt-2 grid max-w-read gap-2 border-l-2 border-l-edge pl-4";

/** Settings: each part a heading and why on the left, its rows on the right. */
/** Settings: a panel for each part, its name and why in its head row, its rows beneath. */
export const settings = "settings grid gap-6";
export const set =
  "set panel grid min-w-0 grid-cols-1 overflow-hidden rounded-lg border border-edge-soft bg-canvas";
export const setHead = "grid content-start gap-2 border-b border-b-edge-soft bg-muted px-4 py-3";
export const setTitle = "text-body font-medium text-ink";
export const setWhy = "max-w-read text-small text-note";
export const setBody = "section grid content-start gap-4 px-4 py-4";

/** What waits for you, what is at work and how it ended stand on the page itself: no box. */
export const matter = "matter grid max-w-read gap-3 [.moment>&]:relative";
export const heading =
  "pr-24 text-lead font-strong tracking-head text-ink [.moment.ok>.matter_&]:text-ok [.commit-list>.moment_&]:text-body [.commit-list>.moment_&]:font-medium";
export const acts =
  "acts mt-2 flex flex-wrap items-center gap-x-6 gap-y-3 narrow:[&>.fold]:basis-full";

export const pair = "pair grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4 gap-y-2";
export const pairName = "text-small text-note";
/**
 * The guide: one ruled grid (the owner's word, 2026-12-02: "this needs to be a grid"). Fine
 * lines on every side of every cell, each drawn once: the grid's own edge, with the medium
 * corner, draws its outside, and each cell draws its right and bottom, the last ones falling
 * under the edge. No gaps, no ground: fine rules, not cards. Three columns on a wide screen,
 * two on a laptop's, one in a narrow window; every row complete, its cells as tall as each
 * other, each with the same room on every side.
 */
export const guideBox = "guide-grid overflow-hidden rounded-lg border border-edge-soft";
export const guideBody =
  "grid -mr-px -mb-px grid-cols-1 snug:not-narrow:grid-cols-2 not-snug:grid-cols-3";
const CELL_AT =
  "guide-cell grid min-w-0 content-start gap-4 border-r border-b border-edge-soft p-8";
/**
 * Where each part stands, so that every row is complete and balanced (measured in the real
 * window, 2026-12-02). In thirds: Prove, Work as a team, Change; then Start, Undo and which AI.
 * In halves: Prove beside Work as a team, Change beside which AI, Start beside Undo. In one
 * column, the order a person works in, as the page lists them.
 */
export const guideCell: Record<string, string> = {
  Start: `${CELL_AT} not-snug:order-4 snug:not-narrow:order-5`,
  Change: `${CELL_AT} not-narrow:order-3`,
  Prove: `${CELL_AT} not-narrow:order-1`,
  Undo: `${CELL_AT} not-snug:order-5 snug:not-narrow:order-6`,
  "Work as a team": `${CELL_AT} not-narrow:order-2`,
};
/** Which AI it works for, the grid's last cell. */
export const guideWhich = `${CELL_AT} not-snug:order-6 snug:not-narrow:order-4`;
export const guideCellAny = CELL_AT;
/** A part's lines, one under another: its verb, what to say, and what then happens. */
export const guideLines = "grid content-start gap-4";
export const guideLine = "grid max-w-read gap-0";
/** The guide's verb, the word a line is said for: in the strong ink. */
export const verb = "font-medium text-ink";
export const pairValue = "min-w-0 wrap-anywhere";
/** A value that takes the whole width under its name: a before and after. */
export const pairWide = "col-span-full min-w-0 wrap-anywhere";
/** Under a before and after: the test it is, and how it was judged. */
export const shownVerdict =
  "mt-3 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-small text-quiet";
export const pairSmall = "block text-small text-note";
/** A code to type: in the mono, on the one soft ground. */
export const code =
  "code rounded-md bg-muted px-4 py-3 font-mono text-small font-plain wrap-anywhere whitespace-pre-wrap text-ink select-all";
/**
 * A recipe, as code is read: every line as it was written, never reflowed or broken, in its
 * own scroll both ways (2026-11-30).
 */
export const codeRecipe =
  "code signed max-h-60 max-w-full overflow-auto rounded-md bg-muted px-4 py-3 font-mono text-small font-plain whitespace-pre select-text";
export const codeSigned =
  "code signed max-h-60 overflow-auto rounded-md bg-muted px-4 py-3 font-mono text-small font-plain wrap-anywhere whitespace-pre-wrap select-text";

// How to begin: the three steps that connect an agent, each with a small rounded square
// that numbers it (the logo's own corner), and the things to ask beside the last.
export const todo = `todo ${grid12}`;
const STEP = "step grid grid-cols-[2.5rem_minmax(0,1fr)] gap-x-3 border-t border-t-edge-soft py-8";
export const step = `${STEP} wide:col-span-6 wide:col-start-1`;
export const stepAsk = `${STEP} wide:col-span-6 wide:col-start-7 wide:row-span-2 wide:row-start-1`;
export const stepMark =
  "grid size-7 place-items-center rounded-face border-2 border-ink font-mono text-small font-strong text-ink";
export const stepBody = "grid min-w-0 content-start gap-3";
export const stepTitle = "font-strong text-ink";
/** Things to say, each a quoted sentence, under a step. */
export const asks = "grid gap-5 text-ink [&>li]:border-l-2 [&>li]:border-l-edge [&>li]:pl-4";

// ---------------------------------------------------------------------------------------
// Rows of a ruled list: no box around it, a fine line between its rows, said by the variants
// of what stands beside a row; in a part of a page, its first row has no room above and its
// last none below.

const ROW =
  "row flex w-full items-center gap-6 py-4 text-left font-plain text-ink [.row+&]:rule-above [.section>.group>&:first-child]:pt-0 [.section>.group>&:last-child]:pb-0";
export const row = ROW;
export const rowGo = `${ROW} go relative isolate before:pointer-events-none before:absolute before:-inset-x-3 before:inset-y-1 before:-z-1 before:rounded-md hover:no-underline hover:before:bg-muted active:before:bg-edge [&_svg]:text-edge`;
export const grow = "grow min-w-0 flex-1 wrap-anywhere";
export const rowSmall = "block max-w-read text-small text-note";
export const val = "val font-mono whitespace-nowrap text-note tabular-nums";
export const valOff = "val off font-medium whitespace-nowrap text-warn tabular-nums";
export const valGood = "val good whitespace-nowrap text-ok tabular-nums";
export const whole = "whole basis-full";
/** Red: what it names cannot be taken back. */
export const cannotUndo = "font-medium text-cannot-undo";

// ---------------------------------------------------------------------------------------
// Words that open something in place, right under themselves, with a mark that turns when it
// is open, and blue words that stand for a way.

const HIT =
  "coarse:relative coarse:after:absolute coarse:after:inset-x-0 coarse:after:top-1/2 coarse:after:h-11 coarse:after:-translate-y-1/2";
const FOLD =
  "fold group/fold items-center gap-2 self-start justify-self-begin rounded-sm transition-colors hover:text-ink active:underline active:decoration-2 active:underline-near";
/** The fold as it stands on a page. */
export const foldOnPage = `${FOLD} inline-flex min-h-8 font-medium ${HIT}`;
/** The fold as it stands in a history: it keeps its own ink and weight. */
export const foldInHistory = `${FOLD} block min-h-0 w-full text-left font-inherit ${HIT}`;
export const foldInk = {
  tap: "text-quiet",
  inherit: "text-inherit",
  warn: "text-warn",
  good: "text-ok",
};
/** "Details", at the far end of a question's last line. */
export const foldActsOnPage = "text-small";
export const foldActsInHistory = "text-small";
/** The mark that turns, before a fold's words. */
export const turns =
  "size-3 text-note transition-[rotate] duration-220 group-aria-expanded/fold:rotate-90 motion-reduce:transition-none";
export const turnsInHistory = `${turns} mr-2 align-baseline`;
/** The same, at the far end of a commit's line, after its hash and words. */
export const turnsAfter = `${turns} ml-2 align-baseline`;

// The map of what a model knows: the UI SDK's tree, its rows on the history's own lines. A
// row that opens has the fold's mark, which turns while it is open; one that does not keeps
// the mark's room, so that every name stands in one column.
export const tree = "grid gap-1";
export const treeRow = "flex min-w-0 items-baseline gap-2 rounded-md hover:bg-muted";
export const treeTurns =
  "flex-none text-note transition-[rotate] data-expanded:rotate-90 motion-reduce:transition-none";
export const treeSpace = "size-3 flex-none";
export const treeWords = "grid min-w-0 flex-1";
export const treeName = "font-mono wrap-anywhere text-ink";
export const treeSays = "text-note";

export const way =
  "way inline-flex min-w-0 items-center gap-1 rounded-sm font-medium text-tap hover:underline";
export const wayMark = "size-3";

// ---------------------------------------------------------------------------------------
// A history, read like a chat transcript: whom a line is from in a first column, its mark on
// a fine thread, and its words. A filled dot: the person's own words. A small ring: the
// agent's. Blue: it waits for the person. A small rounded square, the logo's own corner: a
// commit, green where its tests pass, amber where a check found something.

export const history = "history grid";
/**
 * Whom a line of a history is from, in the column before the marks, level with the line's
 * first row, set to its right edge. "You": in the ink, a little heavier, as the person's own
 * words are. "Agent": in the note's ink. For the agent's lines that follow one another, the
 * first carries the word: on the next ones it leaves the page and stays for a screen reader,
 * which is told whom each line is from. Set at the note's size on the body's line, level
 * with the line beside it.
 */
export const by =
  "by absolute top-0 left-0 w-by text-right text-small/(--text-body--line-height) whitespace-nowrap text-note [[data-who=you]>&]:font-medium [[data-who=you]>&]:text-ink [.inside>.event>&]:-left-moment [.moment[data-who=agent]+.moment[data-who=agent]>&]:sr-only [.event[data-who=agent]+.event[data-who=agent]>&]:sr-only";
/** A history without its first column, where it stands beside other parts (Home). */
export const historyBare =
  "history bare grid min-w-0 grid-cols-1 [&>.moment]:pl-8 [&>.moment>.by]:hidden [&>.moment>.pin]:top-2 [&>.moment>.pin]:left-0 [&>.moment>.thread]:left-3";
/** One event: its line, then 20 to the next. A line that begins a request has 12 more over it. */
export const moment =
  "group/moment relative rounded-sm pb-4 pl-moment last:pb-0 focus-visible:outline-offset-near";
export const momentBegins = "begins mt-4 first:mt-0";
const PIN = "pin absolute top-0 left-pin grid h-6 w-6 place-items-center";
export const pin: Record<Kind, string> = {
  plain: `${PIN} before:size-3 before:rounded-full before:border-2 before:border-edge before:bg-transparent`,
  you: `${PIN} before:size-3 before:rounded-full before:bg-quiet`,
  waits: `${PIN} breathes before:size-3 before:rounded-full before:bg-tap`,
  ok: `${PIN} text-ok before:hidden`,
  found: `${PIN} before:size-3 before:rounded-full before:bg-warn`,
  runs: `${PIN} breathes before:size-3 before:rounded-full before:border-2 before:border-note before:bg-transparent`,
  commit: `${PIN} before:col-start-1 before:row-start-1 before:size-5 before:rounded-face before:border-2 before:border-ink before:bg-transparent after:col-start-1 after:row-start-1 after:size-2 after:rounded-sm after:bg-ink data-[tone=ok]:before:border-ok data-[tone=ok]:after:bg-ok data-[tone=warn]:before:border-warn data-[tone=warn]:after:bg-warn`,
};
export const thread =
  "thread absolute top-6 bottom-0 left-thread w-px bg-edge group-last/moment:hidden group-data-[last]/moment:hidden";
export const entry = "entry flex min-w-0 items-baseline gap-4";
/** The title of an event's line: the agent's in the quiet ink, the person's in the ink. */
export const entryTitle =
  "min-w-0 flex-1 wrap-anywhere text-quiet group-[.you]/moment:font-medium group-[.you]/moment:text-ink group-[.ok]/moment:text-ink";
export const when = "when ml-auto flex-none text-small whitespace-nowrap text-note tabular-nums";
/** When a matter's heading is the title, its time stands at the far end of that line. */
export const whenMatter = `${when} absolute top-1 right-0`;
/** What happened, as one quiet line, shut under an earlier commit. */
export const event =
  "event relative flex items-start gap-3 text-quiet [.event+&]:-mt-1 [&>span]:min-w-0 [&>span]:wrap-anywhere";
export const nay = "nay mt-2 size-2 flex-none rounded-full border border-edge";
export const nayYou = "nay you mt-2 size-2 flex-none rounded-full bg-quiet";

/** The short hash: seven letters of the mono's even widths. */
export const hash = "hash mr-3 font-mono font-medium text-ink tabular-nums";
/** What the commit did, after its hash: a data set's name in the mono. */
export const did = "text-ink [&_q]:font-mono";
export const nodeTitle = "min-w-0 flex-1 wrap-anywhere";
/** An earlier commit's line opens what more there is to it: its words keep their ink. */
export const nodeFold = `${FOLD} block min-h-0 w-full text-left font-inherit text-inherit ${HIT}`;
/** Under the line: the proof, then what more there is. */
export const nodeBody = "grid gap-3 pt-1";
export const nodeMore = "grid gap-4";
/**
 * A model's commits, ruled as a repository's list: a fine rule under each row, no thread. What
 * waits and what runs at its head is one tinted block, with one time, its first line's.
 */
export const commitList =
  "history bare commit-list grid grid-cols-1 [&>.moment]:flex [&>.moment]:min-h-12 [&>.moment]:flex-col [&>.moment]:justify-center [&>.moment]:rounded-none [&>.moment]:border-b [&>.moment]:border-b-edge-soft [&>.moment]:pt-0 [&>.moment]:pr-4 [&>.moment]:pb-0 [&>.moment]:pl-12 [&>.moment]:transition-colors [&>.moment:hover]:bg-hover [&>.moment:last-child]:border-b-0 [&>.moment>.by]:hidden [&>.moment>.pin]:top-3 [&>.moment>.pin]:left-4 [&>.moment>.thread]:hidden [&>.moment.live]:justify-start [&>.moment.live]:bg-muted [&>.moment.live]:pt-3 [&>.moment.live]:pb-4 [&>.moment.live:hover]:bg-muted [&>.moment.live:has(+.moment.live)]:border-b-0 [&>.moment.live:has(+.moment.live)]:pb-0 [&>.moment.live+.moment.live_.when]:hidden";
/** The line under a list that says what to do next: the scale's room above it. */
export const nextStep = "hint mt-6 text-quiet";
/** The same, kept to one line. */
export const nextStepLine = "hint mt-6 truncate text-quiet";
/**
 * A commit row's status, between what it did and its time: how its tests went, and more. Its
 * column holds what the list needs: one pill, or two where a row of the list has two (how its
 * tests went, and reverted), so the pills stand aligned down the list and no room stands empty;
 * it grows past that rather than run into the time, and what it did gives way first.
 */
export const rowStatus =
  "row-status flex min-w-40 flex-none items-center gap-2 text-small text-quiet tabular-nums [.commit-list:has(.row-status>:nth-child(2))_&]:min-w-status";
/** A commit row's time: its own column at the right, aligned down the list. */
export const whenRow =
  "when w-24 flex-none text-right text-small whitespace-nowrap text-note tabular-nums";
/** A commit row's line: one target, its full width, at least 32 high. */
export const rowTitle = "block min-w-0";
const ROW_LINE = "flex h-12 w-full min-w-0 items-center gap-4 text-left";
/** A row's sentence: hash, words, tags and the turning mark on one line, the words cut short. */
export const rowSentence = "flex min-w-0 flex-1 items-center";
export const rowDid = "min-w-0 truncate font-medium";
export const rowLine = ROW_LINE;
export const rowTrigger = `fold group/fold ${ROW_LINE} rounded-sm font-inherit text-inherit transition-colors hover:text-ink active:text-ink [&:hover_.did]:underline`;
/** A commit's whole hash, and a recipe's: the mono, broken anywhere. */
export const fullHash = "font-mono text-small wrap-anywhere";
/** What a machine names, inside a sentence: a revision, a data set, a file. */
export const named = "font-mono wrap-anywhere";
/** A commit's sentence where it leads to the commit: ink, underlined under the pointer. */
export const rowLink = "text-ink hover:underline";
/** Whom a line of how a change went is from. */
export const lineWho = "font-medium text-ink";
/** A tag on a commit's row: a small word after what it did. */
export const tag = "ml-3 text-small font-medium text-quiet";
/** A commit opened under its row: its five things, then one fold of details. */
export const rowOpen = "grid gap-4 -mr-4 -ml-12 border-t border-t-edge-soft py-4 pr-4 pl-12";
/**
 * What an opened commit says, as labelled rows: a label column of 136, each value up to 70
 * letters, the diff of before and after the value's whole width. One column in a narrow window.
 */
export const commitPairs =
  "grid grid-cols-[8.5rem_minmax(0,70ch)] items-baseline gap-x-4 gap-y-3 narrow:grid-cols-1";
export const commitName = "text-small font-medium text-note";
export const commitValue = "min-w-0 wrap-anywhere";
/** An opened commit's room while its record arrives: still, about its own height. */
export const openedWaits = "block min-h-60";
export const proof =
  "proof flex flex-wrap items-center gap-x-6 gap-y-1 text-small text-quiet tabular-nums";
export const proofSmall = `${proof} text-small`;
export const proofItem = "inline-flex items-center gap-1 whitespace-nowrap";
export const proofMark: Record<"ok" | "warn" | "back", string> = {
  ok: "text-ok",
  warn: "text-warn",
  back: "text-note",
};
/** Blue: it waits for the person. */
export const proofDot =
  "dot inline-block size-2 flex-none rounded-full bg-tap forced-colors:forced-color-adjust-none";
/** A ring: work runs on it. */
export const proofRing = "dot inline-block size-2 flex-none rounded-full box-edge-strong";
/** The column of a model's mark in the list, level with its name. */
export const listMark = "grid h-6 w-4 flex-none place-items-center";
/** The folds under a commit, in one row; each opens under the row, not inside it. */
export const folds = "folds flex flex-wrap items-center gap-x-6 gap-y-2";
export const foldIn = "contents";
export const foldRow = `${FOLD} inline-flex min-h-0 text-small font-medium text-quiet ${HIT}`;
export const foldPanel = "order-1 basis-full";
export const story = "story relative grid min-w-0 gap-4 wide:col-span-8";

// ---------------------------------------------------------------------------------------
// Models: the list, in two columns where there is room, and the picked one's history beneath.

/**
 * Models on the one grid (the owner's word, 2026-12-02: the model's page "too big"): the list
 * as plain lines of ink in the first three columns, in view under the bar, and the picked
 * model's history on the other nine.
 */
/**
 * The list of models, as repositories: a panel for each owner, its head row naming the owner (or
 * how many models there are, where there is one owner), one ruled row a model.
 */
export const repos = "repos grid gap-6";
export const repoList = "grid";
/** One repository: its mark, its name and where it comes from, its counts, its last change. */
export const repo =
  "repo flex min-w-0 items-baseline gap-4 border-b border-b-edge-soft px-4 py-3 font-plain text-ink transition-colors hover:bg-hover hover:text-ink active:text-ink [li:last-child>&]:border-b-0 [&:hover_.repo-name]:underline coarse:min-h-11";
export const repoName = "repo-name flex min-w-0 flex-1 items-baseline gap-3";
export const repoFrom = "min-w-0 truncate text-small text-note";
export const repoSays = "flex-none text-small text-quiet tabular-nums";
/**
 * A model's page, as a code host's repository page: its header (the name and one sentence),
 * 24 above a main column and, at its right, an About column of 296, 24 apart; below 1,012 wide
 * the About column stands under the header.
 */
export const repoPage = "page grid content-start gap-6";
/** The header holds its room (the name's line and the sentence's) while the records arrive. */
export const repoHead = "repo-head grid min-h-20 content-start gap-2";
export const repoHeadWaits = "block min-h-20";
/** The one sentence of how a model stands, under its name. */
export const repoStands = "max-w-read text-quiet";
export const repoBody = "grid min-w-0 items-start gap-6 beside:grid-cols-[minmax(0,1fr)_18.5rem]";
/** The About column: its heading, then its labelled rows. */
export const repoAboutPane =
  "repo-about grid min-w-0 content-start gap-3 beside:col-start-2 beside:row-start-1";
export const aboutTitle = "text-body font-strong text-ink";
/** Label and value on one row where both are short; a long value under its label. */
export const aboutRows =
  "grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4 gap-y-2 text-small";
export const aboutName = "font-medium text-note";
export const aboutValue = "min-w-0 wrap-anywhere text-ink tabular-nums";
export const aboutNameWide = `${aboutName} col-span-full mt-2`;
export const aboutValueWide = `${aboutValue} col-span-full`;
/** "at" and its revision's chip, kept on one line. */
export const aboutAt = "whitespace-nowrap";
export const aboutTags = "col-span-full flex flex-wrap gap-2";
export const aboutTag = "inline-flex items-center gap-1";
export const repoTitle = "min-w-0 font-mono text-title font-strong wrap-anywhere text-ink";
/** A model's name in the list: the mono, at the body's size. */
export const repoModel = "min-w-0 truncate font-mono text-body";
/** The main column: the tabs, 16 above what the tab shows. */
export const repoTabs =
  "repo-tabs grid min-w-0 grid-cols-1 content-start gap-4 beside:col-start-1 beside:row-start-1";
/** A model's tabs, on a soft rule across the content width, as a code host's are. */
export const repoTabList = `${tabs} border-b border-b-edge-soft`;
export const repoPart = "grid max-w-read gap-6";
/** A tab of a model's page that is a list, across the content width as its commits are. */
export const repoPartList = "grid gap-6";
/** A panel's head: what stands at its right end. */
export const panelHeadEnd = "ml-auto flex items-center gap-2";
/** The audit's verdict over its record: green where every hash holds. */
export const holdsHead =
  "holds-head flex items-start gap-3 border-b border-b-edge-soft bg-ok-pale px-4 py-3 text-ink";
/** The audit's rows: each report shared, or that none is, under the panel's head. */
export const auditRows = "grid";
export const auditRow = "panel-row border-b border-b-edge-soft px-4 py-3 text-ink";
export const holdsBannerTitle = "font-medium text-ok";
/** A tag's name where tags are listed. */
export const tagName = "font-medium text-ink";
export const holds = "holds contents";
export const modelName = "min-w-0 truncate font-mono";
export const modelSaysYou = "you text-small font-medium text-tap";
export const modelSaysLook = "look text-small font-medium text-warn";

/** The picked model: its head, then its history and, beside it, what runs for it. */
export const opened = `opened ${grid12} gap-y-8`;
export const aside =
  "aside grid min-w-0 content-start gap-2 wide:sticky wide:top-scroll wide:col-span-4 wide:col-start-9";
export const asideName = "text-small text-note";
export const gpuLine = "flex items-start gap-2 text-quiet";
export const gpuDot = "breathes mt-2 size-2 flex-none rounded-full bg-note";

// ---------------------------------------------------------------------------------------
// Home: what needs the person now.

/**
 * Home on the whole grid, from the top of the page: what waits on five columns, the latest
 * changes on the other seven.
 */
export const homeView = `home ${grid12} items-start gap-y-16`;
export const homeWaits = "grid min-w-0 content-start gap-8 wide:col-span-5";
export const homeLatest = "grid min-w-0 content-start gap-4 wide:col-span-7 wide:col-start-6";
export const homeTitle = "text-title font-strong tracking-head text-ink";
/** With nothing waiting: the one line to say next, in the person's own words. */
export const homeNext = "grid gap-2";
export const homeSay = "text-ink";
/** One line while work runs on a model: its dot, its name, what it is doing. */
export const homeWorking = "flex items-center gap-3 text-quiet";
/** The latest changes: one panel, its head row named, one ruled row a change. */
export const homeChanges = "grid min-w-0 grid-cols-1";
export const homeChange =
  "home-change grid min-w-0 grid-cols-1 gap-2 border-b border-b-edge-soft px-4 py-4 last:border-b-0";
export const partWhen = "ml-auto text-small whitespace-nowrap text-note tabular-nums";
export const homeAsked = "grid gap-6";
/** What waits on a model: a panel, the model named in its head row, the question beneath. */
export const homeOneAsked =
  "panel grid min-w-0 grid-cols-1 overflow-hidden rounded-lg border border-edge-soft bg-canvas";
/** The name of the model a part is about: in the mono, a way to its history, in the ink. */
export const modelRef = "flex flex-wrap items-baseline gap-x-3";
export const modelRefName = "font-mono font-medium text-ink hover:underline";
export const modelRefFrom = "text-small text-note";

// ---------------------------------------------------------------------------------------
// The sign-in: the north, and beside it a change as the window tells it.

export const landing = `landing ${grid12} items-start gap-y-16 pb-12`;
export const landingSay =
  "min-w-0 wide:col-span-5 grid content-start justify-items-start gap-8 wide:pt-8";
/** The picture of a model's page, beside the north: the other seven columns. */
export const hero = "m-0 min-w-0 wide:col-span-7";
/** The three steps, and the three values: three columns each, under a fine rule. */
export const steps = `steps ${grid12} gap-y-8 border-t border-t-edge-soft py-12`;
export const values = `values ${grid12} gap-y-8 border-t border-t-edge-soft py-12`;
export const landingStep = "grid min-w-0 content-start gap-2 wide:col-span-4";
/** The headline with its small line over it: the north, said once. */
export const northWith = "grid gap-2";
export const kicker = "text-small font-strong text-quiet";
export const north = "text-hero font-strong tracking-hero text-ink";
export const lede = "max-w-read text-lead text-quiet";
/** The lead in two short paragraphs: the pain, then the outcome. */
export const ledeWith = "grid gap-4";
export const cta = "grid justify-items-start gap-4";
export const ctaSays = "max-w-read text-small text-note";
export const kinds = "kinds col-span-full max-w-read text-small text-note";
/** The landing page: the first screen, then its parts under it, parted by room and a rule. */
export const landingPage = "grid";
/** A way to sign in: the button, and what is said under it. */
export const signIn = "grid justify-items-start gap-4";
/** The sign-in page: its head in the first half, the way to sign in in the second, centred in the view. */
export const signInPage = `${grid12} content-start items-start gap-y-8`;
export const signInHead = HALF;
export const signInWay = `${HALF_SECOND} grid justify-items-start gap-4`;
/**
 * The offer: its heading and that it is yours, then the three tiers as three panels, the
 * page's one place with cards, because a tier is picked (the owner's word, 2026-12-02): four
 * columns each, the same height, a fine edge and the medium corner, the same room on every
 * side, no ground and no shadow, each built alike. Team, the fullest, has its edge in the ink
 * and one short line over its list, and no badge. Under them, on the content's edge, what holds
 * until they open. One above the other below the grid's width.
 */
export const pricing = `pricing ${grid12} gap-y-8 border-t border-t-edge-soft py-12`;
export const pricingHead = "col-span-full grid max-w-read gap-2";
export const pricingTitle = "text-lead font-strong text-ink";
/** A tier: a panel, its name in a head row, what it gives beneath; the fullest a firm edge. */
const PANEL =
  "tier grid min-w-0 content-start gap-4 overflow-hidden rounded-lg border bg-canvas pb-8 wide:col-span-4 [&>*:not(:first-child)]:px-6";
export const tier = `${PANEL} border-edge-soft`;
export const tierFullest = `${PANEL} border-edge`;
/** Its name, and beside it on the same line whether it is coming soon: the panels stay level. */
export const tierHead =
  "flex min-h-11 items-baseline gap-3 border-b border-b-edge-soft bg-muted px-6 py-3";
export const tierPrice = "text-lead text-ink";
export const tierLead = "text-small font-strong text-ink";
export const tierGives = "grid gap-2 text-small text-quiet";
export const pricingAfter = "col-span-full max-w-read text-small text-note";
/**
 * The page's end, one part of two halves sharing a top line: the closing call at the left, where
 * the name comes from at the right, on the reading measure.
 */
export const closing = `closing ${grid12} items-start gap-y-16 border-t border-t-edge-soft py-12`;
export const closingCall = `${HALF} grid justify-items-start content-start gap-4`;
export const closingName = `${HALF_SECOND} grid max-w-read content-start gap-2`;
export const closingTitle = "text-lead font-strong text-ink";
/**
 * The page's last line, part of the page and not a bar of the window: a fine rule over the
 * small lockup at the left and plain links in a note's ink at the right.
 */
export const foot =
  "foot flex flex-wrap items-center justify-between gap-x-8 gap-y-4 border-t border-t-edge-soft py-8";
export const footHome = "flex items-center rounded-sm text-ink hover:no-underline";
export const footLinks =
  "flex flex-wrap items-center gap-x-8 gap-y-2 text-small text-note [&_a]:text-note [&_a:hover]:text-ink";
/** A screenshot of the window: its own width, and a soft edge so it keeps to itself. */
export const shot = "shot block h-auto w-full rounded-lg border border-edge-soft";
/** A thing handed over: what it is, and the sentence that asks for it. */
export const handed = "grid min-w-0 flex-1 gap-3";
export const handedSay = "text-ink";

/** A change report: its commit, as its node says it, the page's one heading under the name. */
export const reportTitle = "text-lead font-strong text-ink [&_q]:font-mono";
/** One test of a report: its verdict in a column, then its sentence and the reason. */
export const reportTest = "grid grid-cols-[6rem_minmax(0,1fr)] items-baseline gap-x-4";

// ---------------------------------------------------------------------------------------
// A code host's devices (the owner's word, 2026-12-03): panels on the canvas, pills, chips,
// counters, the box of before and after. No shadow anywhere: a panel is its ground and its
// soft edge. Each colour keeps its one meaning.

/** A panel: a list, or what belongs together. Its soft edge, a corner of 8, its own ground. */
export const panel =
  "panel grid min-w-0 grid-cols-1 overflow-hidden rounded-lg border border-edge-soft bg-canvas";
/** A panel's first row, tinted: the list's name and counts, and how it stands at the right. */
export const panelHead =
  "panel-head flex min-h-11 min-w-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-b-edge-soft bg-muted px-4 py-2 text-small text-quiet";
/** One row of a panel's list: a divider under it, a ground under the pointer. */
export const panelRow =
  "panel-row min-w-0 border-b border-b-edge-soft px-4 transition-colors last:border-b-0 hover:bg-hover";
/** What opens in place inside a panel: a tinted inset under its row. */
export const panelInset = "panel-inset border-b border-b-edge-soft bg-muted px-4 py-4";
/** A panel's name in its head row. */
export const panelTitle = "text-small font-medium text-ink";
/** What a panel holds beneath its head row, with a row's room. */
export const panelBody = "grid min-w-0 gap-4 px-4 py-4";
/** What a panel says while it holds nothing yet. */
export const panelEmpty = "px-4 py-4 text-quiet";
/** A panel's last row: what began it, said quietly. */
export const panelFoot = "panel-foot flex min-h-11 items-center gap-3 px-4 text-small text-note";

const PILL =
  "pill inline-flex flex-none items-center gap-1 rounded-full px-2 text-small font-medium tabular-nums whitespace-nowrap";
/** A status: its word in its colour on that colour's pale ground. */
export const pill: Record<"ok" | "warn" | "tap" | "plain", string> = {
  ok: `${PILL} bg-ok-pale text-ok`,
  warn: `${PILL} bg-warn-pale text-warn`,
  tap: `${PILL} bg-tap-pale text-tap`,
  plain: `${PILL} bg-muted text-quiet`,
};
/** A tag (v1): a name, so a square chip with a soft edge. */
export const tagPill =
  "tag-pill inline-flex flex-none items-center gap-1 rounded-sm border border-edge-soft px-1 font-mono text-small text-quiet";
/**
 * A chip's ground and edge: the muted ground inside a soft edge, so that it reads as a chip on
 * every surface it sits on (the canvas and the muted are one tone in the light).
 */
const CHIP = "inline-flex flex-none items-center rounded-sm border border-edge-soft bg-muted px-1";
/** A hash, a revision, a machine's name: mono, in a chip, a corner of 4. */
export const chip = `chip ${CHIP} gap-1 font-mono text-small text-ink`;
/** A count beside a tab or a list's name: the same chip, held in room while it loads. */
export const counterWaits = `counter ${CHIP} invisible min-w-5 justify-center text-small tabular-nums`;
export const counter = `counter ${CHIP} min-w-5 justify-center text-small text-quiet tabular-nums`;
/** Before and after, as a code host shows a diff: one box, a row each. */
export const diffBox = "diff-box grid min-w-0 overflow-hidden rounded-lg border border-edge-soft";
const DIFF_ROW = "line grid grid-cols-[4rem_minmax(0,1fr)] items-baseline gap-3 px-3 py-2";
export const diffBefore = `${DIFF_ROW} goes border-b border-b-edge-soft bg-muted`;
/** After: pale green where its test passes, pale amber where it changed or failed. */
export const diffAfter: Record<"ok" | "warn" | "plain", string> = {
  ok: `${DIFF_ROW} comes bg-ok-pale`,
  warn: `${DIFF_ROW} comes bg-warn-pale`,
  plain: `${DIFF_ROW} comes bg-canvas`,
};
/** A row's label in the diff: what a machine names, so mono. */
export const diffLabel = "font-mono text-small text-note";

/** A commit row's hash: the chip, before what it did. */
export const rowHash = `${chip} hash mr-3 font-medium`;
/** A tab's icon and its count. */
export const tabGlyph = "flex-none";
/** A tag on a commit's row: the outlined pill. */
export const rowTag = `${tagPill} ml-3`;
/** A list of rows inside a panel: the soft divider, none under the last, a hover ground. */
export const panelList =
  "grid [&_.repo]:border-b-edge-soft [&_.repo]:px-4 [&_.repo:hover]:bg-hover [&>li:last-child_.repo]:border-b-0";
