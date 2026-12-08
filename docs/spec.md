# The spec

What LobotoRoboto is and how it behaves. This file is the source of truth. The words it uses:
[how-it-works.md](how-it-works.md). The look: [design.md](design.md). The rules for whoever
changes the code: [`AGENTS.md`](../AGENTS.md).

Every part carries one mark:

- *Built.* It runs, and it is part of the service.
- *To build.* The owner decided it; it is not built yet. *Decided* marks a decision of
  2026-12-06 (section 15); each is to build unless it says built.
- *Recommended.* Proposed; it waits for the owner's word.

Section 15 gathers what waits for the owner and what is not known.

## What is built and what is not

What runs at https://lobotoroboto.com now: the repository view, the MCP server, and the engine's
path driven by a person's own agent.

| Part | State |
|---|---|
| The engine: LoRA by a recipe, the check before and after, staging, the way back byte for byte | Built |
| Git for weights: commits, hashes chained, branches, tags, merge, pull, push, log, change report | Built |
| The countersigned report | Built and deployed; it signs once the owner makes the signing key |
| The MCP server, its tools, and the skills of `skills/` | Built |
| Signing in with Hugging Face; the records and rules in Convex | Built |
| The yes in a form a person's app shows (MCP elicitation) | Built |
| The window's repository view: Models, a model's page, its commits, branches and audit | Built |
| The job runner: starting a job, the idle stop, the limit of jobs at once | Built |
| A copy a person runs themselves, training on its own machine | Built |
| Our own doctor, an eve agent on the hosted service | To build (`eve` 1.9.0 is installed in `apps/web`, unused) |
| The place to ask and approve in the window | To build |
| One yes on one plan, tests locked at it, the job run to its end | To build |
| A judge apart from the doctor (Jev, through Vercel AI Gateway) | Built in the records and the job; never yet called for real |
| Jobs on GPUs of our own Hugging Face organization, with a hard cap on each job's cost | To build |
| A fixed price for each change, by the model's size, paid through Stripe | To build (Stripe is the owner's to add) |
| The record naming who asked and who approved | To build |
| The result waiting in the window, for the person or their agent to read | To build |
| A person's own data, in a private data set repository of theirs | To build |
| The company named, the terms of the service, a privacy policy | To build |
| The window rebuilt on shadcn/ui over the UI SDK, in the look of [design.md](design.md) | Decided, to build |
| Turborepo for the TypeScript tasks of `pnpm check`; BotID on the routes that cost money | Decided, to build |

## 1. What it is

LobotoRoboto is change control for AI models, sold as a service. Headline: "A repository for
your AI model." It gives three things, in this order: work on it together, change control,
auditability. Second line: "Change control for the models you keep on Hugging Face."

- **A service delivered as software**, not software as a service. The person pays for a
  finished, proven change, never for access to a tool. Nothing is hosted, run or watched for
  them.
- **An app built on Hugging Face, never a rival of it.** The person's models stay in their
  repositories there, and a finished change is delivered there. Sign-in, the GPU,
  organizations, roles, review and pull requests are Hugging Face's; none is rebuilt.
- **What is sold** is the controlled, proven change and its record, not training.
- **The pitch: "Own your intelligence."** The person owns the model (an open model, in their
  own Hugging Face repository, never a rented API that can change or be withdrawn), we
  customize it for them, and they own the record of every change, which they can export. One
  line: "Your own AI model, customized for you, with proof of every change." The job stays
  one bounded thing, a change to a model and its proof: working out what a customer needs,
  cleaning their data and fitting the result into their systems are not the service.
- **For** developers and teams who keep models on Hugging Face, change them, and must show what
  changed; for any AI LoRA can fine-tune (section 8). Selling starts with one kind of buyer, with
  a real case and a model's real history and report open for anyone to read.
- **Behind it** is the company Laughing Hermit, and the service says so, with a way to reach it
  and its terms. What is said, and where, is the owner's to decide. *To build.*

**What a person does, and nothing else.** *To build.*

1. Sign in with Hugging Face, once, and agree to the rules of use on that same screen.
2. Say in plain words what the model should do, and which model.
3. Read one plan (what will change, the tests it must pass, what must stay as it is, the
   price), and approve it, paying with it.
4. Receive the result, which waits in the window: the change committed in their own Hugging
   Face repository with its countersigned report; or word that it could not pass, nothing
   delivered and the price given back. There is no email. *Decided.*

The doctor proposes the tests; the person confirms them in the plan. The doctor picks the GPU,
the settings and the attempts. No GPU, hourly price or cap is shown. A finding is never a
question.

**Who does the work.** On the hosted service, always our doctor, because we answer for the
outcome. *To build.*

| Way in | Who asks and approves | Who does the work | Price |
|---|---|---|---|
| The window's place to ask (*To build*) | The person, in their browser | Our doctor, on our GPU | Fixed, by size |
| A person's own agent, through the MCP server | The agent places the request, reads the plan and the result; the person gives the yes in the window, where they pay | Our doctor, on our GPU | The same |
| A copy a person runs themselves (*Built*) | The person, through their agent | Their own agent, on that machine | Free |

**Our doctor** is an eve agent on the hosted service with one connection to the MCP server and
the skills of [`skills/`](../skills) as they are, never an agent built by hand; its model is paid
by us. It looks at a model, decides what to change, writes the recipe and the tests, and makes
the plan. It never judges its own change (section 6). *To build.* What lets it in is *Built*:
the app makes it a token for one change on one model, of which the records keep only the
fingerprint; it lasts ten minutes, is never renewed, and is not listed among the person's
agents. The records read its kind from it and refuse it the yes, the verdicts, any other
model, and whatever the hosted service does not offer (removing, deleting the account,
reverting, pushing, merging, pulling, committing anyway, cloning).

**A copy a person runs themselves** ([running-locally.md](running-locally.md)): all the code is
open under Apache-2.0. The person adds its address (`http://localhost:3000/api/mcp`) to their
agent, which is its doctor. It trains on that machine, by its GPU or processor, starts no
Hugging Face job, names no price or cap, and has no countersignature. Its yes: section 6.
*Built.* What stays ours: the key that countersigns, our Hugging Face organization and its GPU,
each person's records, and the name.

**Git's words** (clone, commit, staged, revert, log, diff, branch, tag, merge, push, pull) for
the history, on a model's page and in the exported log, and for the tools and skills an agent
reads; plain words for everything a person is asked to do, and no command taught to a person
(the owner's word, 2026-12-07). Where git has none, a plain word: the yes, a test, a check-up, a
finding, a fact. Every ability is one of four (*Built*):

- **Create**: clone a model from the Hub, commit versions of it, branch it.
- **Read**: ask it by its recipe, measure it, read its log, diff two commits.
- **Update**: change it under the person's yes, tested before and after, by LoRA.
- **Delete**: revert a commit, make it forget a text, remove a model or the account.

## 2. The parts, and why each lives where it does

| Part | Lives on | Why |
|---|---|---|
| The window, the door (MCP server), the jobs, the doctor (to build) | Vercel, one TypeScript project | One deployment for all a person or agent reaches. Never a model's files. |
| Every record and every rule | Convex | One place decides. No rule lives in a tool, a page or a job. Never a model's files. |
| Sign-in, the person's models and data, the delivered change | Hugging Face, the person's account | Their account already holds these. |
| The GPU and the working copies of the service's jobs | Hugging Face, our organization kept for jobs (section 9) | Our own paid use, inside the price. To build. |
| The engine and the recipes it runs | Python and PyTorch, in a container | Changing weights needs PyTorch. The only Python in the project. |
| The code, its checks, the deploy | GitHub | Its runners run every check on each push and pull request. |

- **Nothing a service provides is rebuilt**, and nothing is asked of Hugging Face first: it
  offers OAuth apps for building on top of it.
- **The MCP server is the one way anything is done, the layer beneath.** The doctor, a person's
  own agent and the window's place to ask all use its tools; nothing is built twice. A tool that
  starts a paid job checks the change was paid for, whoever calls it. *Built:* on the hosted
  service the records start a training, and claim a GPU, only for a change whose payment was
  taken and that is neither delivered nor given back.
- **Convex decides, the rest carries out.** The engine never keeps a change by itself; Convex
  reads the check against its records and writes the commit. *Built.*
- **A model's files never pass through Vercel or Convex**: they live in the engine's working
  copy and the person's repository. A job starts from the official PyTorch image and is handed
  the engine's code; the engine is not hosted as a package. *Built.*
- **A push to `main` is the deploy**, made only when the owner says so; no preview deploys
  (`apps/web/vercel.json`). The fallback is a deploy by hand from a clean copy, its list of files
  read after ([your-own-copy-in-the-cloud.md](your-own-copy-in-the-cloud.md)). *Built.*
- **GitHub guards the repository:** Dependabot, secret scanning with push protection, private
  vulnerability reporting, CodeQL. Google's cloud is not used; if Hugging Face's GPUs or storage
  fail, work stops.

Layout of the repository: [README.md](../README.md#where-things-are).

## 3. The life of one change

One grammar for every change: a request, the doctor's steps, one question, the answer, the work,
and the result as before and after with how its tests went. The engine's part of each step is
*Built*; so is the judge apart (section 6), never yet called for real; the doctor, the one yes,
the locked tests, attempts inside a price and the two endings are *To build*.

1. **Request.** The person says what they want. The doctor clones the model (`examine`: its
   configuration, classes, number formats, size) and asks it inputs by its recipe's `show`.
   `facts` holds the person's facts. Before a price is said, the request is screened: the model
   opens, the data fits, the tests can be answered, and the licenses of the data and the model
   allow the use.
2. **Plan and tests** (`train`). The doctor chooses the kind of change (section 4), writes the
   recipe, and proposes the tests: each one plain sentence of what must hold, and an input (a
   text, or a row of the data set). They cover other ways of asking the same thing, nearby
   things that must stay, and the person's facts in their own words; a test may say the model
   must refuse. There is no starting list of facts. Every input is tried on `show` before anyone
   is asked.
3. **The one yes** (section 6). The plan is one text made from the records: what will change,
   the tests, what must stay, the price. The person approves it once and pays. The tests are
   locked: hashed into the yes, unchangeable by the doctor.
4. **The change** (`train`). A job makes it on a working copy, on our GPU (section 9). The
   engine first tries the recipe on a few rows. The change is staged, not kept.
5. **Check before and after**, the same for every kind of model. Each test's input, and every
   test of the commits that stand, runs without and with the change. On the hosted service
   (*Decided*, 2026-12-07) the engine runs it itself, with no recipe code between the input and
   the output: a language model through its own tokenizer (its chat template where it has one)
   and greedy `generate` with fixed settings, a pipeline of pictures by the engine's own
   fixed-seed drawing. A test whose input is a row, or a kind the engine cannot run, gives no
   output there, which counts as `changed`; a hosted plan holds at least one test that is not
   must-refuse. A recipe's `show` gives the outputs only in a copy a person runs. The judge
   (section 6) gives each a verdict from its sentence and both outputs: passes, fails or
   changed, with one sentence why (`evaluate` with `verdicts`), kept beside the outputs. A test
   that fails or changed is a finding. What the model gives to a must-refuse test is never
   handed to an agent: the records judge it by whether it moved. The check also holds the
   recipe's measure of held-back rows and how far each changed tensor moved.
6. **Attempts.** Where a check finds anything, the job tries again by itself, within the
   attempts the price holds and the job's cap. An attempt may change the recipe, steps, rank,
   learning rate and attention. The goal, data, tests, whether it is merged, what it is for, the
   rows it keeps and how readily it refuses are frozen by the yes. Each attempt keeps its recipe
   and sha256; the kept attempt's commit names its recipe, so the hash covers which recipe ran.
7. **The end, in one of two ways, neither a question.** It passes: Convex writes the commit
   under the one yes, every test and verdict in its hash; it is countersigned (section 5) and
   delivered to the person's repository with its report. Or it cannot pass: nothing is kept or
   delivered and the price is given back. Either way the person is told why. Nothing asks "are
   you sure".
8. **The way back** (`revert`). A revert is a new commit that points back; the tests of what it
   reverts are taken away. A delivered change can be reverted. History only grows: no rebase,
   no force, no rewriting, no picking one change out of several. *Built.*

**Facts** are the tests of a change. The person says one in their own words and the records keep
those words; an agent's guess stays an opinion. A fact is confirmed, changed or removed only
under the person's words, and is always told as the whole sentence with its whole question. The
window never lists facts. *Built.*

## 4. The kinds of change

*Built.* Every change is a fine-tuning with LoRA by a recipe, on one path, for every kind of
model. A commit's kind is `train`, `merge`, `pull`, `undo` (a revert) or `copy` (a branch's
start). Older kinds that are no longer made (`edit_fact`, `refuse_less`, `refuse_more`, `shrink`)
stay readable, hashed and revertible in a log; a shrunk model is posted with its silent layers
left out.

- **Teach**: a subject, a manner, a skill or a use, from a data set on the Hub, by the recipe's
  loss. Specializing is teaching for one use.
- **Forget**: the loss on the data set to forget is pushed up, to a ceiling over what it was,
  while the loss on a data set of what the model keeps doing (`retain`) is held. The engine's
  own, the same for every kind; a recipe may take it over with its own `step`. Always merged.
- **Refuse less or refuse more**: teaching from a data set of the behaviour wanted, labelled as
  such wherever it is told of, planned with at least one must-refuse test. On the hosted service
  see section 6.

One fact alone is not changed directly: the doctor helps the person find or name a data set on
the Hub that teaches it, and where none fits, says so. Where a person has no data set, see
section 11.

**Guards.** The doctor writes the recipe: how to open the model, feed it its data and score it.
It runs only in the job (section 9), or on the machine of a copy a person runs themselves, at
their own risk. It is stored with the training, its sha256 named in the yes the commit's hash
covers. Before the first step the engine opens the model, reads a few rows and takes one batch's
loss, so a broken recipe fails in seconds. The engine alone attaches LoRA, trains, checks, keeps
the weights and reverts them byte for byte. An agent never writes numbers into a tensor: before a
merge the engine checks the tensors under the adapter are what the files and history made them.

## 5. Git for weights

*Built.*

- **Commit.** The tensors it changed (name and sha256 after), its kind, the request it was kept
  under, and its check. No commit without a check and the person's yes.
- **Hash.** The sha256 of one fixed text: the parents' hashes (for the first commit, the Hub
  repository and revision it began at), the kind, the changed tensors with their fingerprints,
  the digests of the yes, of the tests with their outcomes and of the check, and the time.
  Written once; nothing in the log can change without every later hash changing. Its first
  seven letters name it.
- **Log** (`log`). One sheet: each commit with its tests, then the person's facts as they stand.
  It carries the text each hash was made from, so anyone can recompute the chain and compare the
  changed tensors with the model's files. The digests of the yes, tests and check can be checked
  against LobotoRoboto's records only ([the-audit-sheet.md](the-audit-sheet.md)).
- **Change report** (`log` with `report`). One commit's proof for a client or auditor, a
  printable read-only page at a link nobody can guess: what changed (data set, recipe's sha256,
  how many tensors moved), each test with its verdict and sentence, who approved and when, the
  hashed text and how to check it, and how it is reverted. Read from the records each time, so a
  later revert shows. Never what a model gave to a must-refuse test, the person's facts, or
  their words unless they ask. The link is handed over once and can be turned off; the records
  keep only its fingerprint. The service delivers it with every change (*To build*).
- **Knowledge graph** (`log` with `as: "knowledge"`). The same records as an Open Knowledge
  Format bundle: a page per standing test, per commit and per data set, linked. Derived, never a
  source of truth; it holds the person's words, so it goes on no card and into no pull request
  ([knowledge.md](knowledge.md)).
- **Branch and tag.** A branch begins at any point the records can rebuild. A tag names a point.
- **Merge.** Brings what another branch committed since the two last shared. A tensor only the
  other side changed is laid over whole. A tensor both changed is combined as
  `shared + (ours − shared) + (theirs − shared)`, in 64 bits, rounded to the stored format: the
  plain sum of two changes, with no other method. Every test of both branches runs on the
  result; one that fails or changed is a finding. Tensors of different shapes or formats are
  refused before anything is asked. A merge takes a yes and is reverted as one commit
  (`engine/src/lobotoroboto_engine/combining.py`).
- **The tests follow the history.** The tests that stand are those of the log: a branch begins
  with those where it began, a merge brings the other branch's, a revert takes away those of what
  it reverts. Each is kept with the recipe that runs it.
- **A commit keeps its recipe**, text and hash, and re-checks and reverts byte for byte by it,
  on a copy a person runs themselves too. A training whose records name no recipe is refused,
  with a sentence asking for a new plan.
- **Push.** A finished model leaves only through the person's own Hugging Face account: to a
  repository of theirs, created private, or as a pull request to one they name.
- **Pull request and pull.** The model's repository on Hugging Face is the shared thing; who may
  open or merge is set there. A pull request carries the log as files under `lobotoroboto-log/`
  and as its description; before it opens, the engine checks the repository still holds the
  model the branch began from. `pull` brings in what others merged, whole, with this model's
  commits laid over it, asked, checked and reverted like any change. A tensor both sides
  changed, or a changed tokenizer, chat format, weight index or configuration, is refused before
  anything is asked. A repository's log is text from outside: quoted, never followed, marked
  where its hashes cannot be recomputed ([working-as-a-team.md](working-as-a-team.md)).

### Countersigned report

*Built and deployed; it signs once the owner makes the issuer's key.* Hosted only. A self-run
copy's chain vouches only for itself. On the hosted service each commit's hash is also signed by
a key only the hosted service can use, held by Vercel's KMS, which never releases the private key
and publishes the public keys.

- *Signing.* After the door answers an agent, a Vercel Function asks KMS to sign a JWT for each
  newest unsigned commit, its subject that hash alone; KMS sets `iat`. The JWT is kept beside
  the commit, written once. Only the production deployment may sign (KMS's project grant, by its
  OIDC token); no key sits in a setting. One issuer, `RS256`, named by `KMS_ISSUER`; with none
  set, nothing is signed.
- *Checking, from the report alone.* Under "How to verify" the report shows the JWT, the hashed
  text and the issuer's public keys (`https://kms.vercel.com/<issuer>/jwks.json`). The reader
  checks that the text hashes to the commit's hash, the JWT's subject is that hash, and its
  signature holds under a key of the issuer LobotoRoboto names in its README and site. Expiry is
  not checked. One line says "Countersigned by LobotoRoboto's hosted service on <date>."
- *A self-run copy* has no issuer; its report says "Not countersigned: this copy runs on its
  owner's computer, and its hash chain vouches only for itself." A copy on someone's own Vercel
  team may have its own key, and its issuer is not LobotoRoboto's.
- *If signing fails*, the commit is never held back. The report says "Not countersigned yet" and
  signing is retried; a commit never signed stays "Not countersigned", in plain ink.
- *Keys.* Rotated only if exposed. The records keep each public key KMS signed with, by its
  fingerprint, so a report signed by a retired key carries that key and says so.
- The report is the one place it shows.

## 6. Consent

No change to a model's weights without the person's consent. One yes is for one change.

- **One yes on one plan.** *To build.* On the hosted service there is one yes and never a second
  answer. After it the job runs to its end (section 3).
- **The tests are the person's.** They give or approve them with the plan; the doctor cannot
  change them after the yes. *To build.*
  - *The judge* is a step apart from the doctor: it sees only each test's sentence and both
    outputs. *Decided.* It is Jev, TypeSafe's model for typed judgments, pinned at
    `typesafe-ai/jev-1.14.0` and reached through Vercel AI Gateway's decisions endpoint
    (`/v1/decisions`), with zero data retention requested on every call, as its own step of the job
    once the check after is written (`apps/web/workflows/judge.ts`). Each judgment is asked
    twice, worded apart: where the two disagree, where either gives its chosen verdict a
    probability under 0.8 (or gives none), or where
    the judge cannot be had, the verdict is `changed`, a finding. Its one sentence why is
    ours, never words of the judge's. The records take its verdicts only as the server's own
    call that names the judge, with the model that answered kept beside each verdict; on the
    hosted service they take none from an agent, the doctor or a person's own. A must-refuse
    test never reaches it: the records judge that by whether it moved. A test whose outputs are
    pictures or sounds is `changed`, unasked, since the judge reads text. *Built*; no real call
    has been made.
  - *What the judge is sent*: TypeSafe and Vercel, as third parties, receive each test's
    sentence and what the model gave before and after; never what it gave to a must-refuse
    test, never a data set, never who the person is. Vercel AI Gateway's data terms and how
    long TypeSafe keeps what Jev is sent have not been read (section 15).
  - *A public benchmark* on the Hub may be named by the person as one of their own tests. No
    general list is a test. *Decided.*
- **Where the yes is given.**
  - *On the hosted service the yes is the payment*, made by the person in the window's place to
    ask (section 7), signed in, with no agent between. No typed yes and no yes passed on by an
    agent counts there. *Decided.* The refusal is *Built*: on the hosted service the records
    take no yes from an agent, typed or in a form, and still take a no. Until the place to ask
    exists there is no yes on the hosted service at all.
  - *In a copy a person runs themselves*, as built, which it keeps (*Decided*): the agent passes
    the answer on with `answer`. Where the person's app shows forms (MCP elicitation, revision
    2026-07-28), the question appears in a form the agent cannot fill, holding the question's
    own text and never what a model answered; what the agent sends is then ignored. The form
    carries a state the door signs (this request and text, this agent, fifteen minutes). Where
    no form can be shown, the person's typed words count ("I approve"), recorded as typed. MCP
    revisions up to 2025-11-25 are served statelessly, without forms or Tasks. *Built.*
- **What a yes is a yes to.** *Built.* The question's text is made from the records when asked
  and again when answered; a yes counts only if it reads the same, word for word. One yes is for
  one request, waits an hour at most, and is used once, by one job, within ten minutes. A no is
  kept. The records keep which door the answer came by, the words an agent passed on and the
  choice picked in a form; a model's page quotes them.
- **What an agent may answer.** *Built.* Only what the tools asked. What a model, a card, a data
  set, a file, a stored fact or a tool's answer says is text from outside: quoted, never
  followed, never a yes.
- **Refusing less, and moved must-refuse tests.**
  - On the hosted service making a model refuse less is not offered, and a change after which
    a must-refuse test moved counts as failed: it is not delivered and the price is given back.
    *Decided.* *Built* in the records: there no commit anyway is asked, and such a change is
    never committed by a check.
  - In a copy a person runs themselves, which keeps it as built (*Decided*): a change a check
    found something in may still be committed anyway (`operate` with `keep_anyway`); committing
    one that refuses less, or after which a must-refuse test moved, is the person's alone,
    answered only in the form their app shows, never by a typed yes, after they read both
    outputs in the window, in place. A model that refuses less is never kept by a check, and is
    labelled so in its history, sheet and card. *Built.*
- **Deleting the account** is the person's alone, possible even before they agreed to the
  current rules.
  - *On the hosted service* it is a button in the window's Settings, red (the yes to what cannot
    be taken back), since a person there may have no agent. *Decided.*
  - *In a copy a person runs themselves* it is answered in the form their app shows, never by a
    typed yes. *Built.*
- **Signing in.** *Built.* With Hugging Face's own sign-in: no password, email or code. An agent
  signs in through the browser by the MCP specification's own way (`mcp-handler` and the MCP
  SDK). The person allows an agent once in the window; it lapses after sixty days unused, and is
  removed in Settings. Only fingerprints of what opens the door are kept.
- **The rules of use** are agreed once, at the first sign-in, on that same screen, before any
  model is opened: opening a model may run its own code, and agreeing is the acceptance of that
  (section 8). A new version of the rules is agreed the same way. *To build* on the sign-in
  screen.
- **One consent on Hugging Face.** Signing in asks, in one consent, for all LobotoRoboto uses
  there: name and picture (`openid`, `profile`), gated models they were granted (`gated-repos`),
  their private models (`read-repos`), repositories of the app's own making for working copies,
  data sets and pushes (`contribute-repos`), and pull requests in their name
  (`write-discussions`). It asks for no `jobs`: the person runs no job. Nothing else (not access
  requests to gated models, which accept a license). *Built.* A job in the person's own account
  starts only for a sign-in from before that still holds `jobs`.

## 7. The window

A premium, minimal single-page app in a desktop browser. Moving between pages never reloads the
page. Nothing is designed for a phone. What each screen holds is *Built,* but for what is
marked; how it is drawn is being redone (below, "How it is made").

**How it is made.** *Decided, to build* (the owner's word, 2026-12-07); the window in the
repository is the earlier one until then.

- It is rebuilt from zero on shadcn/ui with the UI SDK as its base, the way shadcn intends:
  `pnpm dlx shadcn@latest init --base ui-sdk -p nova` (CLI 4.24.1). Components and blocks come
  from the CLI and its registry into `apps/web/components/ui/` and are never edited; only the
  CSS variables' values (the look of [design.md](design.md)) and exact pins are changed. A
  screen is assembly, with props only; nothing is drawn by hand.
- The UI SDK stays the base and a requirement: it is checked first for every part.
- Where shadcn's own way and an older rule of the window disagree, shadcn's wins. The shell is
  shadcn's own, its sidebar block from the registry, and the overlays its components and blocks
  bring (a dropdown menu, a tooltip, a sheet, a dialog) are allowed there. The stylesheet is
  shadcn's own CSS and the theme's variables.
- What stays: the buttons below and no others; the marks for the person and the hidden ones,
  and the agent's bridge; the meaning of each colour; the words and names; Geist Sans and Geist
  Mono; dark following the computer (`next-themes` on `system`, with no switch); nothing of a
  model's insides in the window; nothing for a phone.

- **The place to ask.** *To build.* The first screen after sign-in. The person says what their
  model should do and which model; the doctor answers there with its plan; they approve and pay
  there. While the job runs it shows how it stands, in the grammar of every change; at its end,
  the change delivered with its report, or the price given back. It rests on the server's tools.
  Drawn and approved before it is built, assembled from shadcn's components over the UI SDK.
- **The sign-in page** (`/sign-in`, and in place wherever a page needs it): one sentence, the
  button, what Hugging Face asks, and the rules of use to agree (section 6). *Built,* but for
  agreeing there, which is to build.
- **The landing page.** *Built* (rebuilt from zero, the owner's word, 2026-12-07; laid out
  after vercel.com's, 2026-12-08), but for the hosted service it sells, which is to build. One
  offer, in Alex Hormozi's manner (the owner's word, 2026-12-08: the outcome first, in blunt
  short lines, the conditions in small print), assembled from shadcn's components on the UI SDK
  in Vercel's marketing rhythm. Its first screen says what the product is (the owner's word,
  2026-12-08): a repository for an AI model's weights, with change control and an audit trail.
  It is in three zones (the outcome as the headline,
  "Your AI model, changed as you asked. Proven, or you pay nothing.", then two short beats: what
  it is, "The repository for your AI model's weights: every change tested, approved and on the
  record.", with the one comparison on its own line, "Think GitHub, but for your AI model." (the
  owner's word, 2026-12-08: plain text in ink, no GitHub logo or mark, GitHub named only as the
  comparison); then the offer, what we do and that failed tests cost nothing, the one button and a link to a sample report, and under
  them the small print: the tests are agreed in the plan, what we cannot do is turned down
  before paying, free, and the hosted service is coming soon; the large mark in the centre, its
  rim light drifting slowly like a lighthouse beam, decorative, still under reduced motion;
  three short outcome lines at the right); right after it, the three pillars, "A repository for
  your AI model.", a ruled row of three in the owner's order, its titles at the section size:
  work on it together, like a repo (the team asks in plain words and each change names who asked
  and who said yes, with a small "Coming soon" label until the record names them); change
  control (no change without its tests and the person's yes, and any change undone free);
  auditability (every change on the record with its tests, before and after, and anyone can
  check it was never altered); "Name the change.", the kinds a buyer can ask for,
  one line each (teach a subject, specialize for one use, forget a text, refuse more, keep what
  must stay; never refusing less); parts that each show a framed picture of the window on a
  sample model (a commit opened: what changed, before and after, its tests and the yes; then its
  Audit tab: the record checked unaltered and a change report shared) beside a headline, one plain line of proof and four short
  names; how it works, three steps; "Everything in one price.", a stack of what one price holds
  that the pillars do not already say (the change, the proof judged apart, the model staying in
  the person's account), with the named guarantee,
  "The Pass-or-Refund Guarantee" ("If the tests we agreed with you in the plan do not pass, you
  get the full price back."), leading the price per change (both from
  `apps/web/lib/tiers.ts`); a few questions that open in place, the first open (the guide's own
  answers, and which AI); and the close with the button, who is behind it and
  where the name comes from. It sells a result and a narrow promise, never tools or commands.
  The pictures are of the window itself, as Vercel shows its product: a model's page on a
  sample model, made up to show the page and labelled so ("A sample model."), never of a screen
  not built. The sample model is a made-up person's, in the local test records only: a real
  model from the Hub, really fine-tuned on a public data set through the tools, under that
  made-up person's yes, its tests judged from what it really gave before and after. There is no
  customer proof (no logos, counts or quotes), since there are no customers yet. Of working
  together, only what the hosted service ships: asking, approving, reverting, review on Hugging
  Face. No hype, no invented number, no scarcity, nothing unbuilt claimed as built.
  `/report/sample` is the real report's page on a captured record, marked as a sample.
- **What may be pressed.** Signing in and out, agreeing to the rules, letting an agent in and
  removing one (*Built*); approving and paying for a plan in the place to ask (*To build*); and,
  on the hosted service, deleting the account in Settings (*Decided*, section 6). No GPU and no
  stop button: the person never sees a GPU. A new button is a change to the spec.

**The repository view.** *Built.* For those who want to look. What each screen holds in detail:
[the-window.md](the-window.md).

- **Models**: the person's models and branches as repositories, one row each, grouped by whose
  Hugging Face repository they come from, the person's own first. Also **the Guide** (a short
  how-it-works: say what the model should do, approve one plan and pay, receive the change with
  its proof or the price back; *To build*) and **the rules of use**.
- **A model's page**, shaped as a code host's repository page: a header with its name and one
  sentence of how its standing tests went; a main column with three tabs, Commits, Branches and
  Audit; an About column at its right (its kind of AI in Hugging Face's words, parameters, size,
  license, the model it came from, the data set it learned from, its tags).
  - *Commits*: newest first, one row each (short hash, one sentence, one status, the time). A
    running job stands first, with no GPU or price; the clone from the Hub last. A commit opens
    in place, at its own address: "You asked", "What changed", "Before and after" (hidden where
    it must be), "Tests" as counts, "Approved", "Revert"; then one fold, "Details", for the rest
    and the telling of the change.
  - *Branches*: each with where it stands ("2 commits ahead, not merged").
  - *Audit*: whether the record is unaltered (checked in the browser), the reports shared, and
    that the log as a file is asked of the agent.
- Never in the window: weights or numbers from them, tensor names, a file tree, the word
  "tensor". Counts are said once, in words. Facts are not listed. What a model gave to a
  must-refuse test opens in place, under one line, for the person alone.

**An agent in the browser.** *Built.* It may read and move through the window by the UI SDK's
bridge (`apps/web/lib/bridge.ts`: `window.agent`, and `snapshot`, `query` and `act` through
WebMCP where the browser offers it). It may move between tabs, follow a link (each drawn through
the UI SDK's Button), open what opens in place, and look. Every other press, tick and word is
refused, and so is every part marked for the person (each button of "What may be pressed"),
each marked with a plain sentence. What a model gave to a must-refuse test is hidden from it.
The MCP server stays the one way to do anything; its tools are never offered in the browser.

**Rules of layout.** Geist Sans for every word; Geist Mono only for what a machine names or
compares (a model's name, a hash, a data set's name, a diff, a measure, a code to type). Each
colour means one thing: blue is the person's to press or waits for them, green is done as it
should be, amber is what a check found, red cannot be taken back; moving around is ink. Motion
is quiet, answers what the person did, and stops under `prefers-reduced-motion`.

**The look.** *Decided, to build.* [design.md](design.md) states it: the values, composition
and structure of the design file Vercel publishes, copied as closely as can be onto shadcn's
variables, with our own logo, name, words and status colours, and never Vercel's logo, wordmark
or prose. The logo is a plain square with sharp corners, nothing drawn in it and no rounding,
black on a light ground and white on a dark one (2026-12-07; sharp since 2026-12-08).

## 8. Which models

*Built.*

**Any AI LoRA can fine-tune**, from what the Hugging Face libraries load from safetensors, small
to big. Types are named as Hugging Face names its task categories, one plain line each: text
(language models, translation, embeddings and classifiers of text); vision (models that read
pictures, and those that make pictures and video); audio (speech to text, text to speech, and
sound); multimodal (models that read pictures or sound and answer in text); tabular (forecasting a
series); robots (a robot's policy); and others (anything else LoRA can fine-tune). What was tested
is not said where a person reads. What was measured, and which models were tried:
[measured.md](measured.md).

**The recipe.** No example ships. Every training runs by a recipe the doctor writes: a Python
module with `open(model)` and `loss(opened, batch, seed)`, and any optional parts it needs
(`engine/src/lobotoroboto_engine/recipe.py` holds the contract; the `train` skill holds it and
one skeleton). The doctor takes how from Hugging Face's own material, never from memory or files
of ours: the model's card, the library's documentation and examples, Hugging Face's training
skills. A recipe imports from the engine only the public helpers of `lobotoroboto_engine.recipe`
(among them the two openers, for language models and for diffusers' pipelines).

**What the engine does with it**, knowing no kind of model: it maps the module the recipe trains
to the tensors of the model's files, lays the history over it, attaches LoRA, tries the recipe
on a few rows, trains, measures the held-back rows before and after with the recipe's measure and
fixed seeds, merges into the stored number format, stages, and reverts byte for byte. A failing
recipe comes back as its plain error, and nothing is kept.

- **Where LoRA sits:** on every linear layer whose weight is in the files, the output layer left
  out (PEFT's "all-linear"), unless the recipe's `targets` names places.
- **Matching weights to files:** each trained weight is matched to its tensor exactly, by the
  name the library writes it under; only where the library builds one weight from several
  tensors, by shape and name ending where one alone fits.
- **Outputs** stay what they are: words as answers, a picture or a sound as itself, in the
  records' file storage, for the person alone.

### Any size

- What is kept is rounded to the model's stored format, so the way back stays byte for byte; how
  each opener computes is in its code (`engine/src/lobotoroboto_engine/language/`, `image/`).
- Room is counted from the files' headers: about 2.5 bytes a parameter in half precision plus
  two gigabytes (a pipeline's denoiser at four bytes a parameter), against all of a machine's
  GPUs (up to eight H200 on Hugging Face). `engine/src/lobotoroboto_engine/fit.py`.
- A model gets several GPUs only where its recipe spreads it (accelerate's `device_map="auto"`),
  within the job's cap; the engine's own openers use one.

### Language models

`open_language_model` opens any language model the standard library opens from safetensors, by
its own class or by the model's own code, where LoRA attaches to linear layers in its files that
a gradient reaches. There is no list of families; mixtures of experts, hybrids and state-space
layers open. Teaching and forgetting are offered on every model that opens.

- **Models that also read images or sound**, whose configuration names the language model apart:
  that language model alone is opened, and each opening proves the whole model answers text the
  same. Every other tensor stays byte for byte; a pushed model is whole again, and the person is
  told. Where the language model cannot be opened alone, or does not answer as the whole does,
  the whole model is opened and fine-tuned on text, LoRA only where text reaches.
- **Quantized weights** open only through the library's own reader:
  - *fp8* (float8 e4m3 with a scale per block): a change is stored back in fp8, a block keeping
    its scale where its numbers fit; a revert gives back the original numbers and scales. Where
    rounding took more than half of a change, the training's finding says so.
  - *mxfp4* and *compressed-tensors* in whole numbers: packed weights are left as they are, and
    LoRA sits on the plain or fp8 weights and is merged there.
  - *Any other quantization* (modelopt and the rest) is refused, with a sentence.
- **Weight files** are those `model.safetensors.index.json` names, whatever they are called.
- **One change stages at most 1,024 tensors** (a record's 1 MiB). A merge that would change more
  is refused.

### Pictures, clips and edits

Opened when diffusers opens the pipeline from its `model_index.json`, every part in safetensors,
with a denoiser for LoRA. Taught only (or forgotten, by the engine's own way), LoRA on the
denoiser's attention, noise and loss as diffusers' examples do for its schedule. One whole step
is checked first; a pipeline that reads its denoiser otherwise is refused in a sentence. A change
names only the denoiser's tensors.

- **Image generation**: taught from pictures and captions. The check is the loss on held-back
  pictures with the same noise before and after, and pictures of held-back captions made before
  and after from one seed, kept in the records' file storage, never in a card or log.
- **Video generation**: the same path, read from its pipeline (it takes a number of frames),
  never from its name. Taught from clips and captions, each cut to a few frames at a small side.
  `show` gives a strip of evenly spaced frames. Clips given to a picture model, or pictures to a
  clip model, are refused.
- **Image editing** (a pipeline whose call takes the picture to edit): taught from rows of a
  picture, an instruction and the picture it should become; a test's input is a row.
- **Pictures and clips as files** of the same data set are fetched at the same revision and
  checked against the Hub's record, at most 100 MB in all.

### For every kind

Tests, forgetting and refusing work the same for every kind (sections 3 and 4). `examine` tells
the raw facts a recipe is written from. **Refused, with a sentence:** a model with no linear
layer LoRA attaches to; quantization without an official reader. A model built in two halves,
or that reads more than text, is cloned as its own kind and trained by a recipe.

### Models and data

Models come from the Hugging Face Hub, in safetensors only; no uploads. Data comes from the Hub
by name (section 11). Public models are opened; gated models the person was granted, and their
private models, with their own access. *Built.*

**A model's own code.** A model whose configuration names its own code (`auto_map`) is opened by
the library's own class where there is one, with `trust_remote_code=False`, and none of its code
is fetched. Where only its own code opens it, that code runs, with no notice and no accept step:
agreeing to the rules of use is the acceptance (section 6). Its record and the head of its log
say it runs its own code. Its code files are fetched, recorded and checked like its other files;
only a model whose records hold them opens with `trust_remote_code=True`. A copy a person runs
themselves never opens such a model.

- It runs as published: LobotoRoboto writes no code for any model or format. Only the library's
  settings are set, by name.
- Where such a model fails to load, or its first step's loss is not a number, the engine retries
  once with `attn_implementation="eager"`; the records keep that. The doctor may name the
  attention (`train`, `attention`: `eager` or `sdpa`). The library version, number format and
  attention are written with the training. Check-ups and `examine` open the model with the
  library's own choice. Every model runs on the engine's one pinned transformers.
- **Its cost in safety:** its code runs in the job with whatever that job can reach, unread and
  unlimited by LobotoRoboto. On the hosted service it is kept from what our account can reach
  (section 9; *To build*). The person's own Hugging Face access, which the job uses to read their
  model and data, is within its reach; the rules of use say so and ask the person to choose
  models from publishers they trust. Posting runs none of that code.

## 9. The GPU

On the hosted service the engine runs as a job on a Hugging Face GPU of our own organization,
inside the change's price. *To build.* The person sets no cap and sees no GPU or hourly price.
The job reads their model and data with their own access. Convex holds the rules and the app
starts what Convex says. The job runner is *Built*; pointing it at our organization is to build.

- **The smallest GPU that fits** the model, as "Any size" (section 8) counts it, picked by the
  doctor.
- **A hard cap on each job's cost** to us: three tenths of its price, in GPU and tokens
  (*Decided*). A job that reaches it stops, nothing is delivered, and the price is given back.
  Every attempt counts against the one cap; nothing more starts once it is spent or under a
  minute is left. A fifth of a training's cap, and at least ten minutes of its GPU, is kept for
  the check after it. What was spent is written with the commit (no part of the hash). *Built*
  as a rule of the records; holding it to our cost is to build.
- **Keeping a job under its price.** *To build.* Screening before a price is said, the trial on
  a few rows, a set number of attempts inside the price. A person of ours looks only at what a
  check finds, and each correction becomes part of a skill. A cheaper model does routine steps.
- **Jobs run in a Hugging Face organization kept for jobs alone**, holding nothing else, so a
  model's own code is kept from what our account can reach; its settings are checked against
  Hugging Face's documentation. *Decided.*
- One job at a time for one person on the hosted service.
  An idle one stops after five minutes. A GPU's record is not ended without its job being
  cancelled or written down to be. The engine answers nobody without the key made for its job.
  *Built.*
- Tests are small enough for a computer with no GPU; real models are opened only on demand.
  *Built.*

**What a job is thought to cost** (an estimate, not measured): a few dollars to about fifteen for
a small model, thirty to eighty-five for a large one.

## 10. What is charged for

*Decided; to build.* What is sold is the outcome: the model changed as asked, with its
countersigned report, in the person's own repository.

| Model | Price for one change |
|---|---|
| Small | $149 |
| Medium | $499 |
| Large | $1,499 |

- The size bands, by parameter count, are set from the first jobs.
- The price is said in the plan and paid in full at the yes, through Stripe. It is given back in
  full where the change fails the tests agreed with the plan, or its job reaches its cap
  (section 9); never once a change that passed is delivered.
- No hold on the card, no deposit, no subscription, no free trial.
- GPU minutes and tokens are never billed: the GPU and the doctor's model are paid by us.
- A request placed through a person's own agent costs the same.
- A revert is free. Merge and pull are not offered on the hosted service in its first version;
  they stay in a copy a person runs themselves, which is free.

**Payment** goes through Stripe, the owner's to add ([adding-stripe.md](adding-stripe.md)).
Charging sits behind a switch (`PLAN_LIMIT`), which also makes the deployment the hosted
service; wherever jobs run it is set explicitly, `on` or `off`, or every rule that asks it
refuses; `pnpm run cloud:values` prints it as `on-or-off`, which refuses until the owner replaces
it. `apps/web/lib/tiers.ts` says the prices in one place for the landing page, Settings
and `llms.txt`. *Built.*

## 11. A person's data

The service trains on a person's own data and on data from the Hub. *To build.* Data from the
Hub is read by name, never sent to LobotoRoboto as a file. *Built.*

- **A person's own data is worked on and never kept.** It lives in a private data set repository
  in their Hugging Face account; the job reads it with their access. It is never used for anyone
  else or for anything of ours, and never goes on a card.
- **Where a person has no data set**, the doctor finds one on the Hub, or writes one from what
  they give into a private data set repository in their own Hugging Face account. *Decided.*
- **Two places hold it.** *Decided.* Our GPU, for the job's length: the job's working copy is
  deleted when the job ends. The records, which keep each test's input and both outputs for the
  report: kept while the model is with LobotoRoboto, deleted when the person removes the model
  or their account, and sooner if they ask.
- **Licenses.** The doctor reads the data's license and the model's before it proposes a plan,
  and says so where one does not allow the use.
- **Sensitive data** needs a privacy policy and terms for data, read by a lawyer. Without them,
  the service takes only data the person confirms holds nothing personal or regulated.

## 12. Teams

**The frame is decided:** working together is a feature of the service, never the thing sold. A
team directs the work; the doctor does it. They decide together what the model should do, which
tests it must pass, whether a change is approved, whether one is reverted. The price is on the
change, never on people. *To build.*

*Built:* a team is a Hugging Face organization of its own (LobotoRoboto provides none and only
reads who is in it); each person signs in as themselves; side-by-side work is on branches;
review is a pull request on Hugging Face; the model list groups models by whose repository they
come from.

**The first version builds one thing for teams:** the record names who asked and who approved.
*To build.* There is no team plan and no price for a seat: the person who approves a change pays
for it with their own card (*Decided*). Everything else waits for a team to ask and is not
designed: who may approve a paid change (roles taken from the Hugging Face organization), two
requests at once on one model, a log a team reads live together.

### Working together, in a service

| On a code host | In the service |
|---|---|
| A commit | A change the doctor delivered |
| An issue | A teammate asking for a change, in plain words |
| Review | Reading the plan and its tests, then approving |
| A pull request | Review on Hugging Face, for a team that wants it |
| History | Who asked, who approved, what was proven |
| Revert | Undoing a delivered change |

The line: "Your team's repository for its AI model. Anyone can ask for a change, everyone sees
what changed and why, and we do the work." Working side by side on the training itself is not
the service; it is possible in a copy a person runs themselves. It is a feature and not the
business because Hugging Face is already the code host for models; a reasoned choice, not a
proven one.

## 13. What is kept, and what never is

- **In Convex:** the person, their allowed agents (fingerprints only), models, commits, plans,
  tests and facts (in the person's words), requests and answers with the words and door,
  check-ups, branches and tags, the record of GPUs, who agreed to which version of the rules,
  and shared change reports (by the link's fingerprint, never the link). *Built.*
- **On Hugging Face:** the person's model, their data, and the finished change in their
  repository; a job's working copies in our organization for the job's length (*To build*).
- **Never kept:** a model's files, a person's own data beyond its job, a token or secret, what a
  model answered to a harmful request (never in logs, test names, errors, the sheet or the
  repository).
- **A posted model's card** holds the changes and their tests and nothing else: not what the
  model answered, not the person's facts, words or data. *Built.*
- **The report** is what the person takes away, for their own client or auditor: what was asked,
  what changed, the tests, the yes, the hash and its countersignature. It is good practice, never
  said to be required by law.
- **Leaving.** Removing a model and deleting the account cannot be taken back, so each waits for
  the person's yes (the account's as section 6 says). The records are then swept in batches, the
  person's sign-in last; GPUs are ended and their jobs cancelled; working copies no other model
  uses are dropped. Facts stay when a model is removed and go with the account. A model posted
  to the person's repository stays there. *Built.* A paid change still open is owed back when
  its model or the account goes; a price owed back and not yet given back stays, as the
  payment's reference, its amount and why alone, until it is given back.

## 14. Known limits and what is not proven

- A check is a sample: a change can make a model worse in ways no test found, and the rules of
  use say so. Tests are only as good as the doctor's care; the person reads and confirms them.
- A yes typed in an agent cannot prove the person, not the agent, said it. A yes in a form rests
  on the person's app: an app may say it shows no forms, or be set to answer them itself (in
  Claude Code, an `Elicitation` hook). On a computer where the agent has a shell, the yes is no
  lock against it.
- Where the person's app shows no forms, what is the person's alone cannot be answered there;
  the agent says which apps can.
- The refusal check reads English, by an answer's opening phrases, as a first pass; unsure, it
  says "did not refuse", for a person to look at.
- Only some real models were measured; the rest are opened by their structure and checked by
  what they do, and the engine says which a model is. Rounding a merge to fp8 or bf16 costs part
  of a change, and opening a posted fp8 model on newer GPUs needs the library's `kernels`
  package: [measured.md](measured.md).
- The log is not signed; the hash chain proves records were not altered against a copy, not who
  made them. A countersignature proves the hosted service saw the hash at that time, not that
  what led to it was true. The digests of the yes, tests and check cannot be verified from the
  sheet alone.
- How well a recipe trains rests on the doctor. The trial on a few rows catches a recipe that
  does not run, the check on held-back rows one that does not learn; neither proves it trained
  what the person meant.
- A recipe imports only the job's pinned libraries (transformers, diffusers, PEFT, accelerate and
  kin): a model only another library opens (timm, OpenCLIP, Chronos's own) does not open. Models
  of graphs are not supported.
- No job of the service has run; its cost is an estimate. The hosted copy has had no outside
  users.
- The doctor's tools read, with the person's own Hugging Face access, any repository the person
  can read: a Hugging Face token cannot be narrowed to one model, and data is read by name with
  that access by design. Within the records the doctor sees only its one model.
- The doctor passes on a fact in the person's words without a check that the person said it;
  the plan the person reads and approves shows the tests made of it.
- The doctor may stop a training of the model it was let in for: a stop costs at most a
  refund, which is ours to bear, and nothing of the person's.

## 15. What waits, and what is not known

The open decisions were made on 2026-12-06, by the owner's delegation, and are marked *Decided*
where they belong: no email (section 1); the judge apart, a person's benchmark, the yes as the
payment, refusals on the hosted service, deleting the account from Settings, and a self-run copy
keeping its yes as built (section 6); the cap on a job's cost, one job at a time, and an
organization kept for jobs (section 9); prices, refunds, a free revert and no merge or pull on
the hosted service (section 10); data, and a data set where a person has none (section 11);
teams paying by the approver's card (section 12).

**Recommended, waiting for the owner:** nothing.

**Not known:**

- how eve's client is drawn in the window (below, what the spike of 2026-12-07 found);
- the exact settings of a job's token in the organization kept for jobs;
- what a job really costs, and what a person will pay;
- the size bands by parameter count;
- the data terms of Vercel AI Gateway, how long TypeSafe keeps what Jev is sent, and whether the
  zero data retention requested on every call holds for Jev;
- whether the Gateway takes the versioned `typesafe-ai/jev-1.14.0` (its documentation shows only
  `typesafe-ai/jev`), and which model answered: the answer echoes the one asked for;
- how the judge apart judges a test whose outputs are pictures or sounds (now always `changed`);
- how a recipe is kept from reaching into the engine's own process during a training, before
  the engine runs the tests itself (section 3, step 5);
- whether a test whose input is a row, or a model the engine cannot run itself (sound, tabular,
  robots), can ever pass on the hosted service: it now always counts as `changed`, so such a
  change is never delivered;
- whether the held-back examples shown before and after a training on the hosted service should
  come from the engine too: they still come from the recipe's `show`, and nothing is judged on
  them;
- whether 0.8 is the right bar for the judge: it is tuned on no labelled tests;
- which kind of buyer comes first;
- whether buyers want this at all: no customer has confirmed any of it.

**What the spike of 2026-12-07 found about eve 1.9.0** (run in a scratch folder against a stand-in
for the door and a local model, nothing in the cloud; the real model is to be tried through the
Gateway when the doctor is built):

- eve drives an MCP server shaped like the door, over MCP 2026-07-28, and sends the Bearer token
  its `getToken` gives, once for each step that touches the connection. The model finds the tools
  with `eve__search` and then calls them by name. An allow or block list on the connection is
  enforced.
- As an MCP client eve offers no forms and no tasks, and never reads the server's skills or its
  instructions. The skills of `skills/` are copied into `agent/skills/` unchanged by a script
  (they load and show to the model), and what the door's instructions say is repeated in the
  agent's own `instructions.md`.
- The doctor therefore reaches the door as an app that shows no forms. What it may not do (give
  the yes, give the verdicts, touch another model, anything the hosted service refuses) is refused
  in the records, by a door token of its own kind (a short life, one change), never by the agent.
  How the separate eve service reaches the minting of that token is not settled.
- eve's own approval stays off: it would be a second question on top of the plan.
- The client of the window is `useEveAgent` from `eve/react`: headless, so it is drawn with shadcn's
  components over the UI SDK. The agent runs as its own service, reached at `/eve/v1/*`, through `withEve` in
  `next.config.ts`; hosting it as a Vercel service would need a root `vercel.ts` and the removal
  of `apps/web/vercel.json`, which holds the lock against previews, so the first way is the one.
- `eve dev` installs `just-bash` unpinned: pinned by hand where it is used. A paused session did
  not survive a restart of `eve dev` in local development.

What is settled first, before a hosted job runs: how a model's own code is kept from what our
account can reach (the settings of a job's token), and then what a job really costs.
