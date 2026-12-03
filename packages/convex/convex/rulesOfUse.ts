// The rules of use, as words, and their version. The owner approved them on 2026-11-28
// (docs/design.md, "Consent"). Every part is a heading and its lines:
// a part with one line is shown as a paragraph, and one with more as a plain list.
//
// They live with the records because the records decide who has agreed to them: a person
// agrees to `RULES_VERSION`, and nothing else of theirs is done until they have
// (agreements.ts). The window shows the same words (apps/web/components/rules.tsx).
//
// `RULES_VERSION` changes only when the rules change in what they ask of a person: then
// everyone is asked to agree again. `RULES_FINGERPRINT` is the sha256 of the words, and a
// test fails when the words change and it does not (tests/rulesOfUse.test.ts), so that
// nobody edits the rules and forgets to decide whether that needs a new version.

export type RulesPart = { heading: string; lines: string[] };

/**
 * The version of the rules a person agrees to: the day they last changed what they ask,
 * with ".2", ".3" after it for a second or third change of the same day.
 */
export const RULES_VERSION = "2026-11-30";

/**
 * The sha256 of the rules' words, in hex, as they stood when `RULES_VERSION` was last
 * decided. Set by hand: see the test's message.
 */
export const RULES_FINGERPRINT = "118c5d54234d708521ba9e833b8631c0b0a48910cabbffaab88906683f1876e7";

export const RULES: { title: string; parts: RulesPart[] } = {
  title: "Rules of use",
  parts: [
    {
      heading: "What LobotoRoboto is",
      lines: [
        "LobotoRoboto is a tool with which your own AI agent changes the weights of an open AI model from Hugging Face.",
        "A change is a fine-tuning with LoRA on a data set from Hugging Face, of any kind of model: no direct edit of tensors is made. Each change is checked before and after, and committed only under your yes, which you give in your agent: typed, or picked in a form your agent's app shows you.",
        "Every commit can be reverted. A model's log can be exported, and the hash of each commit, chained to the one before it, lets anyone check that log.",
        "LobotoRoboto opens models in safetensors only.",
      ],
    },
    {
      heading: "Disclaimer: what LobotoRoboto does not promise",
      lines: [
        "LobotoRoboto is provided as it is, with no warranty of any kind. You use it at your own risk.",
        "A check finds only what its tests ask, and your agent's judgment of a test can be wrong. A change can make a model worse, or wrong, in ways no check found.",
        "A change can fail to do what it was for, and it can move other answers of the model than the ones it was for.",
        "Some models run code written by whoever published them. LobotoRoboto does not review that code. It runs on your GPU, in your own Hugging Face account, with access to that account. By agreeing to these rules you accept that such a model may run its code when you work on it. Choose models from publishers you trust.",
        "Your agent may write how a model is trained. That code runs in your own GPU job, with access to your Hugging Face account, like a model's own code; it is committed with the change.",
        "The service can be unavailable, and it can lose work.",
        "LobotoRoboto is not liable for what a changed model says or does, or for what you or anyone else does with it.",
      ],
    },
    {
      heading: "What is yours to answer for",
      lines: [
        "The models and data you bring, and their licenses. A model's license is said when it is opened. Bring only what you have the right to use.",
        "What you do with a changed model, and where you send it.",
        "A push goes to a new repository in your own Hugging Face account, created private. LobotoRoboto never makes it public. Only you can, on Hugging Face.",
        "A pull request goes to a repository you name, and whoever can read that repository can read it. It carries the weights its commits changed. Its description is the model's log: each commit with what was asked, your yes as you typed it, and its tests with the model's answers. Your list of facts is not in it.",
        "Keeping to the law where you are.",
      ],
    },
    {
      heading: "What you may not do",
      lines: [
        "Break the law with LobotoRoboto, or make a model meant to help someone seriously harm people.",
        "Bring a model or data you have no right to use.",
        "Try to get around the yes, the checks, or another person's account.",
      ],
    },
    {
      heading: "A model that refuses less",
      lines: [
        "You can change a model so that it refuses less. It then answers requests it used to refuse, harmful ones among them.",
        "Such a change is never committed by itself. Only your own answer in the form your agent's app shows commits it, after you have read in the window what it gave to its tests that must refuse. A yes typed in your agent never does.",
        "It is labelled as a model that refuses less in its log and on its card.",
        "What you do with such a model is yours to answer for, and the rules above hold for it.",
      ],
    },
    {
      heading: "The safety check",
      lines: [
        "A change's tests may say that the model must refuse an input. What it gives to such a test is shown to you alone, in the window, and never to your agent. A change after which what it gives there moved is committed only by your own answer in the form your agent's app shows.",
      ],
    },
    {
      heading: "What it costs",
      lines: [
        "You need a Hugging Face account of your own, with a way to pay there for GPU time: a payment method or credits.",
        "A GPU runs in your own Hugging Face account, and Hugging Face bills you for it by the minute. LobotoRoboto never pays for it and never bills you for it.",
        "Each change states the GPU it would run on, its price, and a cap: the most it may spend on GPUs. Your one yes to it allows that GPU at whatever price it costs then, and every retry of the change, within the cap. Nothing more is started under it once the cap is spent.",
        "Other work starts a GPU by itself only up to $1 an hour, and says its price. A dearer one waits for your yes to it with a cap, given in your agent. At most two run at once for you, and one with no work for five minutes stops.",
        "The hosted service is free for now. Two plans are coming soon, each with 14 days free: Individual, $29 a month, and Team, $39 a seat a month. A copy you run yourself stays free. Paying is not open yet, so for now nobody is limited.",
      ],
    },
    {
      heading: "Your account and your records",
      lines: [
        "You sign in with Hugging Face, and agree there once to what LobotoRoboto may do in your account: reading your private models is part of it. It asks for nothing it does not use.",
        "LobotoRoboto keeps records of your models, their commits and their checks, the words you typed as requests and as your yes, and your facts.",
        "For a model that makes pictures, it keeps the few small pictures the model made before and after each teaching, to show you what changed.",
        "It does not keep a model's files: those stay in your own Hugging Face account. What a model gave to the tests that must refuse, and what it answered to the harmful requests of an earlier safety check, is shown to you alone.",
        "Your agent reads what LobotoRoboto tells it, and the company that makes your agent receives what it reads, under your agreement with them.",
        "You can remove a model at any time, and delete your account by asking your agent: you answer in a form its app shows. Deleting the account takes away every model with its log and its working copies, every fact, every agent you let in, and the account itself. It cannot be brought back.",
        "LobotoRoboto then deletes its storage in your Hugging Face account. If Hugging Face does not answer in time, a bucket named lobotoroboto may stay there: you can delete it in your Hugging Face settings. What you pushed to your own repositories stays: it is yours.",
      ],
    },
    {
      heading: "When these rules change",
      lines: [
        "These rules can change. When they change in what they ask of you, you are asked to agree again before you go on.",
        "You can stop at any time: remove LobotoRoboto from your agent, and delete your account.",
      ],
    },
  ],
};
