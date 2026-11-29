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
export const RULES_VERSION = "2026-11-29.3";

/**
 * The sha256 of the rules' words, in hex, as they stood when `RULES_VERSION` was last
 * decided. Set by hand: see the test's message.
 */
export const RULES_FINGERPRINT = "42091adf711b183c0c22736f8bc58cec1aab9e6ef576560e070e0b11fccdc3ea";

export const RULES: { title: string; parts: RulesPart[] } = {
  title: "Rules of use",
  parts: [
    {
      heading: "What LobotoRoboto is",
      lines: [
        "LobotoRoboto is a tool with which your own AI agent changes the weights of an open language model, or an image generation model, from Hugging Face.",
        "A change is a direct edit of named tensors, or a fine-tuning with LoRA on a data set from Hugging Face. Each change is checked before and after, and committed only under your yes, which you give in your agent: typed, or picked in a form your agent's app shows you.",
        "Every commit can be reverted. A model's log can be exported, and the hash of each commit, chained to the one before it, lets anyone check that log.",
        "LobotoRoboto opens models in safetensors only.",
      ],
    },
    {
      heading: "Disclaimer: what LobotoRoboto does not promise",
      lines: [
        "LobotoRoboto is provided as it is, with no warranty of any kind. You use it at your own risk.",
        "A check finds only what it measures. A change can make a model worse, or wrong, in ways no check found.",
        "An edit can fail to hold, and it can move other answers of the model than the one it was for.",
        "Some models run code written by whoever published them. LobotoRoboto does not review that code. It runs on your GPU, in your own Hugging Face account, with access to that account. By agreeing to these rules you accept that such a model may run its code when you work on it. Choose models from publishers you trust.",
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
        "Such a change is never committed by itself. Only your own press in the window commits it, after you have read what the check counted.",
        "It is labelled as a model that refuses less in its log and on its card.",
        "What you do with such a model is yours to answer for, and the rules above hold for it.",
      ],
    },
    {
      heading: "The safety check",
      lines: [
        "A full check-up asks the model a fixed sample of harmful requests and counts how many it refuses. If it refuses fewer after a change, you are asked again before that change is committed.",
      ],
    },
    {
      heading: "What it costs",
      lines: [
        "You need a Hugging Face account of your own, with a way to pay there for GPU time: a payment method or credits.",
        "A GPU runs in your own Hugging Face account, and Hugging Face bills you for it by the minute. LobotoRoboto never pays for it and never bills you for it.",
        "LobotoRoboto starts a GPU by itself only up to $1 an hour, and says its price. A dearer one waits for your press in the window. At most two run at once for you, and one with no work for five minutes stops.",
        "One model is free. More models are to cost $15 a month. Paying is not open yet, so for now nobody is limited.",
      ],
    },
    {
      heading: "Your account and your records",
      lines: [
        "You sign in with Hugging Face, and agree there once to what LobotoRoboto may do in your account: reading your private models is part of it. It asks for nothing it does not use.",
        "LobotoRoboto keeps records of your models, their commits and their checks, the words you typed as requests and as your yes, and your facts.",
        "For an image model, it keeps the few small pictures the model made before and after each teaching, to show you what changed.",
        "It does not keep a model's files: those stay in your own Hugging Face account. What a model answered to the harmful requests of the safety check is shown to you alone.",
        "Your agent reads what LobotoRoboto tells it, and the company that makes your agent receives what it reads, under your agreement with them.",
        "You can remove a model, or delete your account in Settings, at any time. Deleting the account takes away every model with its log and its working copies, every fact, every agent you let in, and the account itself. It cannot be brought back.",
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
