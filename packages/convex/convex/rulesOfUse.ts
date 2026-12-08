// The rules of use, as words, and their version. The owner approved them on 2026-11-28, and their
// words for the hosted service and a self-run copy on 2026-12-07 (docs/spec.md, "Consent"). Every part is a heading and its lines:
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
export const RULES_VERSION = "2026-12-08";

/**
 * The sha256 of the rules' words, in hex, as they stood when `RULES_VERSION` was last
 * decided. Set by hand: see the test's message.
 */
export const RULES_FINGERPRINT = "20e0cb3ebdd0f44a30cda057531ae39f8273dcaea52d20ebce02535893ddad1a";

export const RULES: { title: string; parts: RulesPart[] } = {
  title: "Rules of use",
  parts: [
    {
      heading: "What LobotoRoboto is",
      lines: [
        "LobotoRoboto is change control for AI models from Hugging Face. You say in plain words what your model should do, approve one plan, and receive the change, delivered to your own Hugging Face repository with its report.",
        "It comes two ways. On the hosted service our doctor, an AI agent of ours, does the work on a GPU of ours, and your yes is your payment for the plan, made by you in the window. A copy you run yourself, on your own computer or server, is free: your own AI agent does the work on that machine, and your yes is your answer in your agent, typed or picked in a form your agent's app shows you.",
        "A change is a fine-tuning with LoRA on a data set from Hugging Face, of any kind of model: no direct edit of tensors is made. Each change is checked before and after, and made only under your yes.",
        "Every commit can be reverted. A model's log can be exported, and the hash of each commit, chained to the one before it, lets anyone check that log.",
        "LobotoRoboto opens models in safetensors only.",
      ],
    },
    {
      heading: "Disclaimer: what LobotoRoboto does not promise",
      lines: [
        "LobotoRoboto is provided as it is, with no warranty of any kind. You use it at your own risk.",
        "A check finds only what its tests ask, and the judgment of a test can be wrong. A change can make a model worse, or wrong, in ways no check found.",
        "On the hosted service each test is judged by Jev, a model of TypeSafe's, reached through Vercel AI Gateway: it is sent each test's sentence and what the model gave before and after, never what it gave to a test that must refuse, never a data set and never who you are. In a copy you run yourself, your agent judges.",
        "A change can fail to do what it was for, and it can move other answers of the model than the ones it was for.",
        "Some models run code written by whoever published them. LobotoRoboto does not review that code. On the hosted service it runs in the change's job, on our GPU in a Hugging Face organization of ours that holds nothing else, and your Hugging Face access, with which the job reads your model and data, is within its reach. By agreeing to these rules you accept that such a model may run its code when it is worked on. Choose models from publishers you trust. A copy you run yourself never opens such a model.",
        "How a model is trained is written as a recipe by the doctor, or by your agent in a copy you run yourself. It runs in the change's job on the hosted service, or on that machine in a copy you run yourself, like a model's own code, and it is committed with the change.",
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
        "A pull request goes to a repository you name, and whoever can read that repository can read it. It carries the weights its commits changed. Its description is the model's log: each commit with what was asked, your yes as you gave it, and its tests with the model's answers. Your list of facts is not in it.",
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
        "The hosted service does not make a model refuse less. In a copy you run yourself you can: the model then answers requests it used to refuse, harmful ones among them.",
        "Such a change is never committed by itself. Only your own answer in the form your agent's app shows commits it, after you have read in the window what it gave to its tests that must refuse. A yes typed in your agent never does.",
        "It is labelled as a model that refuses less in its log and on its card.",
        "What you do with such a model is yours to answer for, and the rules above hold for it.",
      ],
    },
    {
      heading: "The safety check",
      lines: [
        "A change's tests may say that the model must refuse an input. What it gives to such a test is shown to you alone, in the window, and never to an agent. On the hosted service a change after which what it gives there moved has failed: it is not delivered, and the price is given back. In a copy you run yourself it is committed only by your own answer in the form your agent's app shows.",
      ],
    },
    {
      heading: "What it costs",
      lines: [
        "On the hosted service each change has one price, set by the size of the model and said in its plan. You pay it in full when you approve the plan. It is given back in full if the change fails the tests agreed with the plan, or its job reaches its cost limit; never once a change that passed is delivered.",
        "The GPU and the doctor's model are paid by us, inside the price: you rent no GPU, and GPU time is never billed to you. There is no subscription, no deposit and no hold on your card. A revert is free.",
        "Paying is not open yet: until it is, nothing on the hosted service is charged.",
        "A copy you run yourself is free. It trains on that machine, by its GPU or its processor, and rents no GPU.",
      ],
    },
    {
      heading: "Your account and your records",
      lines: [
        "You sign in with Hugging Face, and agree there once to what LobotoRoboto may do in your account: reading your private models is part of it. It asks for nothing it does not use.",
        "LobotoRoboto holds records of your models, their commits and their checks, the words you gave as requests and as your yes, and your facts.",
        "On the hosted service a change's working copy is on our GPU only for the length of its job, and is deleted when the job ends. Each test's input and what the model gave before and after stay in the records for the report while the model is with LobotoRoboto, and are deleted when you remove the model or your account, or sooner if you ask.",
        "For a model that makes pictures, it holds the few small pictures the model made before and after each teaching, to show you what changed.",
        "It does not hold a model's files: those stay in your own Hugging Face account. What a model gave to the tests that must refuse, and what it answered to the harmful requests of an earlier safety check, is shown to you alone.",
        "An agent of yours reads what LobotoRoboto tells it, and the company that makes it receives what it reads, under your agreement with them.",
        "You can remove a model at any time, and delete your account: on the hosted service with the red button in the window's Settings; in a copy you run yourself by asking your agent, answered in a form its app shows. Deleting the account takes away every model with its log and its working copies, every fact, every agent you let in, and the account itself. It cannot be brought back.",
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
