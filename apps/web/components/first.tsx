"use client";

// Signing in, which is Hugging Face's own: no password, no email and no code. The one button
// that signs in is written here once (`SignInButton`), and the landing page and the sign-in
// page both use it. The sign-in page stands at `/sign-in` and, in place, wherever a page needs
// a person signed in, laid out as shadcn's `login-03` block lays it out (sign-in by an outside
// account only): one card with one heading, one sentence, the button and what Hugging Face will
// ask them to agree to, and under the card the line on the rules of use. Signing in brings them back where they were.

import { useState } from "react";
import { InText } from "@/components/page";
import { Title } from "@/components/shell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, FieldDescription, FieldGroup } from "@/components/ui/field";
import { onThisComputer } from "@/lib/agent";
import { authClient } from "@/lib/auth-client";
import { THE_PERSONS } from "@/lib/bridge";
import { engineIsAJob } from "@/lib/engine-on";

/**
 * The one button that signs in, with what is said where it did not go through. `back` is
 * where the person comes back to once signed in: a page of the window's own that sets it,
 * never anything read from an address's query.
 */
export function SignInButton({ back = "/" }: { back?: `/${string}` }) {
  const [trouble, setTrouble] = useState(false);

  async function signIn() {
    setTrouble(false);
    const { error } = await authClient.signIn.social({
      provider: "huggingface",
      callbackURL: back,
    });
    if (error) setTrouble(true);
  }

  return (
    <>
      <Button size="lg" data-agent-confirm={THE_PERSONS.signIn} onClick={signIn}>
        Sign in with Hugging Face
      </Button>
      {trouble ? (
        <p className="text-sm text-muted-foreground" role="alert">
          {onThisComputer(window.location.origin)
            ? "Signing in with Hugging Face is not set up on this computer yet."
            : "Signing in with Hugging Face did not go through. Try again in a moment."}
        </p>
      ) : null}
    </>
  );
}

/** Once signed in, the rules come first: said under every way to sign in. */
export function RulesFirst() {
  return (
    <p className="text-sm text-muted-foreground">
      <RulesWords />
    </p>
  );
}

/** The words of `RulesFirst`, for where a part of shadcn's holds them. */
function RulesWords() {
  return (
    <>
      Once signed in, you read the <InText href="/rules">rules of use</InText> and agree to them.
    </>
  );
}

/** The sign-in page, as shadcn's `login-03` block lays it out. */
export function SignIn({ back = "/" }: { back?: `/${string}` }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-6 bg-muted p-6 md:p-10">
      <Title where="Sign in" />
      <div className="flex w-full max-w-sm flex-col gap-6">
        <Card>
          <CardHeader className="text-center">
            <CardTitle className="text-xl/[1.625rem] font-(--font-weight-title) tracking-(--tracking-heading)">
              <h1>Sign in</h1>
            </CardTitle>
            <CardDescription>
              Sign in with your Hugging Face account to work on AI models like a repo, every change
              tested, approved by you and undoable, with a record anyone can audit.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <FieldGroup>
              <Field>
                <SignInButton back={back} />
                <FieldDescription className="text-center">
                  {engineIsAJob()
                    ? "Hugging Face asks you to agree first: LobotoRoboto sees your name, opens the models you can open, keeps your models' working copies, and opens pull requests you ask for. It starts no job in your account. Nothing else."
                    : "LobotoRoboto sees your name and picture. Nothing else."}
                </FieldDescription>
              </Field>
            </FieldGroup>
          </CardContent>
        </Card>
        <FieldDescription className="px-6 text-center">
          <RulesWords />
        </FieldDescription>
      </div>
    </div>
  );
}
