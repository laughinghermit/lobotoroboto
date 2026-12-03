"use client";

// Agreeing to the rules of use (docs/design.md, "Consent"). After signing in, a person who
// has not agreed to the rules as they stand sees them in place of every page, under the bar
// (which then holds no tab), with one checkbox and one button that cannot be pressed until
// the box is ticked. Agreeing is theirs alone, here: no agent can do it. Once they have, the
// page they were going to stands where the rules stood, at the same address.
//
// The version sent is the one this window was built with, never one read back from the
// records: the records refuse any other than the rules as they stand, so nobody agrees to
// rules they were not shown.

import { api } from "@lobotoroboto/convex/api";
import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { Button } from "@ui-sdk/react/button";
import { Checkbox, CheckboxIndicator } from "@ui-sdk/react/checkbox";
import { Label } from "@ui-sdk/react/label";
import { Authenticated, useMutation } from "convex/react";
import { useId, useState } from "react";
import { Check } from "@/components/icons";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { RulesWords, VERSION_LINE } from "@/components/rules";
import { Trouble } from "@/components/sheets";
import { Title } from "@/components/shell";
import { authClient } from "@/lib/auth-client";
import { THE_PERSONS } from "@/lib/bridge";
import { useQuery } from "@/lib/live";
import { sentence } from "@/lib/yes";

/** The words beside the one checkbox. */
export const AGREE_WORDS = "I have read the rules of use and agree to them.";

const NOT_THROUGH = "That did not go through. Nothing changed.";

/** A day, as a person reads it. */
function day(at: number): string {
  return new Date(at).toLocaleDateString(undefined, {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
}

/** The rules, the checkbox and the button, and nothing else. */
export function Agree() {
  const agree = useMutation(api.agreements.agree);
  const [ticked, setTicked] = useState(false);
  const [going, setGoing] = useState(false);
  const [trouble, setTrouble] = useState<string | null>(null);
  const words = useId();

  // The button stays pending, by the UI SDK's own way, while the records take it: it returns
  // the Promise. `going` only holds the checkbox still meanwhile.
  async function press() {
    if (!ticked) return;
    setTrouble(null);
    setGoing(true);
    try {
      // The live answer of `mine` turns, and the page they were going to stands here.
      await agree({ version: RULES_VERSION });
    } catch (error) {
      setTrouble(sentence(error, NOT_THROUGH));
      setGoing(false);
    }
  }

  return (
    <Page reads>
      <Title where={RULES.title} />
      <Head title={RULES.title}>
        <p className={L.headSays}>{VERSION_LINE} Read them, and agree to them to go on.</p>
      </Head>
      <div className={L.readsBody}>
        <RulesWords />
        <section className={L.agreeBlock}>
          {/* The UI SDK's checkbox, in its Label: the words beside it tick it too. */}
          <Label className={L.agreeLine}>
            <Checkbox
              className={L.check}
              checked={ticked}
              disabled={going}
              data-agent-confirm={THE_PERSONS.tick}
              onCheckedChange={(next) => setTicked(next === true)}
            >
              <CheckboxIndicator className={L.checkMark}>
                <Check />
              </CheckboxIndicator>
            </Checkbox>
            <span id={words}>{AGREE_WORDS}</span>
          </Label>
          <div className={L.acts}>
            {/* Until the box is ticked it can still be reached, and says why it waits. */}
            <Button
              className={L.btnBlue}
              disabled={!ticked}
              focusableWhenDisabled
              aria-describedby={words}
              data-agent-confirm={THE_PERSONS.agree}
              onClick={press}
            >
              Agree and continue
            </Button>
            {/* The way out for someone who will not agree: nobody is held here. */}
            <Button
              className={L.btnPlain}
              data-agent-confirm={THE_PERSONS.signOut}
              onClick={() => authClient.signOut()}
            >
              Sign out
            </Button>
          </div>
          <Trouble>{trouble}</Trouble>
        </section>
      </div>
    </Page>
  );
}

/** On the page of the rules, for a person signed in: when they agreed to these. */
export function AgreedWhen() {
  return (
    <Authenticated>
      <When />
    </Authenticated>
  );
}

function When() {
  const mine = useQuery(api.agreements.mine);
  if (!mine?.agreed || mine.at === null) return null;
  return <>You agreed to this version on {day(mine.at)}.</>;
}

/** The row of Settings that leads to the rules: which version the person agreed to. */
export function AgreedVersion() {
  const mine = useQuery(api.agreements.mine);
  if (!mine?.agreedTo) return null;
  return <small className={L.rowSmall}>You agreed to version {mine.agreedTo}.</small>;
}
