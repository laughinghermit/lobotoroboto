"use client";

// Agreeing to the rules of use (docs/design.md, "Consent"). After
// signing in, a person who has not agreed to the rules as they stand sees them in place of
// everything else, with one checkbox and one button that cannot be pressed until the box
// is ticked. Agreeing is theirs alone, here: no agent can do it. Once they have, the page
// they were going to stands where the rules stood, at the same address.
//
// The version sent is the one this window was built with, never one read back from the
// records: the records refuse any other than the rules as they stand, so nobody agrees to
// rules they were not shown.

import { api } from "@lobotoroboto/convex/api";
import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { Button } from "@ui-sdk/react/button";
import { Checkbox, CheckboxIndicator } from "@ui-sdk/react/checkbox";
import { Authenticated, useMutation } from "convex/react";
import { type ReactNode, useState } from "react";
import { Check } from "@/components/icons";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { Head, Page, Waiting } from "@/components/page";
import { RulesWords, VERSION_LINE } from "@/components/rules";
import { Scroll } from "@/components/scroll";
import { Trouble } from "@/components/sheets";
import { Status, YOURS_ALONE } from "@/components/status";
import { authClient } from "@/lib/auth-client";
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

/** What it holds, once the person has agreed to the rules as they stand; the rules until then. */
export function Agreed({ children }: { children: ReactNode }) {
  const mine = useQuery(api.agreements.mine);
  if (mine === undefined) return <Waiting />;
  if (mine.agreed) return <>{children}</>;
  return <Agree />;
}

/** The rules, the checkbox and the button, and nothing else. */
function Agree() {
  const agree = useMutation(api.agreements.agree);
  const [ticked, setTicked] = useState(false);
  const [going, setGoing] = useState(false);
  const [trouble, setTrouble] = useState<string | null>(null);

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
    <div className={L.win}>
      <title>{`${RULES.title} · LobotoRoboto`}</title>
      {/* The window's own list, with its name and nothing in it yet: a person sees where
          they are, and that nothing else opens before they agree. */}
      <aside className={L.sideAlone}>
        <div className={L.brand}>
          <Mark small size="1.5em" className={L.markBrand} />
          LobotoRoboto
        </div>
      </aside>
      <div className={L.stage}>
        <Scroll as={<main />} className={L.main} view={L.mainView} underHead>
          <Page reads="in">
            <Head title={RULES.title}>
              <p className={L.fine}>{VERSION_LINE} Read them, and agree to them to go on.</p>
            </Head>
            <RulesWords />
            <section className={L.sectionPage}>
              {/* The UI SDK's checkbox, in a label: the words beside it tick it too. */}
              {/* biome-ignore lint/a11y/noLabelWithoutControl: the UI SDK's Checkbox inside it is the control. */}
              <label className={L.agreeLine}>
                <Checkbox
                  className={L.check}
                  checked={ticked}
                  disabled={going}
                  onCheckedChange={(next) => setTicked(next === true)}
                >
                  <CheckboxIndicator className={L.checkMark}>
                    <Check />
                  </CheckboxIndicator>
                </Checkbox>
                {AGREE_WORDS}
              </label>
              <div className={L.acts}>
                <Button className={L.btnPlain} disabled={!ticked || going} onClick={press}>
                  Agree and continue
                </Button>
                {/* The way out for someone who will not agree: nobody is held here. */}
                <Button
                  className={L.btnPlain}
                  disabled={going}
                  onClick={() => authClient.signOut()}
                >
                  Sign out
                </Button>
              </div>
              <Trouble>{trouble}</Trouble>
            </section>
          </Page>
        </Scroll>
        <Status says={YOURS_ALONE} />
      </div>
    </div>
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
