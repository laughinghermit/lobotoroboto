// LobotoRoboto's mark: a face in a rounded square, two eyes and a small smile. Few shapes, so
// that the smile still reads at the size of a browser tab. Its colours are its own (app/globals.css):
// navy lines on a white face in the light, and their inverse in the dark, light lines on a face
// of the dark surface (the owner's word, 2026-12-04: "One logo for white mode, one logo for dark
// mode"). The tab's icon (app/icon.svg) is the same face, and follows the computer's scheme too.

const INK = "var(--color-logo-ink)";
const FACE = "var(--color-logo-face)";

/** The mark. `size` is its width and height, in the letters' own measure. `small` draws its
 * lines a little bolder, for the sizes of a list or a tab. */
export function Mark({
  small = false,
  size,
  className,
}: {
  small?: boolean;
  size: string;
  className?: string;
}) {
  const stroke = small ? 52 : 44;
  const inset = 34 + stroke / 2;
  const side = 512 - 2 * inset;
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="34 34 444 444"
      aria-hidden="true"
    >
      <rect
        x={inset}
        y={inset}
        width={side}
        height={side}
        rx={124}
        fill={FACE}
        stroke={INK}
        strokeWidth={stroke}
      />
      <circle cx={190} cy={236} r={small ? 38 : 34} fill={INK} />
      <circle cx={322} cy={236} r={small ? 38 : 34} fill={INK} />
      <path
        d="M 196 328 Q 256 362 316 328"
        fill="none"
        stroke={INK}
        strokeWidth={small ? 42 : 36}
        strokeLinecap="round"
      />
    </svg>
  );
}
