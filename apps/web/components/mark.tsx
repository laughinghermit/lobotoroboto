// LobotoRoboto's mark, drawn here: a robot doctor's face. A row of cells stands where the
// brain would be, and one of them is lit: the one place in a model that was treated. The
// large mark carries a plus on that cell; the small one has four cells and none, because
// a plus is lost at that size. Its colours are its own and the light's (app/globals.css),
// and stay so in the dark: a mark is the same wherever it is seen. A fine ring of the
// window's own edge stands around it, so that on a dark ground its dark outline is still
// told from the ground. The tab's icon (app/icon.svg) is the same small face.

const INK = "var(--color-logo-ink)";
const FACE = "var(--color-logo-face)";
const QUIET = "var(--color-logo-quiet)";
const LIT = "var(--color-logo-lit)";
const ON_LIT = "var(--color-logo-face)";
const RING = "var(--color-edge)";

/** The mark. `size` is its width and height, in the letters' own measure. */
export function Mark({
  small = false,
  size,
  className,
}: {
  small?: boolean;
  size: string;
  className?: string;
}) {
  const stroke = small ? 52 : 40;
  const count = small ? 4 : 5;
  const lit = small ? 2 : 3;
  const start = 56 + stroke / 2;
  const width = 512 - 2 * start;
  const gap = 12;
  const cell = (width - stroke - 56 - gap * (count - 1)) / count;
  const left = start + stroke / 2 + 28;
  const top = 150;
  const eye = small ? 32 : 28;
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 512 512" aria-hidden="true">
      <rect
        x={start}
        y={start}
        width={width}
        height={width}
        rx={96}
        fill={FACE}
        stroke={INK}
        strokeWidth={stroke}
      />
      <rect
        x={start - stroke / 2 - 6}
        y={start - stroke / 2 - 6}
        width={width + stroke + 12}
        height={width + stroke + 12}
        rx={96 + stroke / 2 + 6}
        fill="none"
        stroke={RING}
        strokeWidth={8}
      />
      {Array.from({ length: count }, (_, at) => {
        const x = left + at * (cell + gap);
        return (
          <rect
            key={x}
            x={x}
            y={top}
            width={cell}
            height={cell}
            rx={cell * 0.18}
            fill={at === lit ? LIT : QUIET}
          />
        );
      })}
      {small ? null : (
        <g fill={ON_LIT}>
          <rect
            x={left + lit * (cell + gap) + cell * 0.42}
            y={top + cell * 0.2}
            width={cell * 0.16}
            height={cell * 0.6}
            rx={2}
          />
          <rect
            x={left + lit * (cell + gap) + cell * 0.2}
            y={top + cell * 0.42}
            width={cell * 0.6}
            height={cell * 0.16}
            rx={2}
          />
        </g>
      )}
      <circle cx={182} cy={300} r={eye} fill={INK} />
      <circle cx={330} cy={300} r={eye} fill={INK} />
      <rect x={212} y={368} width={88} height={22} rx={11} fill={INK} />
    </svg>
  );
}
