// LobotoRoboto's mark, drawn here: a robot doctor's face. A row of cells stands where the
// brain would be, and one of them is lit: the one place in a model that was treated. The
// large mark carries a plus on that cell; the small one has four cells and none, because
// a plus is lost at that size. Every colour is the window's own (app/globals.css), so the
// mark follows light and dark as the rest does. The tab's icon (app/icon.svg) is the same
// small face in the light colours, since a tab cannot read the window's.

const INK = "currentColor";
const QUIET = "var(--color-edge)";
const LIT = "var(--color-tap-ground)";
const ON_LIT = "var(--color-tap-ink)";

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
        fill="none"
        stroke={INK}
        strokeWidth={stroke}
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
