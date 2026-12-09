# components/ui

shadcn/ui on the UI SDK, as its CLI writes it. Nothing here is edited by hand; the look is the
values of the CSS variables in `app/globals.css`. `lib/look.test.ts` checks that every file here
is listed below.

CLI: `shadcn` 4.24.1, style `ui-sdk-nova` (`components.json`). Commands, run in `apps/web`:

```sh
pnpm dlx shadcn@4.24.1 init --base ui-sdk -p nova -y --no-monorepo
pnpm dlx shadcn@4.24.1 add button input field label checkbox tabs table badge separator accordion collapsible progress alert skeleton breadcrumb card item empty avatar textarea -y
pnpm dlx shadcn@4.24.1 add sidebar -y
pnpm dlx shadcn@4.24.1 add https://ui.shadcn.com/r/styles/base-nova/sidebar-07.json -y
pnpm add -E class-variance-authority@0.7.1 cn@0.5.2 shadcn@4.24.1 tw-animate-css@1.4.0 next-themes@0.4.6
```

`init` refused at first ("No Tailwind CSS configuration found") because the old stylesheet
imported Tailwind's parts one by one; `app/globals.css` was set to `@import "tailwindcss";` and
`init` then wrote it. The registry has no `ui-sdk-nova` blocks (`sidebar-07` by name is not
found), so the block was taken from its `base-nova` address: its parts come out on this base.
Its sample files (`app-sidebar`, the `nav-*` parts, `team-switcher` and `app/dashboard`) were then
deleted: `components/shell.tsx` composes the sidebar as the block does.

## Components

- `accordion.tsx`: sections that open in place (UI SDK accordion).
- `alert.tsx`: a callout with a title and a line.
- `avatar.tsx`: a person's picture, or their initials (UI SDK avatar).
- `badge.tsx`: a short word for a state.
- `breadcrumb.tsx`: where a page sits.
- `button.tsx`: a button or a link drawn as one (UI SDK button).
- `card.tsx`: a contained surface with a head, a body and a foot.
- `checkbox.tsx`: a tick (UI SDK checkbox).
- `collapsible.tsx`: one part that opens in place (UI SDK collapsible).
- `dropdown-menu.tsx`: a menu that opens from a button (UI SDK menu); pulled by `sidebar-07`.
- `empty.tsx`: what an empty place says, and its next step.
- `field.tsx`: a label, a control, its description and its error, together.
- `input.tsx`: one line to type in (UI SDK input).
- `item.tsx`: one row of a list, with its media, words and actions.
- `label.tsx`: a control's name.
- `progress.tsx`: how far a piece of work has gone (UI SDK progress).
- `separator.tsx`: a hairline between parts (UI SDK separator).
- `sheet.tsx`: a panel from an edge (UI SDK dialog); pulled by `sidebar`, for a narrow window.
- `sidebar.tsx`: the shell's sidebar and its parts.
- `skeleton.tsx`: a placeholder of the content's shape while it loads.
- `table.tsx`: a real table.
- `tabs.tsx`: tabs within a page (UI SDK tabs).
- `textarea.tsx`: several lines to type in.
- `tooltip.tsx`: a short name shown on hover (UI SDK tooltip); pulled by `sidebar`.

## Beside this folder

- `lib/utils.ts`: `cn`, from `init`.
- `hooks/use-mobile.ts`: whether the window is narrow; pulled by `sidebar`.
