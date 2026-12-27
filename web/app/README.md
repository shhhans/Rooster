# Rooster Web App (`web/app/`)

In-repo mobile-first schedule & sleep timeline shell for Rooster (Issue #108).
It is an independent frontend package living beside the read-only physiology
panel (`web/physiology-panel/`), which is untouched.

## Stack

- React 19 + TypeScript + Vite
- Tailwind CSS v4 (`@tailwindcss/vite`)
- `lucide-react` icons + `motion` micro-animations
- Vitest + React Testing Library

## Run locally

The FastAPI backend runs on `http://127.0.0.1:8000` (see root `README.md`).
Vite proxies `/api`, `/timeline`, and `/healthz` to that backend.

```bash
cd web/app
pnpm install
pnpm dev
```

Open the printed local URL, open the menu (top right), set user ID / homeport /
home timezone / sleep routine, save, then import a roster or generate baseline
sleep.

## Commands

```bash
pnpm test        # Vitest + React Testing Library (HTTP client boundary mocked)
pnpm typecheck   # tsc --noEmit
pnpm build       # typecheck + production Vite build
pnpm preview     # preview the production build
```

## Live backend routes used

| Feature | Route |
| --- | --- |
| Timeline schedule events | `GET /timeline/schedule/events` |
| Timeline sleep events | `GET /timeline/sleep/events?include_end_utc=true` |
| Schedule / pending-replan state | `GET /api/v1/schedule/state` |
| Homeport + commute settings | `POST /api/v1/commute/settings` |
| Rolling baseline sleep | `POST /api/v1/baseline/generate`, `POST /api/v1/baseline/roster-month` |
| Roster PDF/image preview (SSE) | `POST /api/v1/roster/preview/stream` |
| Roster confirmation | `POST /api/v1/roster/confirm` |

## Three-state timeline rendering

- **Fixed** — solid slim strips. `Duty` and `Commute` are external hard
  constraints (`data-external="true"`, `data-unlockable="false"`, striped
  `strip-duty` / `strip-commute` treatments) and remain visually distinct from
  unlockable `Fixed` personal commitments and locked Sleep Blocks.
- **Baseline Sleep** — untouched background baseline sleep renders as soft pale
  strips (`strip-baseline-sleep`) with no floating card.
- **Flexible** — personal commitments and newly proposed / unlocked items render
  as colored strips paired with floating card slots. Vertical strip geometry
  encodes time occupation; a Flexible commitment single-side cropped by a Sleep
  Block renders the hidden remainder as a dashed ghost plus the visible strip
  and explicit original/visible ranges.

Gestures and natural-language scheduling are intentionally out of scope for
#108 and land in #109 / #110.
