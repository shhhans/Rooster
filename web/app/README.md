# Rooster Web App (`web/app/`)

In-repo mobile-first schedule & sleep timeline shell for Rooster (Issues #108
and #109). It is an independent frontend package living beside the read-only
physiology panel (`web/physiology-panel/`), which is untouched.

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
| Lock / unlock a Commitment | `POST /api/v1/commitments/{id}/lock`, `POST /api/v1/commitments/{id}/unlock` |
| Drag / drawer resize a Commitment | `PATCH /api/v1/commitments/{id}` (authority-preserving) |
| Delete a Commitment | `DELETE /api/v1/commitments/{id}` |
| Lock / unlock a Sleep Block | `POST /api/v1/sleep/blocks/{id}/lock`, `POST /api/v1/sleep/blocks/{id}/unlock` |
| Delete a Sleep Block | `DELETE /api/v1/sleep/blocks/{id}` |
| Natural-language scheduling | `POST /api/v1/schedule/propose` |
| Deterministic local sleep replan | `POST /api/v1/schedule/replan` |

Every write sends the current `input_revision` plus a fresh
`Idempotency-Key` (header and body) and applies the returned revision and
pending-replan segments to the hydrated state.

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

## Gestures and precision drawer (#109)

- **Floating `TinderSwipeCard` (100% Flexible items)**:
  - **Swipe right** locks (`Flexible -> Fixed`) through the server with
    `input_revision` + idempotency key, then flies out and sinks into a solid
    strip; `409 Conflict` / stale revision snaps back with a toast naming the
    conflicting block.
  - **Swipe left** deletes on the server, leaving a gap and recording
    pending-replan segments.
  - **Drag** uses a dedicated drag handle (`touch-action: none`) to `PATCH`
    the time while preserving `Flexible` authority (never auto-locks); `409`
    conflicts snap back and name the conflict. Card bodies use `touch-action:
    pan-y` with directional axis lock so vertical timeline scrolling never
    triggers a swipe.
  - **`pointercancel`** (notification/scroll takeover) performs zero writes and
    snaps the card back cleanly.
- **Long-press unlock (~320 ms + haptic)** on settled unlockable `Fixed`
  personal commitments and locked Sleep Blocks unlocks (`Fixed -> Flexible`)
  into a floating card without restoring cropped duration; the new card waits
  for pointer lift before accepting drag/swipe. `Duty` and `Commute` strips
  ignore long-press unlock and never float.
- **Bottom detail/action drawer**: tapping any strip opens status/time details.
  Commitment strips support exact start/end editing (visible window for cropped
  Flexible items), Lock/Unlock, and Delete; Sleep Blocks support Lock/Unlock and
  Delete (the #107 backend has no Sleep Block interval `PATCH`); `Duty` and
  `Commute` are strictly read-only with no edit/unlock/delete controls.

## Natural-language scheduling & local sleep replan (#110)

- **Bottom compact NL input** sends one sentence to `POST /api/v1/schedule/propose`
  with the current `input_revision` and a fresh `Idempotency-Key`. Loading and
  error states are explicit; failures leave the timeline untouched. Committed
  Agent-determined `Fixed` items land immediately as settled strips while new
  `Flexible` commitments and changed sleep blocks render as floating
  `TinderSwipeCard`s. There is no global Accept Proposal button or whole-turn
  undo.
- **Server-persisted pending-replan prompt**: active segments hydrate from
  `GET /api/v1/schedule/state` on load/refresh. The bottom "重排睡眠" button only
  illuminates after `unfix`, `drag`, or `refuse` mutations (never after no-op or
  `Fix`) and submits each pending segment as a separate authorized window.
- **Deterministic local replan**: tapping "重排睡眠" calls
  `POST /api/v1/schedule/replan`; only `changed_sleep_ids` float as swipe cards
  while unchanged and baseline sleep stay quiet strips. Infeasible or failed
  responses leave the timeline and pending-replan indicator intact with a clear
  actionable message.
