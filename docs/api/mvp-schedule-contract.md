# Rooster MVP Schedule, 3-Gesture & Local Replan HTTP Contract

> **Status**: Code-verified HTTP contract for the mobile-first MVP schedule flow landed in Ticket #107 (under Spec #105). It supersedes the legacy external-repo and whole-proposal-accept wording in Issue #104. Every route, field, status code, and state transition below is derived from the live FastAPI application; the route index is guarded against drift by `tests/test_mvp_schedule_contract_doc.py`.

**Verified source files**

- `app/main.py` — app assembly, global JSON privacy middleware, validation/HTTP error envelopes
- `app/api/schedule_routes.py` — `/api/v1/schedule/*`, `/api/v1/commitments/*`, `/api/v1/sleep/blocks/*`, state aliases
- `app/services/schedule_proposals.py` — atomic direct-commit `POST /api/v1/schedule/propose`
- `app/services/schedule_edits.py` — authority-preserving `PATCH`, symmetric lock/unlock/delete, state reads
- `app/services/schedule_replan.py` — deterministic Layer 3 local `POST /api/v1/schedule/replan`
- `app/services/write_state.py` — `input_revision`, idempotency records, segmented pending-replan storage
- `app/services/public_privacy.py` — strict Waking Landscape response sanitizer
- `app/services/schedule_snapshot.py` — effective timeline rows and UTC interval parsing
- `app/api/timeline_routes.py`, `app/api/sleep_routes.py`, `app/api/commute_routes.py`, `app/api/baseline_routes.py`, `app/api/roster_routes.py` — supporting timeline and app-drawer routes
- Contract tests: `tests/test_schedule_contract_107.py`, `tests/test_schedule_agent_proposals.py`

---

## 1. Conventions

### 1.1 Time and interval semantics

- **All schedule/sleep intervals are UTC half-open `[start_utc, end_utc)`**. Two intervals conflict only when `start_a < end_b and end_a > start_b`; touching endpoints (`end_a == start_b`) are legal.
- HTTP timestamps are ISO-8601 strings with UTC `Z` suffix (e.g. `2026-06-02T15:30:00Z`). Internal event rows also carry `local_time` (naive local ISO string) and `timezone` (IANA name).
- `parse_utc_instant(value, timezone_name)` accepts an ISO string or aware datetime. A timestamp without an explicit offset is interpreted in `timezone_name` when supplied; otherwise UTC. Unknown timezone names raise `400 unknown_timezone`.
- **Home Port wall-clock rule**: all user-facing wall-clock interpretation and display uses `profile.home_timezone` stored in `sleep_profiles.profile_json` (set by `POST /api/v1/commute/settings`). The Scheduling Agent resolves relative words and wall-clock expectations in Home Port time. When `PATCH /api/v1/commitments/{id}` receives a naive timestamp, it resolves it in the Commitment's existing timezone (stored `payload.timezone` / row timezone / `UTC`).
- `duration_minutes = (end - start).total_seconds() / 60.0` everywhere in responses.

### 1.2 `input_revision` optimistic concurrency

- Every user has a monotonically increasing integer `input_revision` (`store.get_input_revision(user_id)`). State reads return the current value; every write request must supply the value it last observed.
- Supply it in the JSON body as `input_revision`, or as header `X-Input-Revision`, or as query parameter `input_revision`. Resolution order for schedule contract routes is **body first**, then header, then query. (Header/query strings made only of digits are converted to `int`.)
- Missing value → `400 missing_input_revision` with `written:false`.
- Not a non-negative integer (and not a boolean) → `400 invalid_input_revision` with `written:false`.
- Mismatch with current server value → `409 stale_input_revision` with `input_revision` (client value), `current_revision`, `written:false`, and **zero writes**.
- A successful mutation bumps `input_revision`; responses echo `base_revision` (revision before the write), `previous_input_revision` (same as `base_revision`), and `input_revision` (new revision). No-op authority calls (`already_locked` / `already_unlocked`) return `applied:false`, `written:false`, and unchanged `input_revision`.

### 1.3 `Idempotency-Key`

- Every write request requires a non-empty idempotency key. Supply it in the JSON body as `idempotency_key`, or as header `Idempotency-Key` (matched case-insensitively), or as query parameter `idempotency_key` / `Idempotency-Key`. Resolution order is **body first**, then header, then query.
- Missing/blank → `400 missing_idempotency_key` with `written:false`.
- Idempotency records are persisted in the same SQLite transaction as the write, scoped by `(user_id, scope, idempotency_key)`, and store a canonical request fingerprint plus the response payload.
- Same key + same fingerprint → the stored response is replayed verbatim with status 200 and **zero mutations** (the revision check is skipped on replay, so a delayed retry of the original request still returns the original response even if `input_revision` has since advanced).
- Same key + different fingerprint → `409 idempotency_conflict` with `idempotency_key`, `written:false`.
- Every successful write response (and no-op authority response) includes the echoed `idempotency_key`.
- `POST /api/v1/schedule/propose` performs a preflight revision/idempotency check **before** calling the LLM/agent, so stale revisions and replays are rejected/replayed without paying for an agent turn.

### 1.4 Privacy boundary — zero Waking Landscape exposure

- `app/main.py` wraps every JSON response body in `sanitize_public`; the schedule routes also call `sanitize_public` on success and `HTTPException` details. Error details from `ScheduleApiError` are sanitized by `_raise_api_error`.
- `sanitize_public` recursively **drops** any object key whose lowercased name contains any of:
  `landscape`, `waking_landscape`, `pulls`, `tau_hours`, `target_pct`, `linked_pull`, `pull_id`, `terrain`.
- It also rewrites forbidden substrings inside string values (case-insensitive):
  `waking_landscape → schedule`, `landscape → schedule`, `tau_hours → duration`, `pulls → items`, `target_pct → importance`.
- Consequently, internal Waking Landscape structures (`landscape`, `pulls`, `tau_hours`, `target_pct` curves/weights) never appear in any HTTP response or UI payload. `linked_peak` is exposed only as `{peak_id, start_utc, end_utc}` / `{peak_id, start_utc, end_utc, synced}`. `target_pct` is accepted as a `PATCH` request input and inside agent tool calls, but it is **never echoed** in an HTTP response.
- `linked_peak` objects in state/lifecycle responses have shape `{peak_id, start_utc, end_utc, synced: true}`; in `applied_commitments` of `propose`, the `linked_peak` object has `{peak_id, start_utc, end_utc}` after sanitization.

### 1.5 Three timeline visual states at API level

| Visual state | Backend source | Fields |
| --- | --- | --- |
| External hard constraints (`Duty` / `Flight` / `Commute`) | Effective schedule rows from `GET /timeline/schedule/events` with `title` in `duty`, `flight`, `commute` | Read-only; not returned as Commitments by `/api/v1/schedule/state`; cannot be locked/unlocked/edited through `/api/v1/commitments/*` (they are rejected as `duty`/`flight`/`commute` conflicts) |
| Settled `Fixed` Commitment | `commitments[]` entry | `timing:"fixed"`, `locked:true`, `flexible:false` |
| Settled locked Sleep Block | `sleep_blocks[]` entry | `timing:"fixed"`, `locked:true`, `flexible:false`, `pinned:true` |
| Untouched background baseline sleep | `sleep_blocks[]` entry with `source:"baseline"` | Typically `timing:"flexible"`, `locked:false`; render as soft pale strips |
| `Flexible` personal commitment / newly proposed or unlocked item | `commitments[]` with `timing:"flexible"` (`locked:false`, `flexible:true`) or `sleep_blocks[]` with `timing:"flexible"` | Floating swipe card; any `Flexible` commitment remains persisted until explicitly locked/deleted |

`pinned` is a stored boolean on Sleep Blocks (the agent's accepted draft blocks can carry `pinned:true`, and `POST .../lock` sets `pinned:true`). `timing:"fixed"` / `locked:true` is the authoritative lock state.

---

## 2. Machine-checked Route Index

The block between the two HTML markers is parsed by `tests/test_mvp_schedule_contract_doc.py`; every listed method + path must exist in live `create_app().openapi()["paths"]`.

<!-- mvp-route-index:start -->
| Method | Path | Group |
| --- | --- | --- |
| `POST` | `/api/v1/schedule/propose` | NL scheduling (direct atomic commit) |
| `POST` | `/api/v1/schedule/replan` | Deterministic local replan |
| `GET` | `/api/v1/schedule/state` | State read |
| `GET` | `/api/v1/schedule/pending-replan` | State read alias |
| `GET` | `/api/v1/schedule` | State read alias |
| `GET` | `/api/v1/timeline` | State read alias |
| `GET` | `/api/v1/timeline/state` | State read alias |
| `GET` | `/api/v1/timeline/schedule` | State read alias |
| `GET` | `/timeline/schedule/state` | State read alias |
| `GET` | `/timeline/sleep/state` | State read alias |
| `GET` | `/api/v1/commitments` | Commitment list read |
| `GET` | `/api/v1/sleep/blocks` | Sleep Block list read |
| `PATCH` | `/api/v1/commitments/{commitment_id}` | Authority-preserving direct edit |
| `POST` | `/api/v1/commitments/{commitment_id}/lock` | Commitment lock (right swipe) |
| `POST` | `/api/v1/commitments/{commitment_id}/unlock` | Commitment unlock (long press) |
| `PATCH` | `/api/v1/commitments/{commitment_id}/authority` | Commitment authority toggle |
| `POST` | `/api/v1/commitments/{commitment_id}/authority` | Commitment authority toggle |
| `DELETE` | `/api/v1/commitments/{commitment_id}` | Commitment delete (left swipe) |
| `POST` | `/api/v1/commitments/{commitment_id}/delete` | Commitment delete alias |
| `POST` | `/api/v1/sleep/blocks/{block_id}/lock` | Sleep Block lock |
| `POST` | `/api/v1/sleep-blocks/{block_id}/lock` | Sleep Block lock alias |
| `POST` | `/api/v1/sleep/blocks/{block_id}/unlock` | Sleep Block unlock |
| `POST` | `/api/v1/sleep-blocks/{block_id}/unlock` | Sleep Block unlock alias |
| `DELETE` | `/api/v1/sleep/blocks/{block_id}` | Sleep Block delete |
| `DELETE` | `/api/v1/sleep-blocks/{block_id}` | Sleep Block delete alias |
| `POST` | `/api/v1/sleep/blocks/{block_id}/delete` | Sleep Block delete alias |
| `POST` | `/api/v1/sleep-blocks/{block_id}/delete` | Sleep Block delete alias |
| `POST` | `/api/v1/commute/settings` | App drawer: Home Port / commute |
| `POST` | `/api/v1/baseline/generate` | App drawer: baseline generation |
| `POST` | `/api/v1/baseline/roster-month` | App drawer: roster-month baseline |
| `POST` | `/api/v1/roster/preview` | App drawer: roster preview |
| `POST` | `/api/v1/roster/preview/stream` | App drawer: roster preview SSE |
| `POST` | `/api/v1/roster/confirm` | App drawer: roster confirm |
| `GET` | `/api/v1/roster/confirmations` | App drawer: confirmation history |
| `GET` | `/timeline/schedule/events` | Timeline schedule event read (Duty/Commute strips + headers) |
| `POST` | `/timeline/schedule/events` | Timeline schedule event ingest |
| `GET` | `/timeline/schedule/events/{event_id}` | Timeline schedule event read |
| `POST` | `/timeline/schedule/events/{event_id}/correct` | Timeline schedule event correction |
| `POST` | `/timeline/schedule/events/{event_id}/retract` | Timeline schedule event retraction |
| `GET` | `/timeline/sleep/events` | Timeline sleep event read |
| `POST` | `/timeline/sleep/events` | Timeline sleep event ingest |
| `GET` | `/timeline/sleep/events/{event_id}` | Timeline sleep event read |
| `POST` | `/timeline/sleep/events/{event_id}/correct` | Timeline sleep event correction |
| `POST` | `/timeline/sleep/events/{event_id}/retract` | Timeline sleep event retraction |
| `GET` | `/healthz` | Operational probe |
<!-- mvp-route-index:end -->

Removed/legacy routes: `GET /api/v1/schedule/proposals/*`, `POST /api/v1/schedule/proposals/*/accept`, and `POST /api/v1/schedule/proposals/*/reject` do not exist (return 404). There is no whole-turn undo endpoint.

---

## 3. Shared Object Schemas

### 3.1 Commitment object (state and lifecycle responses)

| Field | Type | Notes |
| --- | --- | --- |
| `id`, `commitment_id` | string | Both equal the effective event ID |
| `title` | string | Activity title; default `"commitment"` if absent |
| `kind` | string | Always `"commitment"` |
| `timing` | `"fixed" \| "flexible"` | Authority |
| `locked` | boolean | `timing == "fixed"` |
| `flexible` | boolean | `timing == "flexible"` |
| `start_utc`, `end_utc` | UTC ISO string | Effective visible window |
| `duration_minutes` | number | Visible window duration |
| `timezone` | string | Stored IANA timezone (fallback `"UTC"`) |
| `linked_peak` | object \| null | `{peak_id, start_utc, end_utc, synced: true}`; null when no stored interval |
| `linked_peak_id` | string \| null | Same as `linked_peak.peak_id` or null |

### 3.2 Sleep Block objects

**Full Sleep Block object** (state lists, lock/unlock/delete snapshot):

| Field | Type | Notes |
| --- | --- | --- |
| `id`, `event_id` | string | Effective sleep event ID |
| `block_id` | string | Logical block ID from payload, or `timeline-sleep-<event_id>` fallback |
| `track` | string | `"sleep"` |
| `title` | string | `"sleep"` |
| `role` | string | Stored payload role (typically `"main"`, `"nap"`) |
| `timing` | `"fixed" \| "flexible"` | Authority |
| `locked` | boolean | `timing == "fixed"` |
| `flexible` | boolean | `timing == "flexible"` |
| `pinned` | boolean | Stored pin flag |
| `start_utc`, `end_utc` | UTC ISO string | Half-open planned sleep interval |
| `duration_minutes` | number | Planned duration |
| `timezone` | string | Row timezone (fallback `"UTC"`) |
| `realization` | string | `"planned"` (all lifecycle/state endpoints filter to planned rows) |
| `source` | string \| null | e.g. `"baseline"`, `"agent"`, `"replan"`, `"user"` |

**Proposed Sleep Block object** (inside `propose` response `sleep_plan` / `sleep_changes`):

`{block_id, start_utc, end_utc, role, pinned, timing: "flexible", locked: false, flexible: true, duration_minutes}`

### 3.3 Pending replan segment and summary

| Object | Fields |
| --- | --- |
| Segment | `segment_id` (string), `start_utc`, `end_utc`, `duration_minutes`, `action` (mirrors `actions[-1]`, which is the last entry of the merged action list), `actions` (ordered unique action history containing `"unfix"`, `"drag"`, `"refuse"`; order of entries from equal-span merges follows internal segment ordering, so treat it as a set), `item_ids` (ordered unique item IDs: commitment ID or sleep `block_id`), `created_at`, `updated_at` |
| Summary (`pending_replan`) | `active` (bool), `count` (int), `segments` (segment array), `window_start_utc` (first segment start or null), `window_end_utc` (max segment end or null) |

**Recorded by mutation:**

- `PATCH /api/v1/commitments/{id}` when the interval bounds actually change: records both the previous visible span and the new span with action `"drag"`.
- `POST /api/v1/commitments/{id}/unlock` and `POST .../sleep/blocks/{block_id}/unlock`: records the current span with action `"unfix"`.
- `DELETE /api/v1/commitments/{id}` and `DELETE /api/v1/sleep/blocks/{block_id}` (and `POST .../delete` aliases): records the deleted span with action `"refuse"`.
- Lock/fix operations and no-op authority calls record **no** new segment and **never clear** existing pending segments.
- Merging: `PENDING_MERGE_GAP_MINUTES = 120.0`. Segments overlap/adjacent/within 120 minutes merge into one segment preserving the union of `actions`/`item_ids`; distant days (e.g. Day 1 and Day 10) stay separate.
- A successful `/replan` trims pending segments only within its authorized half-open write window(s); uncovered remnants remain.

### 3.4 Error envelopes

There are four observed error body forms in the live app:

1. **Schedule service envelope** (produced by `ScheduleApiError` via `_raise_api_error`):
   `{"error_code": "<snake_case>", "error": "<UPPER_SNAKE_CASE>", "message": "<text>", ...extra}`
   Extra fields usually include `written:false` and context such as `conflicts`, `conflict_count`, `current_revision`, `commitment_id`, `block_id`, `sleep_block_id`, `idempotency_key`.
2. **Request-validation envelope** (FastAPI `RequestValidationError` handler; status **400**, not 422):
   `{"error_code": "validation_error", "message": "Request body failed validation", "field": "body.<field>" | "query.<field>" | null, "request_id": "<uuid>"}`
3. **Direct route `HTTPException` without `error_code`** (e.g. `/api/v1/schedule/state` missing user, `/api/v1/commute/settings` bad input): app handler produces
   `{"error_code": "validation_error", "message": "<str(detail)>", "field": null, "request_id": "<uuid>"}`
   except schedule state/timeline state missing user, which directly return `{"error_code":"invalid_user","error":"INVALID_USER","message":"user_id is required","written":false}`.
4. **Timeline kernel envelopes**: sleep routes return direct JSON `{"error": "EVENT_NOT_FOUND" | "INVALID_INPUT" | "UNKNOWN_TIMEZONE" | "EVENT_RETRACTED" | "EVENT_ALREADY_SUPERSEDED", "message": "..."}` (plus `superseded_by`); schedule timeline routes map the same domain errors through `HTTPException` detail without `error_code`, so the global handler rewrites them into the `validation_error` envelope at status 400/404/409 with the detail string in `message`.
5. Unmatched routes/methods use FastAPI defaults: `404 {"detail":"Not Found"}`, `405 {"detail":"Method Not Allowed"}`.

---

## 4. Schedule Contract Endpoints

### 4.1 `POST /api/v1/schedule/propose`

Natural-language scheduling turn. Runs the 6-tool deterministic SchedulingAgent (`observe`, `inspect_landscape`, `modify_commitment`, `modify_landscape`, `modify_sleep`, `search`) and commits the resulting turn atomically in one SQLite transaction. No whole-turn proposal staging, no `proposal_id`, no accept/reject.

**Request body — `ProposeRequest`**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `user_id` | string | yes | Pydantic string field; missing/wrong type → 400 `validation_error` |
| `message` | string \| null | one of `message` / `user_message` / `text` required | Precedence: `message`, then `user_message`, then `text`; missing all or blank → 400 `invalid_message` |
| `user_message` | string \| null | no | Alias |
| `text` | string \| null | no | Alias |
| `reference_time_utc` | string \| null | no | Defaults to current UTC time; invalid timestamp → 400 `invalid_timestamp` |
| `horizon_hours` | number \| null | no | Default `48.0`; must be `> 0` else 400 `invalid_horizon` |
| `context` | any \| null | no | Forwarded to the agent as reference context |
| `memory` | any \| null | no | Forwarded to the agent as reference memory |
| `max_steps` | integer \| null | no | Default `6`; bounds the agent loop |
| `input_revision` | integer | yes (body/header/query) | See §1.2 |
| `idempotency_key` | string \| null | yes (body/header/query) | See §1.3 |

**Behavior**

- Preflight `begin_write` rejects stale revision / replays idempotency before any provider call.
- Agent output `timing:"fixed"` Commitments persist as `fixed` (`locked:true`); `timing:"flexible"` Commitments persist as `flexible` (`locked:false`). Sleep Block changes persist as planned sleep rows with `timing:"flexible"`, `locked:false` (their `pinned` flag comes from the session draft pins).
- A `Flexible` Commitment cropped on one side by planned sleep persists its **visible** window (`start_utc`/`end_utc`); `requested_*`/`draft_*` retain the original requested window and `intrusion_status` reports `cropped_left`/`cropped_right` with `remaining_minutes`, `cropped_minutes`, `original_minutes`.
- Final combined-state validation runs in the commit transaction before writing. It rejects (409 `proposal_conflict`, zero writes, zero revision bump):
  - `Flexible` Commitment projection with `mid_split` or `fully_covered` (`kind:"commitment_projection"`, `type:"forbidden_flexible_intrusion"`);
  - invalid/missing intervals (`kind:"invalid_interval"`);
  - a `fixed` Commitment overlapping `Duty`/`Flight`/`Commute`, a planned `Sleep Block`, or another `fixed` Commitment;
  - a planned `Sleep Block` overlapping `Duty`/`Flight`/`Commute` or another planned `Sleep Block`.
- Provider failure / missing `MINIMAX_API_KEY` → `502 agent_provider_error` with zero writes (message sanitized).
- Unexpected `ValueError` while preparing the turn → `400 invalid_request` with zero writes (message sanitized).
- Legacy staged proposal behavior is gone: no proposal table rows or accept/reject endpoints are used.

**Success response (`200`, `status:"committed"`)**

| Field | Type | Notes |
| --- | --- | --- |
| `status` | string | `"committed"` |
| `user_id` | string | Echo |
| `base_revision`, `previous_input_revision` | integer | Revision before commit |
| `input_revision` | integer | Revision after commit |
| `applied`, `written` | boolean | `true`, `true` |
| `commitments`, `commitment_changes`, `commitment_diffs` | array of CommitmentDiff | Three identical aliases |
| `applied_commitments` | array | Only created/updated items (deletes excluded); `{action, id, commitment_id, title, timing, locked, flexible, start_utc, end_utc, timezone, duration_minutes, linked_peak}`; `linked_peak` is sanitized to `{peak_id, start_utc, end_utc}` |
| `changes` | object | `{commitments: CommitmentDiff[], sleep_plan: SleepPlanPayload}` |
| `sleep_plan`, `sleep_plan_diff` | SleepPlanPayload | Identical aliases |
| `sleep_blocks`, `sleep_plan_blocks` | array of Proposed Sleep Block | Final planned sleep blocks |
| `sleep_changes` | object | `{added, removed, changed, has_changes}` |
| `changed_sleep_ids`, `unchanged_sleep_ids`, `removed_sleep_ids` | string[] | Stable `block_id`s: changed/new blocks, unchanged blocks, removed pre-turn blocks |
| `fixed_commitment_ids`, `flexible_commitment_ids` | string[] | Applied Commitment IDs by authority |
| `assistant_message`, `reply`, `message` | string | Identical plain-language final agent reply (sanitized) |
| `objective_metrics`, `objective_metrics_summary`, `metrics` | object | Identical aliases; populated from the last `search` tool result: `{w_eff, exceedance_hours, reserve_score_end, intended_waking_hours, objective, intent, raw_metrics}` or `{}` when no `search` ran |
| `has_changes` | boolean | Commitments or sleep changes present |
| `agent_steps` | integer | Steps executed by the agent loop |
| `tools_used` | string[] | Tool names in trace order |
| `created_at` | UTC ISO string | Commit transaction timestamp |
| `idempotency_key` | string | Echoed key |

**CommitmentDiff object** (`commitments[]` / `commitment_changes[]` / `commitment_diffs[]`)

| Field | Type | Notes |
| --- | --- | --- |
| `action` | `"create" \| "update" \| "delete"` | Unchanged commitments are omitted |
| `id`, `commitment_id` | string | Event ID |
| `title`, `timing`, `proposed_timing`, `locked`, `flexible` | — | Authoritative resulting values |
| `start_utc`, `end_utc` | UTC string \| null | Persisted visible window (null on delete) |
| `effective_start_utc`, `effective_end_utc`, `visible_start_utc`, `visible_end_utc`, `proposed_start_utc`, `proposed_end_utc` | UTC string \| null | Visible window aliases; present for create/update (`proposed_*` null on delete). `effective_*`/`visible_*` are omitted from delete diffs |
| `requested_start_utc`, `requested_end_utc` | UTC string \| null | Agent-requested raw bounds (null on delete) |
| `draft_start_utc`, `draft_end_utc` | UTC string | Draft bounds (present for create/update only) |
| `previous_start_utc`, `previous_end_utc` | UTC string \| null | Previous stored window (null for create) |
| `original_start_utc`, `original_end_utc` | UTC string \| null | Baseline for projection |
| `intrusion_status` | string \| null | `"intact"`, `"cropped_left"`, `"cropped_right"`, `"mid_split"`, `"fully_covered"`, or null on delete |
| `remaining_minutes`, `cropped_minutes`, `original_minutes`, `current_duration_minutes`, `duration_minutes` | number | Present for create/update; omitted on delete |
| `timezone` | string | Stored timezone |

**SleepPlanPayload object** (`sleep_plan`, `changes.sleep_plan`, etc.)

| Field | Type | Notes |
| --- | --- | --- |
| `blocks` | Proposed Sleep Block[] | Final planned blocks |
| `previous_blocks`, `current_blocks` | Proposed Sleep Block[] | Pre-turn planned blocks (identical aliases) |
| `changes` | object | `{added: ProposedSleepBlock[], removed: ProposedSleepBlock[], changed: [{block_id, before, after}], has_changes: bool}` |
| `added`, `removed`, `changed`, `has_changes` | — | Top-level duplicates of `changes.*` |

### 4.2 `POST /api/v1/schedule/replan`

Deterministic local Layer 3 Solver replan. **No LLM/provider is invoked** (`solver.llm_used:false`, `solver.deterministic:true`). Writes are strictly confined to explicit authorized half-open write window(s).

**Request body — `ReplanRequest`**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `user_id` | string | yes | Blank/invalid → 400 `invalid_user` |
| `input_revision` | integer | yes (body/header/query) | See §1.2 |
| `idempotency_key` | string \| null | yes (body/header/query) | See §1.3 |
| `window_start_utc`, `window_end_utc` | any | one window form required | Canonical single window; both endpoints must be valid ISO instants |
| `windows` | array \| null | alternate window form | Items: `{window_start_utc, window_end_utc}` (also accepts `start_utc`/`end_utc` or `start`/`end` keys) or 2-element arrays `[start, end]` |
| `write_windows` | array \| null | alternate window form | Same item parsing as `windows`; combined with `windows` and the canonical pair |
| `max_evaluations` | positive integer \| null | no | Default `48`; invalid → 400 `invalid_replan_params` |
| `refine_evaluations` | positive integer \| null | no | Default `6`; invalid → 400 `invalid_replan_params` |
| `max_blocks` | positive integer \| null | no | Optional cap/override; invalid → 400 `invalid_replan_params`. When omitted, each window derives `max(8, ceil(window_hours / 3.0))` |

**Window rules**

- At least one explicit window is required; missing/invalid shape/missing boundary → `400 invalid_write_window`.
- `window_end_utc` must be strictly after `window_start_utc`; each window must be ≤ `720` hours (30 days) → else `400 invalid_write_window`.
- Parsed windows are sorted and overlapping/adjacent windows (`next.start <= prev.end`) are merged into the authorized set. Response echoes the merged `windows[]`.
- Request fingerprint includes `user_id`, merged `windows`, resolved `max_evaluations`, `refine_evaluations`, requested `max_blocks` (or null), and `input_revision`.

**Authorized-window write semantics**

- Movable blocks are effective planned Sleep Blocks that are not fixed (`timing != "fixed"`) **and** lie completely inside one authorized window (`start >= window_start and end <= window_end`).
- Protected from mutation: all fixed planned Sleep Blocks, any planned Sleep Block straddling a window boundary (clipped intersection is passed to the solver as pinned protected seed), and every block completely outside the authorized windows. Protected/out-of-window rows stay byte-identical (same event row and ID).
- Solver candidate blocks must satisfy `window_start <= start < end <= window_end`; otherwise the call fails (`write_window_violation`). Protected spans must appear unchanged in the candidate (`protected_block_dropped` otherwise).
- Final projection validation rejects any candidate that would mid-split or fully cover an affected `Flexible` Commitment (`forbidden_commitment_projection`).
- On success the new sleep rows are inserted (`source:"replan"`, `timing:"flexible"`, `locked:false`, `pinned:false`, new event IDs / `block_id: "sleep-<event_id[:12]>"`), replaced original rows are retracted, pending segments are trimmed only inside authorized windows, and `input_revision` advances.
- **On any infeasibility/error, the whole transaction rolls back with zero writes; pending-replan segments stay intact.**

**Success response (`200`, `status:"replanned"`)**

| Field | Type | Notes |
| --- | --- | --- |
| `ok` | boolean | `true` |
| `status` | string | `"replanned"` |
| `user_id` | string | Echo |
| `base_revision`, `previous_input_revision` | integer | Revision before |
| `input_revision` | integer | Revision after |
| `applied`, `written` | boolean | `true`, `true` |
| `windows` | array | Merged authorized windows `[{window_start_utc, window_end_utc}]` |
| `max_blocks` | integer | Maximum derived/requested blocks across windows |
| `changed_sleep_ids` | string[] | Sorted `block_id`s of newly inserted (changed) Sleep Blocks |
| `unchanged_sleep_ids` | string[] | Sorted `block_id`s of existing blocks kept untouched |
| `removed_sleep_ids` | string[] | Sorted `block_id`s of original blocks replaced/removed |
| `changed_sleep_blocks` | Full Sleep Block[] | Final public blocks for `changed_sleep_ids` |
| `unchanged_sleep_blocks` | Full Sleep Block[] | Final public blocks for `unchanged_sleep_ids` |
| `sleep_blocks` | Full Sleep Block[] | All final effective planned Sleep Blocks after replan |
| `pending_replan_segments` | Segment[] | Remaining pending segments after window trimming |
| `pending_replan` | Summary | Summary of the remaining segments |
| `has_pending_replan` | boolean | `bool(pending_replan_segments)` |
| `solver` | object | `{deterministic:true, llm_used:false, evaluations:int, gate_passing_evaluations:int, windows:[{window_start_utc, window_end_utc, window_hours, max_blocks, evaluations, gate_passing_evaluations}]}` |
| `idempotency_key` | string | Echoed key |

**Infeasible/failure response (`409`, `error_code:"replan_infeasible"`)**

Body includes `error_code:"replan_infeasible"`, `error:"REPLAN_INFEASIBLE"`, `message`, plus:

| Field | Type | Notes |
| --- | --- | --- |
| `status` | string | `"infeasible"` |
| `failure_classification` | string | `"infeasible"` |
| `reason_code` | string | One of observed codes: `no_feasible_plan`, `solver_error`, `empty_plan`, `invalid_candidate`, `write_window_violation`, `protected_block_dropped`, `forbidden_commitment_projection` (or the solver-reported `status`/`code` when `search` returns non-ok, defaulting to `no_feasible_plan`) |
| `ok`, `applied`, `written` | boolean | `false`, `false`, `false` |
| `base_revision` | integer | Revision before attempt |
| `input_revision` | integer | Unchanged current revision |
| `windows` | array | Merged authorized windows |
| `changed_sleep_ids` | string[] | Always `[]` |
| `unchanged_sleep_ids` | string[] | `block_id`s of all current planned Sleep Blocks |
| `removed_sleep_ids` | string[] | Always `[]` |
| `pending_replan_segments`, `pending_replan` | — | Preserved pending state |
| `forbidden_projections` | array (optional) | Present for `forbidden_commitment_projection`: `[{commitment_id, intrusion_status, original_start_utc, original_end_utc}]` |

### 4.3 `PATCH /api/v1/commitments/{commitment_id}`

Authority-preserving direct edit (drag/resize/drawer endpoint edit). Never auto-locks.

**Request body — `PatchCommitmentRequest`**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `start_utc` \| `start` | string \| null | no | `start_utc` takes precedence; omitted keeps current visible start |
| `end_utc` \| `end` | string \| null | no | `end_utc` takes precedence; omitted keeps current visible end |
| `title` | string \| null | no | Non-empty after strip; blank → 400 `invalid_title` |
| `target_pct` | number \| null | no | Finite number in `[0, 200]`; invalid/bool → 400 `invalid_target_pct`; persisted internally, not echoed |
| `timezone` | string \| null | no | Accepted by the Pydantic model but the route uses the Commitment's stored timezone; not used to change timezone |
| `input_revision` | integer | yes (body/header/query) | See §1.2 |
| `idempotency_key` | string \| null | yes (body/header/query) | See §1.3 |

**Behavior and validation order**

1. Missing/non-effective Commitment → `404 commitment_not_found` (zero writes).
2. Parse supplied bounds in the Commitment's stored timezone; if `end <= start` → `400 invalid_interval` (zero writes).
3. `find_interval_conflicts` (excluding this Commitment) rejects overlaps with any `Duty`/`Flight`/`Commute`, any other `fixed` Commitment, or **any** active planned `Sleep Block` → `409 commitment_conflict` with `commitment_id`, `conflicts`, `conflict_intervals`, `conflict_count`, `written:false`, zero writes. A `flexible` Commitment overlapping another `flexible` Commitment is allowed.
4. Validate `title` and `target_pct` (after the conflict check).
5. Determine visible bounds for cropped `Flexible` Commitments: if a `Flexible` Commitment is classified `cropped_left` or `cropped_right` against active planned Sleep Blocks, omitted bounds default to the visible remaining window (the projection's effective start/end converted back to UTC bounds); supplied bounds apply to that visible window.
6. Persist `timing` unchanged (`fixed` stays `fixed`, `flexible` stays `flexible`), set `payload.locked = (timing == "fixed")`, synchronize the single linked peak to the new visible start/end and `target_pct` (default `150.0`, internal `tau_hours=0.5`). Bump `input_revision`.
7. If the visible interval changed, record pending-replan spans `[old visible span, new span]` with action `"drag"`; title/`target_pct`-only edits record no pending segment.

**Success response (`200`)**

Commitment object fields (§3.1) plus:

`input_revision`, `base_revision`, `previous_input_revision`, `applied:true`, `written:true`, `pending_replan_segments`, `pending_replan`, `replan_required` (`bool(pending_replan_segments)`), `auto_locked:false`, `authority_preserved:true`, `previous_start_utc`, `previous_end_utc`, `linked_peak_synced:true`, `idempotency_key`.

### 4.4 Commitment lock / unlock / authority / delete

All write endpoints accept optional body `MutationRequest` (`input_revision`, `idempotency_key`, `locked`, `timing`, `authority`; fields not used by a given endpoint are ignored) and also honor the header/query fallback rules in §1.2–§1.3.

| Endpoint | Behavior |
| --- | --- |
| `POST /api/v1/commitments/{commitment_id}/lock` | Re-validates `find_interval_conflicts` (excluding self) before `flexible → fixed`. Conflict → `409 commitment_conflict` (`commitment_id`, `conflicts`, `conflict_intervals`, `conflict_count`, `written:false`). On success sets `timing:"fixed"`, `locked:true`, syncs peak to current bounds, bumps revision. Does **not** record a new pending segment and does **not** clear existing segments. If already `fixed` → no-op response `applied:false`, `written:false`, `already_locked:true`, revision unchanged. |
| `POST /api/v1/commitments/{commitment_id}/unlock` | Transitions `fixed → flexible` (sets `timing:"flexible"`, `locked:false`), syncs peak to the same visible bounds. Never restores previously cropped duration (`duration_restored:false`). Records pending segment `[start,end)` action `"unfix"`, bumps revision. If already `flexible` → no-op `applied:false`, `written:false`, `already_unlocked:true`, `duration_restored:false`, revision unchanged. |
| `PATCH` or `POST /api/v1/commitments/{commitment_id}/authority` | Body must resolve authority: `locked` boolean (`true`/`false`) wins; else `timing` in `("fixed","locked")` → lock / `("flexible","unlocked")` → unlock; else `authority` in `("fixed","locked","true",true)` → lock / `("flexible","unlocked","false",false)` → unlock. Missing/unparseable → `400 invalid_authority` (`{"error_code","error","message"}`, no `written` key). On success delegates to the same lock/unlock semantics above; response includes `authority` (`"fixed"` or `"flexible"`). |
| `DELETE /api/v1/commitments/{commitment_id}` or `POST /api/v1/commitments/{commitment_id}/delete` | Missing/non-effective → `404 commitment_not_found`. Soft-retracts the event (`retracted=1`, reason `"user deleted commitment"`), records pending segment `[start,end)` action `"refuse"` with `item_id=commitment_id`, bumps revision. No hard-conflict check. Response includes commitment snapshot + `deleted:true`, `applied:true`, `written:true`, revision fields, pending fields, `replan_required`, `commitment:null`, `linked_peak_removed:true`, `idempotency_key`. A previously cropped Flexible item is deleted as-is; no old sleep is resurrected and independent landscape pulls are not edited. |

**Common response fields for lock / unlock / authority**

Commitment object fields (§3.1) plus `input_revision`, `base_revision`, `previous_input_revision`, `applied`, `written`, `pending_replan_segments`, `pending_replan`, `replan_required`, `authority` (target timing), `duration_restored:false`, `start_utc`, `end_utc`, `idempotency_key`; no-op responses add `already_locked:true` or `already_unlocked:true` and set `applied:false`, `written:false`.

### 4.5 Sleep Block lock / unlock / delete

Path parameter `block_id` matches an effective planned Sleep Block by **any** of: `event_id`, stored payload `block_id`, or `timeline-sleep-<event_id>`. All endpoints accept optional `MutationRequest` body and header/query fallbacks.

| Endpoint | Behavior |
| --- | --- |
| `POST /api/v1/sleep/blocks/{block_id}/lock` (alias `/api/v1/sleep-blocks/{block_id}/lock`) | Missing → `404 sleep_block_not_found`. If already `fixed` → no-op `applied:false`, `written:false`, `already_locked:true`, revision unchanged. Otherwise re-validates `find_sleep_conflicts` (excluding self): overlaps with `Duty`/`Flight`/`Commute`, any `fixed` Commitment, or any other active planned Sleep Block → `409 sleep_block_conflict` with `block_id` (requested identifier), `sleep_block_id` (event ID), `conflicts`, `conflict_intervals`, `conflict_count`, `written:false`. On success sets `timing:"fixed"`, `locked:true`, `pinned:true`, bumps revision; no pending segment recorded and existing segments are not cleared. |
| `POST /api/v1/sleep/blocks/{block_id}/unlock` (alias `/api/v1/sleep-blocks/{block_id}/unlock`) | Missing → `404 sleep_block_not_found`. If already `flexible` → no-op `applied:false`, `written:false`, `already_unlocked:true`, `duration_restored:false`, revision unchanged. Otherwise sets `timing:"flexible"`, `locked:false`, `pinned:false`, keeps the same interval, records pending segment `[start,end)` action `"unfix"` (`item_id = payload.block_id or event_id`), bumps revision. Never restores previously cropped duration. |
| `DELETE /api/v1/sleep/blocks/{block_id}` (aliases `DELETE /api/v1/sleep-blocks/{block_id}`, `POST /api/v1/sleep/blocks/{block_id}/delete`, `POST /api/v1/sleep-blocks/{block_id}/delete`) | Missing → `404 sleep_block_not_found`. Soft-retracts the sleep row (`retracted=1`, reason `"user deleted sleep block"`), records pending segment `[start,end)` action `"refuse"` (`item_id = payload.block_id or event_id`), bumps revision. Leaves a clean gap; no old sleep is restored and no landscape mutation occurs (`landscape_mutated:false`, `old_sleep_restored:false`). Response includes Sleep Block snapshot + `deleted:true`, `applied:true`, `written:true`, revision fields, pending fields, `replan_required`, `sleep_block:null`, `idempotency_key`. |

**Response fields for sleep lock / unlock / authority**

Full Sleep Block object (§3.2) plus `input_revision`, `base_revision`, `previous_input_revision`, `applied`, `written`, `pending_replan_segments`, `pending_replan`, `replan_required`, `start_utc`, `end_utc`, `idempotency_key`; unlock responses also include `duration_restored:false`, and no-op unlock adds `already_unlocked:true`; no-op lock adds `already_locked:true`.

There is **no** `PATCH` endpoint for Sleep Block start/end time in this backend. Precise interval editing in the drawer applies to Commitments; Sleep Block changes are expressed through lock/unlock/delete and deterministic `/replan`.

### 4.6 State, observation and timeline reads

**`GET /api/v1/schedule/state`** and identical aliases: `GET /api/v1/schedule/pending-replan`, `GET /api/v1/schedule`, `GET /api/v1/timeline`, `GET /api/v1/timeline/state`, `GET /api/v1/timeline/schedule`, `GET /timeline/schedule/state`, `GET /timeline/sleep/state`.

- Query parameter: `user_id` (required non-empty string; missing/blank → 400 `invalid_user`).
- Response (`200`, sanitized):

| Field | Type | Notes |
| --- | --- | --- |
| `user_id` | string | Echo |
| `input_revision` | integer | Current revision |
| `pending_replan_segments` | Segment[] | Ordered by start, end, segment_id |
| `pending_replan` | Summary | §3.3 |
| `has_pending_replan` | boolean | `bool(pending_replan_segments)` |
| `commitments` | Commitment[] | Active effective Commitments sorted by `start_utc`, `id` |
| `sleep_blocks` | Full Sleep Block[] | Active effective planned Sleep Blocks sorted by `start_utc`, `end_utc`, `block_id` |

**`GET /api/v1/commitments?user_id=...`** — same validation/error as state; returns subset `{user_id, input_revision, pending_replan_segments, pending_replan, has_pending_replan, commitments}` (no `sleep_blocks`).

**`GET /api/v1/sleep/blocks?user_id=...`** — same validation/error as state; returns subset `{user_id, input_revision, pending_replan_segments, pending_replan, has_pending_replan, sleep_blocks}` (no `commitments`).

**`GET /timeline/schedule/events`** — query `user_id` (required), `window_start` (required), `window_end` (required), `include_history` (bool, default `false`). Returns `ScheduleEvent.to_dict()` array. When `user_id` is present, sets response headers `X-Input-Revision`, `X-Rooster-Input-Revision` (string integers), and `X-Pending-Replan-Segments` (JSON string of pending segment array). This endpoint also supplies `Duty`/`Flight`/`Commute` strips (`title` values `duty`, `flight`, `commute`; schedule span from `occurred_at_utc` to payload `end_utc`/`duty_end`/arrival).

**`GET /timeline/sleep/events`** — query `user_id` (optional, but a non-string/omitted value used for listing triggers `{"error":"INVALID_INPUT","message":"user_id must be a string"}`), `window_start` (optional), `window_end` (optional), `include_history` (bool, default `false`), `include_end_utc` (bool, default `false`). Returns `ScheduleEvent.to_dict()` array; when `include_end_utc=true`, each item adds `sleep_end_utc` (UTC ISO with `Z`). When `user_id` is supplied, sets the same three revision/pending headers as above.

**`ScheduleEvent.to_dict()` fields**: `event_id`, `track`, `user_id`, `dedupe_key`, `occurred_at_utc`, `local_time`, `timezone`, `source`, `status`, `title`, `payload`, `supersedes`, `superseded_by`, `retracted`, `retracted_at`, `retracted_reason`, `created_at`, `updated_at`, `confirmation`, `realization`, `created_in_txn`, `retired_in_txn`, `duty_start_utc`, `duty_end_utc`.

**Timeline event write/read transport (supporting routes)**

| Route | Request | Response |
| --- | --- | --- |
| `POST /timeline/schedule/events` | `IngestRequest`: `user_id` (str), `dedupe_key` (str), `occurred_at` (str), `timezone` (str), `source` (str: `manual`→`user`, `roster`→`system`, accepted `system\|user\|agent\|baseline`), `status` (str), `title` (str), `payload` (object \| null) | `ScheduleEvent.to_dict()`; `title:"flight"` triggers commute sync |
| `POST /timeline/schedule/events/{event_id}/correct` | `CorrectRequest`: `occurred_at`, `timezone`, `status`, `title` (all str), `payload` (object \| null) | `ScheduleEvent.to_dict()`; generated commute events reject manual correction (`400`); flight changes resync commutes |
| `POST /timeline/schedule/events/{event_id}/retract` | `RetractRequest`: `reason` (str \| null) | `ScheduleEvent.to_dict()`; generated commute events reject manual retraction (`400`); flight retraction resyncs commutes |
| `GET /timeline/schedule/events/{event_id}` | query `resolve_head` (bool, default `false`) | `ScheduleEvent.to_dict()` |
| `POST /timeline/sleep/events` | `SleepIngestRequest` (all optional `Any` body fields): `user_id`, `dedupe_key`, `sleep_start`, `sleep_end`, `timezone`, `source` (the route always records sleep source as `"user"`); validation failures return `400 {"error":"INVALID_INPUT"\|"UNKNOWN_TIMEZONE","message":...}` | `ScheduleEvent.to_dict()`; actual sleep changes trim generated commutes |
| `POST /timeline/sleep/events/{event_id}/correct` | `SleepCorrectRequest`: `sleep_start`, `sleep_end`, `timezone` (all optional `Any`) | `ScheduleEvent.to_dict()` |
| `POST /timeline/sleep/events/{event_id}/retract` | `SleepRetractRequest`: `reason` (optional `Any`) | `ScheduleEvent.to_dict()` |
| `GET /timeline/sleep/events/{event_id}` | query `resolve_head` (bool, default `false`) | `ScheduleEvent.to_dict()` |

### 4.7 App drawer utilities (live backend routes)

**`POST /api/v1/commute/settings`**

- Request `Settings`: `user_id` (str), `homeport` (str; stripped/uppercased; must be a supported IATA key in `AIRPORT_TIMEZONES` else 400 `validation_error`), `commute_minutes` (number \| null; null allowed, else must be `0 <= minutes <= 1440` else 400 `validation_error`).
- Persists `profile_json.homeport`, `profile_json.commute_minutes`, `profile_json.home_timezone = AIRPORT_TIMEZONES[homeport]`; bumps `input_revision` when any of those values change; synchronizes generated commute rows from future flight rows.
- Response: `{status, created, removed, trimmed, missing_airports, home_timezone}` where `status` is normally `"generated"` (from `sync_commutes`).

**`POST /api/v1/baseline/generate`**

- Request `BaselineRequest`: `user_id` (str min length 1), `start_date` (`YYYY-MM-DD` date), `profile` (object \| null).
- Generates baseline planned sleep events for the 14-day span `start_date .. start_date + 13 days` (deduplicating existing `baseline:<date>` events).
- Response: `{status:"profile_required", created:0}` when the profile lacks `home_timezone`, `preferred_sleep_start_hour`, or `sleep_need_hours`; otherwise `{status:"generated", created:int, profile_changed:bool, skipped_dates:string[]}`. Invalid body/date/timezone → 400 `validation_error` envelope.

**`POST /api/v1/baseline/roster-month`**

- Request `MonthBaselineRequest`: `user_id` (str min length 1), `month` (str matching `^\d{4}-(0[1-9]|1[0-2])$`), `profile` (object \| null).
- Checks `roster_confirmations` for `(user_id, coverage_month=month)`; absent → `{status:"no_roster", created:0}`; present → generates that month's `generate_baseline` result (same two shapes as above).

**`POST /api/v1/roster/preview`** (multipart form)

- Parts: `file` (required upload: PDF/PNG/JPEG), `home_timezone` (optional IANA string), `airport_timezone_map` (optional JSON-object string of 3-letter uppercase IATA → IANA), `roster_year` (optional int 1..9999), `roster_month` (optional int 1..12).
- Preview only: nothing is persisted. Response contract version `roster-preview-v1`: `{proposed_events, unresolved_items, warnings, meta}`. `meta` keys: `model`, `file_sha256`, `file_size_bytes`, `content_type`, `render:{dpi, pages_rendered, pdf_page_count}`, `usage`, `http_attempts`, `streamed`, `elapsed_seconds`, `roster_parser_version`, `contract_version`, `limits:{max_upload_bytes, max_pages, render_dpi}`.
- Errors use `{error_code, message, field:null, request_id}` with codes/statuses tabulated in §7.

**`POST /api/v1/roster/preview/stream`**

- Same multipart form. Returns `text/event-stream` (status 200) with `data: <json>\n\n` events: `{type:"progress", stage:...}`, `{type:"complete", result:<preview envelope>}`, or `{type:"error", error:<code>, message, request_id}`.

**`POST /api/v1/roster/confirm`**

- Request `RosterConfirmation`: `user_id` (str min length 1), `file_sha256` (str pattern `^[a-fA-F0-9]{64}$`), `coverage_month` (str pattern `YYYY-MM`), `proposal` (object), `profile` (object \| null).
- Dedupe by `(user_id, file_sha256.lower(), coverage_month)`: same proposal JSON returns stored result (and regenerates `baseline` when `profile` supplied); different proposal JSON → `409 confirmation_conflict`.
- New confirmation validates `proposal.proposed_events` is a list of objects (else `400 invalid_proposal`), imports complete `flight`/`duty` events, records incomplete/invalid items under `pending_items`, runs commute sync and baseline generation.
- Response keys: `import_id`, `coverage_month`, `imported:[{event_id, title, occurred_at_utc}]`, `pending_items:[{seq, reason, fields}]` (`reason` `"invalid_event"` or `"incomplete_event"`), `duplicates:[]`, `unresolved_items` (from `proposal.unresolved_items` or `[]`), `blank_days:[]`, `baseline` (baseline generation result), `commute` (`sync_commutes` result).

**`GET /api/v1/roster/confirmations?user_id=...`**

- Query `user_id` required; blank → `400 {"error_code":"invalid_user","message":"User ID is required"}`.
- Response: array of `{confirmation_id, file_sha256, coverage_month, proposal, result, created_at}` ordered by `created_at DESC`.

**`GET /healthz`** — `{"status":"ok"}`.

---

## 5. End-to-End Walkthrough (MVP Gym Example)

Environment for all examples: user `Eva`, UTC server/hidden test timezone, `reference_time_utc = "2026-06-01T07:00:00Z"`, deterministic `MockProvider`, isolated SQLite database, `ROSTER_IMPORT_PATH`/production nothing else. Values below were captured from the live FastAPI app; timestamps like `created_at` and random event UUIDs vary per run.

### Step 0 — Seed a read-only Duty strip

`POST /timeline/schedule/events` (idempotency not required on this legacy ingest route):

```json
{
  "user_id": "Eva",
  "dedupe_key": "duty-1",
  "occurred_at": "2026-06-02T09:00:00",
  "timezone": "UTC",
  "source": "system",
  "status": "planned",
  "title": "duty",
  "payload": {"end_utc": "2026-06-02T12:00:00Z"}
}
```

Response: `ScheduleEvent.to_dict()` with `occurred_at_utc:"2026-06-02T09:00:00Z"` (UTC normalized). Duty strips are rendered read-only from this event stream.

### Step 1 — Natural-language `propose` commits directly

Request:

```json
POST /api/v1/schedule/propose
Idempotency-Key: gym-turn-1
{
  "user_id": "Eva",
  "message": "明天下午两点到六点找个时间健身",
  "reference_time_utc": "2026-06-01T07:00:00Z",
  "horizon_hours": 48,
  "input_revision": 1
}
```

Abridged `200` response (`status:"committed"`, `input_revision:2`; alias keys `commitment_changes`/`commitment_diffs`, `reply`/`message`, `sleep_plan_diff`/`sleep_plan_blocks`, `objective_metrics_summary`/`metrics` duplicate the shown values):

```json
{
  "status": "committed",
  "user_id": "Eva",
  "base_revision": 1,
  "previous_input_revision": 1,
  "input_revision": 2,
  "applied": true,
  "written": true,
  "commitments": [
    {
      "action": "create",
      "id": "commitment-1",
      "commitment_id": "commitment-1",
      "title": "gym",
      "timing": "flexible",
      "proposed_timing": "flexible",
      "locked": false,
      "flexible": true,
      "start_utc": "2026-06-02T15:30:00Z",
      "end_utc": "2026-06-02T16:00:00Z",
      "effective_start_utc": "2026-06-02T15:30:00Z",
      "effective_end_utc": "2026-06-02T16:00:00Z",
      "visible_start_utc": "2026-06-02T15:30:00Z",
      "visible_end_utc": "2026-06-02T16:00:00Z",
      "proposed_start_utc": "2026-06-02T15:30:00Z",
      "proposed_end_utc": "2026-06-02T16:00:00Z",
      "requested_start_utc": "2026-06-02T15:00:00Z",
      "requested_end_utc": "2026-06-02T16:00:00Z",
      "draft_start_utc": "2026-06-02T15:00:00Z",
      "draft_end_utc": "2026-06-02T16:00:00Z",
      "previous_start_utc": null,
      "previous_end_utc": null,
      "original_start_utc": "2026-06-02T15:00:00Z",
      "original_end_utc": "2026-06-02T16:00:00Z",
      "intrusion_status": "cropped_left",
      "remaining_minutes": 30.0,
      "cropped_minutes": 30.0,
      "original_minutes": 60.0,
      "current_duration_minutes": 30.0,
      "duration_minutes": 30.0,
      "timezone": "UTC"
    }
  ],
  "applied_commitments": [
    {
      "action": "create",
      "id": "commitment-1",
      "commitment_id": "commitment-1",
      "title": "gym",
      "timing": "flexible",
      "locked": false,
      "flexible": true,
      "start_utc": "2026-06-02T15:30:00Z",
      "end_utc": "2026-06-02T16:00:00Z",
      "timezone": "UTC",
      "duration_minutes": 30.0,
      "linked_peak": {
        "peak_id": "commitment:commitment-1:peak",
        "start_utc": "2026-06-02T15:30:00Z",
        "end_utc": "2026-06-02T16:00:00Z"
      }
    }
  ],
  "sleep_plan": {
    "blocks": [
      {
        "block_id": "sleep-plan-1",
        "start_utc": "2026-06-02T14:00:00Z",
        "end_utc": "2026-06-02T15:30:00Z",
        "role": "main",
        "pinned": true,
        "timing": "flexible",
        "locked": false,
        "flexible": true,
        "duration_minutes": 90.0
      }
    ],
    "previous_blocks": [],
    "current_blocks": [],
    "changes": {
      "added": [
        {
          "block_id": "sleep-plan-1",
          "start_utc": "2026-06-02T14:00:00Z",
          "end_utc": "2026-06-02T15:30:00Z",
          "role": "main",
          "pinned": true,
          "timing": "flexible",
          "locked": false,
          "flexible": true,
          "duration_minutes": 90.0
        }
      ],
      "removed": [],
      "changed": [],
      "has_changes": true
    },
    "added": [
      {
        "block_id": "sleep-plan-1",
        "start_utc": "2026-06-02T14:00:00Z",
        "end_utc": "2026-06-02T15:30:00Z",
        "role": "main",
        "pinned": true,
        "timing": "flexible",
        "locked": false,
        "flexible": true,
        "duration_minutes": 90.0
      }
    ],
    "removed": [],
    "changed": [],
    "has_changes": true
  },
  "sleep_blocks": [
    {
      "block_id": "sleep-plan-1",
      "start_utc": "2026-06-02T14:00:00Z",
      "end_utc": "2026-06-02T15:30:00Z",
      "role": "main",
      "pinned": true,
      "timing": "flexible",
      "locked": false,
      "flexible": true,
      "duration_minutes": 90.0
    }
  ],
  "changed_sleep_ids": ["sleep-plan-1"],
  "unchanged_sleep_ids": [],
  "removed_sleep_ids": [],
  "fixed_commitment_ids": [],
  "flexible_commitment_ids": ["commitment-1"],
  "assistant_message": "已为你在 2026-06-02T15:00:00Z 至 2026-06-02T16:00:00Z 创建灵活日程「gym」，并生成更新后的睡眠计划供你确认。",
  "has_changes": true,
  "agent_steps": 5,
  "tools_used": ["observe", "modify_commitment", "modify_sleep", "search"],
  "idempotency_key": "gym-turn-1"
}
```

`objective_metrics` contains `w_eff`, `exceedance_hours`, `reserve_score_end`, `intended_waking_hours` plus nested `objective`/`intent`/`raw_metrics`; `changes.commitments` duplicates `commitments`; `changes.sleep_plan` duplicates `sleep_plan`; `sleep_plan.added` duplicates `sleep_plan.changes.added`.

### Step 2 — Single-side Flexible cropping projection (`15:00–16:00` → visible `15:30–16:00`)

The agent requested `15:00–16:00Z`, while the planned Sleep Block occupies `14:00–15:30Z`. Because the overlap is one-sided, the persisted Commitment window is the visible remainder `15:30–16:00Z`:

- `requested_start_utc: "2026-06-02T15:00:00Z"`, `requested_end_utc: "2026-06-02T16:00:00Z"`
- `start_utc` / `end_utc` (and `effective_*`, `visible_*`, `proposed_*`): `"2026-06-02T15:30:00Z"` .. `"2026-06-02T16:00:00Z"`
- `intrusion_status: "cropped_left"`, `original_minutes: 60.0`, `cropped_minutes: 30.0`, `remaining_minutes: 30.0`, `duration_minutes: 30.0`
- Future edits to this `Flexible` Commitment apply to its visible window; a new Sleep Block that would mid-split or fully cover it makes `/propose` return `409 proposal_conflict` or `/replan` return `409 replan_infeasible` (`forbidden_commitment_projection`).

### Step 3 — Authority-preserving drag + pending-replan segment

Vertical drag adjusts time without changing authority. Request:

```json
PATCH /api/v1/commitments/commitment-1
Idempotency-Key: drag-gym-1
{
  "start_utc": "2026-06-02T15:30:00Z",
  "end_utc": "2026-06-02T16:30:00Z",
  "input_revision": 2
}
```

Response `200` (abridged to contract-relevant fields):

```json
{
  "id": "commitment-1",
  "commitment_id": "commitment-1",
  "title": "gym",
  "kind": "commitment",
  "timing": "flexible",
  "locked": false,
  "flexible": true,
  "start_utc": "2026-06-02T15:30:00Z",
  "end_utc": "2026-06-02T16:30:00Z",
  "duration_minutes": 60.0,
  "timezone": "UTC",
  "linked_peak": {
    "peak_id": "commitment:commitment-1:peak",
    "start_utc": "2026-06-02T15:30:00Z",
    "end_utc": "2026-06-02T16:30:00Z",
    "synced": true
  },
  "linked_peak_id": "commitment:commitment-1:peak",
  "input_revision": 3,
  "base_revision": 2,
  "previous_input_revision": 2,
  "applied": true,
  "written": true,
  "pending_replan_segments": [
    {
      "segment_id": "segment-e5ad7428fc1849c0",
      "start_utc": "2026-06-02T15:30:00Z",
      "end_utc": "2026-06-02T16:30:00Z",
      "duration_minutes": 60.0,
      "action": "drag",
      "actions": ["drag"],
      "item_ids": ["commitment-1"],
      "created_at": "2026-12-27T11:41:18Z",
      "updated_at": "2026-12-27T11:41:18Z"
    }
  ],
  "pending_replan": {
    "active": true,
    "count": 1,
    "segments": ["<same segment object>"],
    "window_start_utc": "2026-06-02T15:30:00Z",
    "window_end_utc": "2026-06-02T16:30:00Z"
  },
  "replan_required": true,
  "auto_locked": false,
  "authority_preserved": true,
  "previous_start_utc": "2026-06-02T15:30:00Z",
  "previous_end_utc": "2026-06-02T16:00:00Z",
  "linked_peak_synced": true,
  "idempotency_key": "drag-gym-1"
}
```

The item stays `Flexible` (`auto_locked:false`, `authority_preserved:true`); `replan_required:true` illuminates the bottom “重排睡眠” action.

### Step 4 — Hard-conflict drag returns `409` and fronts snap back

Dragging onto the seeded Duty (`09:00–12:00Z`):

```json
PATCH /api/v1/commitments/commitment-1
Idempotency-Key: conflict-sleep-1
{
  "start_utc": "2026-06-02T09:30:00Z",
  "end_utc": "2026-06-02T10:30:00Z",
  "input_revision": 3
}
```

`409` response (zero writes; `input_revision` remains 3):

```json
{
  "error_code": "commitment_conflict",
  "error": "COMMITMENT_CONFLICT",
  "message": "the edited Commitment overlaps an immovable hard boundary or active planned sleep block",
  "commitment_id": "commitment-1",
  "conflicts": [
    {
      "kind": "duty",
      "type": "duty",
      "id": "077f3fbc-8134-46de-b1f6-6f138736e135",
      "event_id": "077f3fbc-8134-46de-b1f6-6f138736e135",
      "start_utc": "2026-06-02T09:00:00Z",
      "end_utc": "2026-06-02T12:00:00Z",
      "overlap_start_utc": "2026-06-02T09:30:00Z",
      "overlap_end_utc": "2026-06-02T10:30:00Z",
      "overlap_minutes": 60.0
    }
  ],
  "conflict_intervals": ["<same conflict objects>"],
  "conflict_count": 1,
  "written": false
}
```

Frontend snaps the card back to its last server-confirmed `15:30–16:30Z` position and shows a conflict toast.

### Step 5 — Right-swipe lock re-validates conflicts and keeps pending segments

```json
POST /api/v1/commitments/commitment-1/lock
Idempotency-Key: lock-gym-1
{"input_revision": 3}
```

Response `200` (abridged):

```json
{
  "id": "commitment-1",
  "commitment_id": "commitment-1",
  "title": "gym",
  "kind": "commitment",
  "timing": "fixed",
  "locked": true,
  "flexible": false,
  "start_utc": "2026-06-02T15:30:00Z",
  "end_utc": "2026-06-02T16:30:00Z",
  "duration_minutes": 60.0,
  "input_revision": 4,
  "base_revision": 3,
  "previous_input_revision": 3,
  "applied": true,
  "written": true,
  "pending_replan_segments": [
    {
      "segment_id": "segment-e5ad7428fc1849c0",
      "start_utc": "2026-06-02T15:30:00Z",
      "end_utc": "2026-06-02T16:30:00Z",
      "duration_minutes": 60.0,
      "action": "drag",
      "actions": ["drag"],
      "item_ids": ["commitment-1"]
    }
  ],
  "pending_replan": {"active": true, "count": 1, "window_start_utc": "2026-06-02T15:30:00Z", "window_end_utc": "2026-06-02T16:30:00Z"},
  "replan_required": true,
  "authority": "fixed",
  "duration_restored": false,
  "idempotency_key": "lock-gym-1"
}
```

If locking would overlap Duty/Commute/fixed Commitment/planned Sleep Block, the server returns `409 commitment_conflict` with `written:false` and the card stays `Flexible`; existing pending segments are never cleared by `Fix`.

### Step 6 — Long-press unlock changes authority only (never restores cropped duration)

After Step 5 lock, long-pressing the settled strip unlocks it (`fixed → flexible`) at the current visible interval; it never restores a previously cropped/requested duration:

```json
POST /api/v1/commitments/commitment-1/unlock
Idempotency-Key: unlock-gym-1
{"input_revision": 4}
```

Abridged `200` response:

```json
{
  "id": "commitment-1",
  "commitment_id": "commitment-1",
  "title": "gym",
  "kind": "commitment",
  "timing": "flexible",
  "locked": false,
  "flexible": true,
  "start_utc": "2026-06-02T15:30:00Z",
  "end_utc": "2026-06-02T16:30:00Z",
  "duration_minutes": 60.0,
  "input_revision": 5,
  "base_revision": 4,
  "previous_input_revision": 4,
  "applied": true,
  "written": true,
  "pending_replan_segments": [
    {
      "segment_id": "segment-aa138f1cf12946ce",
      "start_utc": "2026-06-02T15:30:00Z",
      "end_utc": "2026-06-02T16:30:00Z",
      "duration_minutes": 60.0,
      "action": "drag",
      "actions": ["unfix", "drag"],
      "item_ids": ["commitment-1"],
      "created_at": "2026-12-27T11:41:18Z",
      "updated_at": "2026-12-27T11:41:18Z"
    }
  ],
  "pending_replan": {"active": true, "count": 1, "window_start_utc": "2026-06-02T15:30:00Z", "window_end_utc": "2026-06-02T16:30:00Z"},
  "replan_required": true,
  "authority": "flexible",
  "duration_restored": false,
  "idempotency_key": "unlock-gym-1"
}
```

The item returns to a floating `Flexible` card at the current visible interval (`15:30–16:30Z` after the Step 3 drag; on the pre-drag cropped item the same call keeps `15:30–16:00Z`, never expanding back to `15:00–16:00Z`). `duration_restored:false` confirms no cropped duration was resurrected. The unlock span coincides with the earlier drag span, so the merged segment contains actions `["unfix","drag"]` (order across equal-span merge is internal segment order; `action` mirrors the last list entry, while both actions are present).

### Step 7 — Segmented pending-replan persistence across refresh and distant days

After dragging Day 1 (`2026-06-01 10:00–11:00Z → 10:15–11:15Z`) and Day 10 (`2026-06-10 10:00–11:00Z → 10:15–11:15Z`), both changes merge old + new spans and persist as two separate segments. `GET /api/v1/schedule/state?user_id=Eva` (excerpt):

```json
{
  "user_id": "Eva",
  "input_revision": 4,
  "pending_replan_segments": [
    {
      "segment_id": "segment-4b5d9b745f6647d6",
      "start_utc": "2026-06-01T10:00:00Z",
      "end_utc": "2026-06-01T11:15:00Z",
      "duration_minutes": 75.0,
      "action": "drag",
      "actions": ["drag"],
      "item_ids": ["c-day1"],
      "created_at": "2026-12-27T11:37:13Z",
      "updated_at": "2026-12-27T11:37:13Z"
    },
    {
      "segment_id": "segment-78b728829b4c4971",
      "start_utc": "2026-06-10T10:00:00Z",
      "end_utc": "2026-06-10T11:15:00Z",
      "duration_minutes": 75.0,
      "action": "drag",
      "actions": ["drag"],
      "item_ids": ["c-day10"],
      "created_at": "2026-12-27T11:37:13Z",
      "updated_at": "2026-12-27T11:37:13Z"
    }
  ],
  "pending_replan": {
    "active": true,
    "count": 2,
    "segments": ["<both segment objects>"],
    "window_start_utc": "2026-06-01T10:00:00Z",
    "window_end_utc": "2026-06-10T11:15:00Z"
  },
  "has_pending_replan": true
}
```

The button and segments survive page refresh; a later `/replan` window covering only Day 1 clears/trims Day 1 without disturbing Day 10.

### Step 8 — Deterministic local `/replan`

After the unlock in Step 6, tapping “重排睡眠” calls `/replan` with explicit authorized window(s), no LLM:

```json
POST /api/v1/schedule/replan
Idempotency-Key: replan-1
{
  "user_id": "Eva",
  "input_revision": 5,
  "window_start_utc": "2026-06-02T12:00:00Z",
  "window_end_utc": "2026-06-03T12:00:00Z",
  "max_evaluations": 24,
  "refine_evaluations": 4
}
```

Response `200` (abridged; the window covers the pending `15:30–16:30Z` segment, so pending state is cleared):

```json
{
  "ok": true,
  "status": "replanned",
  "user_id": "Eva",
  "base_revision": 5,
  "previous_input_revision": 5,
  "input_revision": 6,
  "applied": true,
  "written": true,
  "windows": [
    {"window_start_utc": "2026-06-02T12:00:00Z", "window_end_utc": "2026-06-03T12:00:00Z"}
  ],
  "max_blocks": 8,
  "changed_sleep_ids": ["sleep-8ff3e1d7-256"],
  "unchanged_sleep_ids": [],
  "removed_sleep_ids": ["sleep-plan-1"],
  "changed_sleep_blocks": [
    {
      "id": "8ff3e1d7-2561-450c-b9ba-c07d64649466",
      "event_id": "8ff3e1d7-2561-450c-b9ba-c07d64649466",
      "block_id": "sleep-8ff3e1d7-256",
      "track": "sleep",
      "title": "sleep",
      "role": "main",
      "timing": "flexible",
      "locked": false,
      "flexible": true,
      "pinned": false,
      "start_utc": "2026-06-02T23:00:00Z",
      "end_utc": "2026-06-03T07:00:00Z",
      "duration_minutes": 480.0,
      "timezone": "UTC",
      "realization": "planned",
      "source": "replan"
    }
  ],
  "unchanged_sleep_blocks": [],
  "pending_replan_segments": [],
  "pending_replan": {"active": false, "count": 0, "segments": [], "window_start_utc": null, "window_end_utc": null},
  "has_pending_replan": false,
  "solver": {
    "deterministic": true,
    "llm_used": false,
    "evaluations": 24,
    "gate_passing_evaluations": 7,
    "windows": [
      {
        "window_start_utc": "2026-06-02T12:00:00Z",
        "window_end_utc": "2026-06-03T12:00:00Z",
        "window_hours": 24.0,
        "max_blocks": 8,
        "evaluations": 24,
        "gate_passing_evaluations": 7
      }
    ]
  },
  "idempotency_key": "replan-1"
}
```

Only new/changed sleep blocks appear in `changed_sleep_blocks` (floating cards); unchanged blocks stay settled. With a window that does not cover existing pending segments, those segments remain in `pending_replan_segments`/`pending_replan` and `has_pending_replan:true`. With a window covering only part of the schedule, fixed blocks, boundary-straddling blocks, and out-of-window blocks remain byte-identical and appear under `unchanged_sleep_ids`/`unchanged_sleep_blocks`.

### Step 9 — Left-swipe delete leaves a gap with no resurrection

Deleting a Commitment (`DELETE /api/v1/commitments/{id}`) or Sleep Block (`DELETE /api/v1/sleep/blocks/{block_id}`) retracts the event and returns `deleted:true`, `sleep_block:null`/`commitment:null`, and pending segment action `"refuse"` with `replan_required:true`; recreating old replaced sleep is never attempted (`old_sleep_restored:false` on sleep deletion, `landscape_mutated:false`). The deleted item disappears from subsequent state reads; no new item is inserted in its place.

---

## 6. Frontend Gesture & State-Flow Mapping

| Gesture / UI event | HTTP call | Success UI | Failure UI |
| --- | --- | --- | --- |
| Natural-language input submit | `POST /api/v1/schedule/propose` with current `input_revision` + `Idempotency-Key` | Render returned `commitments[]`: `timing:"fixed"` as settled strips, `timing:"flexible"` as floating cards; render `sleep_plan.blocks` (`changed_sleep_ids`) as floating proposed sleep cards / strips | `409 stale_input_revision` → refetch state and re-submit with new revision; `409 proposal_conflict` → refetch, no optimistic items; `502 agent_provider_error` → keep text, show retry |
| Swipe right on `Flexible` card (`Fix`) | `POST /api/v1/commitments/{id}/lock` or `POST /api/v1/sleep/blocks/{id}/lock` | Item sinks to solid `Fixed` strip (`locked:true`); existing pending segments preserved; no new pending segment | `409 commitment_conflict`/`sleep_block_conflict` → snap card back, toast overlap; `409 stale_input_revision` → refetch + snap back |
| Swipe left on `Flexible` card (`Refuse`/delete) | `DELETE /api/v1/commitments/{id}` or `DELETE /api/v1/sleep/blocks/{id}` | Card disappears, gap remains; pending segment `refuse` added; “重排睡眠” lights up | `404 *_not_found` → remove locally + refetch; `409 stale_input_revision` → refetch |
| Drag card vertically (commitment time adjust) | `PATCH /api/v1/commitments/{id}` (`start_utc`, `end_utc`, `input_revision`, `Idempotency-Key`) | Update card bounds; authority unchanged (`auto_locked:false`); linked peak synced; pending segment `drag` added; “重排睡眠” lights up | `409 commitment_conflict` → snap back to last confirmed position + toast; `400 invalid_interval` → snap back; `409 stale_input_revision` → refetch + snap back |
| Long-press `Fixed` Commitment or locked Sleep Block (`Unfix`) | `POST /api/v1/commitments/{id}/unlock` or `POST /api/v1/sleep/blocks/{id}/unlock` | Strip pops up into floating card; `timing:"flexible"`, `locked:false`; interval unchanged (`duration_restored:false`); pending segment `unfix` added | `409 stale_input_revision` → refetch; already flexible returns no-op `already_unlocked:true` |
| Bottom drawer time edit (Commitments) | `PATCH /api/v1/commitments/{id}` | Same as drag; `linked_peak_synced:true` | Same as drag; `400 invalid_title`/`invalid_target_pct` show field error |
| Bottom drawer lock/unlock/delete | Same lock/unlock/delete endpoints | Same as gestures | Same as gestures |
| Tap `Duty`/`Commute` strip | No mutation call; read from `GET /timeline/schedule/events` | Read-only drawer; `links`/delete controls hidden | — |
| Tap “重排睡眠” | `POST /api/v1/schedule/replan` with `windows` covering pending segments (or `window_start_utc`/`window_end_utc`), current `input_revision`, `Idempotency-Key` | Update `sleep_blocks`; float only `changed_sleep_blocks` / `changed_sleep_ids`; settled unchanged blocks; clear covered pending state | `409 replan_infeasible` → zero writes, keep pending state/button, show `message`/`reason_code`; `409 stale_input_revision` → refetch state then retry; `400 invalid_write_window` → fix client window |
| `pointercancel` / interrupted gesture | No write call; discard optimistic card state | Card snaps back to last server-confirmed state | — |
| No action on a card | No call | Item remains persisted `Flexible` | — |
| Page refresh | `GET /api/v1/schedule/state?user_id=...` (or `/api/v1/timeline/state`, `/api/v1/timeline`) + `GET /timeline/schedule/events` for Duty/Commute strips | Restore `input_revision`, `pending_replan_segments`/`pending_replan` button state, commitments, sleep blocks | Handle `400 invalid_user` |

**Client concurrency rules**

- Keep one `Idempotency-Key` per logical user gesture/request and retry it verbatim on network failure; generate a new key after changing the request payload or after a successful response.
- Send `input_revision` on every write; on `409 stale_input_revision` refetch state and reapply only after receiving fresh revision (do not retry with stale revision).
- Axis-lock horizontal swipes vs vertical scroll vs drag; cancelled pointers must perform zero writes.
- The bottom “重排睡眠” button is shown when `has_pending_replan` or any mutation response has `replan_required:true`; it is never triggered by no-op, `Fix`/lock, or plain page load without pending segments.

---

## 7. Error Code & Frontend Handling Table

### 7.1 `400 Bad Request`

| `error_code` | Trigger / body highlights | Recommended mobile handling |
| --- | --- | --- |
| `validation_error` | Pydantic body/query validation (e.g. missing `user_id`, malformed forecast fields, bad route parameter shapes); body `{error_code, message:"Request body failed validation", field, request_id}`. Also wraps plain `HTTPException` details on utility/timeline routes (`field:null`) | Keep form state, highlight `field`, show message; do not retry unchanged payload |
| `missing_input_revision` | Write body/header/query lacks revision; `written:false` | Client bug/guard; fetch state/revision, ensure all writes attach `input_revision` |
| `invalid_input_revision` | Revision not non-negative int (or bool/string non-digits); `written:false` | Fix client payload; fetch state |
| `missing_idempotency_key` | Write lacks non-empty key; `written:false` | Generate/attach `Idempotency-Key` and retry once |
| `invalid_user` | Blank/missing `user_id` on propose/replan/state reads; state has `written:false` | Prompt/repair profile; do not write |
| `invalid_message` | Propose message/user_message/text all missing or blank | Keep text field, ask user to enter a message |
| `invalid_timestamp` | Bad ISO timestamp in propose reference, PATCH bounds, interval fields | Keep previous value; show invalid time toast |
| `unknown_timezone` | Unrecognized IANA timezone (profile/request) | Open Home Port settings; do not alter schedule |
| `invalid_horizon` | `horizon_hours <= 0` | Client validation; default 48 |
| `invalid_request` | `ValueError` during propose preparation (sanitized message) | Show non-destructive error, keep input, allow retry |
| `invalid_interval` (`400`) | `PATCH` has `end_utc <= start_utc` | Snap dragged card back, show time-order toast |
| `invalid_title` | PATCH `title` blank/whitespace | Keep old title; show field error |
| `invalid_target_pct` | PATCH `target_pct` bool/non-numeric/outside `[0,200]` | Keep old value; show field error |
| `invalid_authority` | `/authority` missing or unparseable `locked`/`timing`/`authority` | Fallback to explicit lock/unlock buttons |
| `invalid_write_window` | Replan no window, wrong shape, end ≤ start, or >720 h | Recompute client window from pending segments; do not call `/replan` without explicit window |
| `invalid_replan_params` | `max_evaluations`/`refine_evaluations`/`max_blocks` non-positive or non-integer | Omit optional budgets or pass positive integers |
| `invalid_timezone_context` | Roster preview bad `home_timezone`/`airport_timezone_map` | Fix roster form context |
| `invalid_roster_context` | Roster preview `roster_year` outside 1..9999 or `roster_month` outside 1..12 | Fix date fields |
| `invalid_proposal` | Roster confirm `proposed_events` not list of objects | Re-run preview or fix proposal |
| `INVALID_INPUT` / `UNKNOWN_TIMEZONE` | Sleep/timeline event routes direct kernel envelope `{error, message}` | Show message, keep state |
| `validation_error` (commute) | Commute settings unsupported homeport / `commute_minutes` outside 0..1440 | Keep profile fields, highlight form |

### 7.2 `404 Not Found`

| `error_code` | Trigger / body highlights | Recommended mobile handling |
| --- | --- | --- |
| `commitment_not_found` | PATCH/lock/unlock/authority/delete unknown/retracted/non-effective Commitment; `{error_code, error, message, ...}` (no `written` field unless supplied) | Remove stale card, refetch state, refresh revision |
| `sleep_block_not_found` | Lock/unlock/delete unknown/non-plan/non-effective Sleep Block | Remove stale sleep card, refetch state |
| `EVENT_NOT_FOUND` (sleep/timeline event routes) | Missing event ID on `/timeline/*/events/{event_id}` | Refetch event list |
| FastAPI default `{"detail":"Not Found"}` | Unknown URL or removed legacy `/api/v1/schedule/proposals/...` route | Treat as obsolete endpoint; do not call legacy proposal routes |
| `{"error_code":"validation_error", ...}` on `/timeline/schedule/events/{event_id}` | Domain `EVENT_NOT_FOUND` wrapped by global HTTPException handler | Refetch event list |

### 7.3 `409 Conflict`

| `error_code` | Trigger / body highlights | Recommended mobile handling |
| --- | --- | --- |
| `stale_input_revision` | Any write's `input_revision` != server current; body includes `input_revision`, `current_revision`, `written:false` | Refetch `GET /api/v1/schedule/state`, replace local revision/state, then reattempt the gesture only if still desired; never force-retry stale |
| `idempotency_conflict` | Same key reused with a different request fingerprint; body includes `idempotency_key`, `written:false` | Do not retry same key with new body; fetch state and use a fresh key for the new attempt |
| `commitment_conflict` | PATCH / lock / authority-lock overlaps Duty/Flight/Commute or another fixed Commitment or active planned Sleep Block; body includes `commitment_id`, `conflicts[]`, `conflict_intervals[]`, `conflict_count`, `written:false` | Snap card back to server-confirmed position, keep `Flexible` if lock failed; show concise conflict toast using overlap times; no local mutation persisted |
| `sleep_block_conflict` | Sleep Block lock overlaps Duty/Flight/Commute/fixed Commitment/another planned Sleep Block; body includes `block_id`, `sleep_block_id`, `conflicts[]`, `conflict_intervals[]`, `conflict_count`, `written:false` | Keep Sleep Block `Flexible`; snap back, show conflict toast |
| `proposal_conflict` | Final atomic validation of propose turn failed (hard overlap or forbidden `mid_split`/`fully_covered` Flexible projection or missing committed row); body includes `conflicts[]`, `conflict_intervals[]`, `conflict_count`, `written:false` (missing-update variant has `commitment_id`, `written:false`) | Discard optimistic turn, refetch state; show assistant/conflict message; no partial cards |
| `replan_infeasible` | Solver found no feasible plan or candidate/safety failure; body includes `status:"infeasible"`, `failure_classification:"infeasible"`, `reason_code`, `ok:false`, `applied:false`, `written:false`, unchanged `input_revision`, `changed_sleep_ids:[]`, preserved `pending_replan_segments`/`pending_replan`, optional `forbidden_projections` | **Keep pending-replan segments and button lit**; show failure reason toast; zero writes; allow user to adjust window or constraints and retry |
| `invalid_interval` (`409`) | Stored Commitment/Sleep Block has no valid persisted interval during lifecycle/edit | Refetch state; report data repair needed |
| `confirmation_conflict` | Roster confirm same file+month with different proposal | Show already-confirmed message / load existing confirmation |
| `EVENT_ALREADY_SUPERSEDED` / `EVENT_RETRACTED` | Timeline event correction/retract on superseded/retracted event (sleep direct envelope; schedule wrapped) | Refetch event history |

### 7.4 `422 Unprocessable Entity`

| `error_code` | Trigger / body highlights | Recommended mobile handling |
| --- | --- | --- |
| `pdf_render_error` | Roster preview PDF cannot be decoded/rendered; body `{error_code:"pdf_render_error", message, field:null, request_id}` | Show unreadable PDF message; ask user to re-export/upload a valid PDF or image |

> Note: JSON/Pydantic request validation does **not** return 422 in this backend; `app/main.py` converts `RequestValidationError` to `400 validation_error`. The only 422 producer is roster PDF rendering (`PdfRenderError`).

### 7.5 `502 Bad Gateway`

| `error_code` | Trigger / body highlights | Recommended mobile handling |
| --- | --- | --- |
| `agent_provider_error` | Scheduling Agent provider failure or missing `MINIMAX_API_KEY` during `propose`; body `{error_code:"agent_provider_error", error:"AGENT_PROVIDER_ERROR", message, ...}` sanitized; zero writes | Keep user message, show retry; fetch state to confirm revision unchanged |
| `provider_error` | Roster preview provider returned unusable HTTP response; `{error_code,message,field:null,request_id}` | Show retryable roster parse error, keep file selected |
| `invalid_model_output` | Roster preview provider answered non-contract JSON | Show parse failure; allow retry/re-upload |

### 7.6 Additional statuses from supporting routes

| Status | `error_code` | Scope / trigger | Handling |
| --- | --- | --- | --- |
| `405` | `{"detail":"Method Not Allowed"}` | Wrong HTTP method on a live path | Fix client method/route |
| `413` | `file_too_large` / `too_many_pages` | Roster upload exceeds size/page limits | Show limit message; compress/split upload |
| `415` | `unsupported_file_type` | Roster upload is not PDF/PNG/JPEG | Ask for supported format |
| `503` | `missing_api_key` | Roster preview provider key absent | Show configuration-needed message |
| `504` | `provider_timeout` | Roster preview provider timeout | Retry later; keep file |
| `500` | `roster_internal_error` / `provider_config_error` / `INTERNAL` | Unexpected roster/pipeline or kernel failure | Show generic error; log request_id; do not claim success |

---

## 8. Explicit Non-Goals (Out of Scope for MVP)

- **No whole-turn undo** (“撤销刚才这轮”): no endpoint or server snapshot restore; every direct gesture/propose commit is immediate and persists.
- **No implicit `Waking Landscape` pull on swipe-left sleep rejection**: deleting/rejecting a sleep block retracts it (`refuse` pending segment) and leaves landscape state untouched (`landscape_mutated:false`).
- **No directory edge-handle resizing on mobile cards in v1**: precise interval editing applies to Commitments through the bottom drawer (`PATCH /api/v1/commitments/{id}`); Sleep Blocks have lock/unlock/delete and deterministic `/replan`, no `PATCH` interval endpoint.
- **No minimum remaining duration enforcement / mid-split multi-fragment UI / automatic deletion of fully covered activities**: `mid_split` and `fully_covered` Flexible projections are rejected as forbidden conflicts (`409 proposal_conflict` or `409 replan_infeasible`), not repaired into fragmented cards.
- **No joint activity-position + sleep optimization or personalized waking-value modeling** in the mobile contract; `/replan` is deterministic local sleep-plan search over the authorized window(s).
- **No 30-day rolling-forward with backtrack-on-gate-failure or lookahead-evaluation-vs-action-window solver redesign**; that remains tracked in the separate Layer 3 algorithm Issue. (`/replan` already derives `max_blocks` dynamically from the explicit window when `max_blocks` is omitted.)
- **No native iOS development or external frontend repository edits**.
- **No multi-user authentication** in this contract; requests carry `user_id` explicitly.
- **No embedding of the 5-track physiology panel curves** into the MVP mobile timeline.
- **No legacy whole-proposal accept/reject contract**: those routes are removed and return 404; `propose` commits directly atomically.
- **No Waking Landscape payload exposure**: no response may contain `landscape`, `pulls`, `tau_hours`, `target_pct`, `linked_pull`, `pull_id`, or `terrain` keys/curves; UI must not display or depend on them.
