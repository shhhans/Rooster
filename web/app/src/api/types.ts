export interface RoosterProfile {
  userId: string
  homeTimezone: string
  preferredSleepStartHour: number
  sleepNeedHours: number
  habitWakeLocal: string
  homeport?: string
  commuteMinutes?: number | null
}

export interface BackendProfilePayload {
  home_timezone: string
  preferred_sleep_start_hour: number
  sleep_need_hours: number
  habit_wake_local: string
}

export interface PendingReplanSegment {
  segment_id: string
  start_utc: string
  end_utc: string
  duration_minutes?: number
  action?: string | null
  actions?: string[]
  item_ids?: string[]
  created_at?: string
  updated_at?: string
}

export interface PendingReplanSummary {
  active: boolean
  count: number
  segments: PendingReplanSegment[]
  window_start_utc: string | null
  window_end_utc: string | null
}

export interface CommitmentRecord {
  id: string
  commitment_id: string
  title: string
  kind: 'commitment' | string
  timing: 'fixed' | 'flexible'
  locked: boolean
  flexible: boolean
  start_utc: string | null
  end_utc: string | null
  duration_minutes?: number
  timezone: string
  linked_peak_id?: string | null
  original_start_utc?: string | null
  original_end_utc?: string | null
  requested_start_utc?: string | null
  requested_end_utc?: string | null
  intrusion_status?: string | null
}

export interface SleepBlockRecord {
  id: string
  event_id: string
  block_id: string
  track: 'sleep'
  title: string
  role?: string
  timing: 'fixed' | 'flexible'
  locked: boolean
  flexible: boolean
  pinned?: boolean
  start_utc: string | null
  end_utc: string | null
  duration_minutes?: number
  timezone: string
  realization?: 'planned' | 'actual' | string
  source?: string | null
}

export interface ScheduleState {
  user_id: string
  input_revision: number
  pending_replan_segments: PendingReplanSegment[]
  pending_replan?: PendingReplanSummary
  has_pending_replan: boolean
  commitments: CommitmentRecord[]
  sleep_blocks: SleepBlockRecord[]
}

export interface MutationMeta {
  input_revision?: number
  base_revision?: number
  previous_input_revision?: number
  pending_replan_segments?: PendingReplanSegment[]
  pending_replan?: PendingReplanSummary
  replan_required?: boolean
  applied?: boolean
  written?: boolean
  deleted?: boolean
}

export interface CommitmentMutationResult extends MutationMeta {
  id: string
  commitment_id?: string
  title?: string
  kind?: string
  timing?: 'fixed' | 'flexible'
  locked?: boolean
  flexible?: boolean
  start_utc?: string | null
  end_utc?: string | null
  duration_minutes?: number
  timezone?: string
  linked_peak_id?: string | null
}

export interface SleepBlockMutationResult extends MutationMeta {
  id: string
  event_id?: string
  block_id?: string
  track?: 'sleep'
  title?: string
  role?: string
  timing?: 'fixed' | 'flexible'
  locked?: boolean
  flexible?: boolean
  pinned?: boolean
  start_utc?: string | null
  end_utc?: string | null
  duration_minutes?: number
  timezone?: string
  realization?: 'planned' | 'actual' | string
  source?: string | null
}

export interface CommitmentPatch {
  startUtc?: string
  endUtc?: string
  title?: string
}

export interface ProposeCommitmentDiff {
  action: 'create' | 'update' | 'delete' | string
  id: string
  commitment_id?: string
  title?: string
  timing?: 'fixed' | 'flexible'
  proposed_timing?: 'fixed' | 'flexible'
  locked?: boolean
  flexible?: boolean
  start_utc?: string | null
  end_utc?: string | null
  effective_start_utc?: string | null
  effective_end_utc?: string | null
  visible_start_utc?: string | null
  visible_end_utc?: string | null
  requested_start_utc?: string | null
  requested_end_utc?: string | null
  original_start_utc?: string | null
  original_end_utc?: string | null
  intrusion_status?: string | null
  duration_minutes?: number | null
  timezone?: string
}

export interface ProposedSleepBlock {
  id?: string
  event_id?: string
  block_id?: string
  track?: string
  title?: string
  role?: string
  pinned?: boolean
  timing?: 'fixed' | 'flexible'
  locked?: boolean
  flexible?: boolean
  start_utc?: string | null
  end_utc?: string | null
  duration_minutes?: number | null
  timezone?: string
}

export interface ProposeResult {
  status?: string
  user_id?: string
  base_revision?: number
  previous_input_revision?: number
  input_revision: number
  applied?: boolean
  written?: boolean
  commitments?: ProposeCommitmentDiff[]
  commitment_changes?: ProposeCommitmentDiff[]
  commitment_diffs?: ProposeCommitmentDiff[]
  applied_commitments?: ProposeCommitmentDiff[]
  sleep_blocks?: ProposedSleepBlock[]
  sleep_plan_blocks?: ProposedSleepBlock[]
  changed_sleep_ids?: string[]
  unchanged_sleep_ids?: string[]
  removed_sleep_ids?: string[]
  sleep_changes?: { has_changes?: boolean }
  assistant_message?: string
  reply?: string
  message?: string
  has_changes?: boolean
  [key: string]: unknown
}

export interface ReplanWindow {
  window_start_utc: string
  window_end_utc: string
}

export interface ReplanResult {
  ok?: boolean
  status?: string
  user_id?: string
  base_revision?: number
  previous_input_revision?: number
  input_revision: number
  applied?: boolean
  written?: boolean
  windows?: ReplanWindow[]
  changed_sleep_ids?: string[]
  unchanged_sleep_ids?: string[]
  removed_sleep_ids?: string[]
  sleep_blocks?: SleepBlockRecord[]
  changed_sleep_blocks?: SleepBlockRecord[]
  unchanged_sleep_blocks?: SleepBlockRecord[]
  pending_replan_segments?: PendingReplanSegment[]
  pending_replan?: PendingReplanSummary
  has_pending_replan?: boolean
}

export interface TimelineEvent {
  event_id: string
  track: 'schedule' | 'sleep' | string
  user_id: string
  dedupe_key?: string
  occurred_at_utc: string
  local_time?: string
  timezone: string
  source: string
  status: string
  title: string
  payload: Record<string, unknown>
  realization?: 'planned' | 'actual' | string
  sleep_end_utc?: string | null
  duty_start_utc?: string | null
  duty_end_utc?: string | null
  retracted?: boolean
  superseded_by?: string | null
  [key: string]: unknown
}

export interface CommuteSettingsResult {
  home_timezone: string
  status: string
  created: number
  removed?: number
  trimmed?: number
  missing_airports?: string[]
}

export interface BaselineResult {
  status: string
  created: number
  profile_changed?: boolean
  skipped_dates?: string[]
}

export interface ParsedRosterItem {
  event_type: 'flight' | 'duty'
  confirm_required: true
  schedule_payload: Record<string, unknown>
  timeline: Record<string, string>
  raw: Record<string, unknown>
  provenance: { page: number; quote: string }
}

export interface RosterUnresolvedItem {
  code: string
  message: string
  raw?: Record<string, unknown>
  provenance?: { page: number; quote: string } | null
}

export interface RosterWarning {
  code: string
  message: string
  provenance?: { page: number; quote: string } | null
}

export interface RosterProposal {
  contract_version: string
  proposed_events: ParsedRosterItem[]
  unresolved_items: RosterUnresolvedItem[]
  warnings: RosterWarning[]
}

export interface RosterPreview {
  previewId: string
  fileSha256: string
  proposal: RosterProposal
  model?: string
}

export type RosterParseStage =
  | 'uploading'
  | 'validating'
  | 'rendering'
  | 'recognizing'
  | 'normalizing'

export interface RosterParseProgress {
  stage: RosterParseStage
  pages?: number
}

export interface RosterParsingState extends RosterParseProgress {
  filename: string
  startedAt: number
  error?: string
  endedAt?: number
}

export interface ImportResult {
  baseline?: { status: string; created: number }
  import_id: string
  coverage_month: string
  imported: Array<{ event_id: string; title: string; occurred_at_utc: string }>
  pending_items: Array<{ seq: number; reason: string; fields: string[] }>
  duplicates: Array<{ seq: number; event_id: string }>
  unresolved_items: RosterUnresolvedItem[]
  blank_days: Array<{ date: string }>
  commute?: { status: string; created: number }
}

export interface ConfirmRosterInput {
  userId: string
  fileSha256: string
  coverageMonth: string
  proposal: RosterProposal
  profile: BackendProfilePayload | null
}
