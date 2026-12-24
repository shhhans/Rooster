"""Pluggable ``PlannerArm`` protocol, registry and the initial three arms.

An arm consumes an :class:`ArmRequest` (frozen scenario view + sampling
position + provider) and a :class:`ToolSeam` (harness-provided Layer 1/2
evaluation seam) and returns an :class:`ArmRunResult` with the full round
history. New arms (``Skill-guided LLM``, ``LLM + Validity Gate``, legacy
``app/planning`` engines, ...) plug in via :func:`register_arm` with zero
harness rewrite.

The three shipped arms:

1. ``instinctive`` -- deterministic Layer 2 ``simulate_instinctive_schedule``
   (zero LLM cost), with optional 15/30 min SOL-trigger sensitivity; also the
   unified fallback plan whenever an LLM arm fails the Strict Validity Gate.
2. ``vanilla_llm`` -- raw MiniMax M3.1 Flash with only the frozen snapshot,
   profile and strict JSON schema (no skill heuristics, no tool feedback).
3. ``rooster_full`` -- deterministic Layer 3 ``app.planner`` solver's
   ``balanced`` Utopia-Knee policy point (zero LLM calls, zero random seed
   drift), for pure-roster offline evaluation.

The earlier MiniMax closed-loop LLM arm is retained as the non-default
``LLMClosedLoopArm`` for opt-in experiments; it is not registered by default.
"""
from dataclasses import asdict, dataclass, field
import json
from typing import Callable, Protocol, runtime_checkable

from app.evaluation import FailureKind, compare_sleep_plans, simulate_instinctive_schedule
from app.planner import plan_sleep_schedules

from .prompts import append_round_feedback, closed_loop_messages, vanilla_messages
from .provider import ProviderError

DEFAULT_MAX_ROUNDS = 3

#: Arm-level failure vocabulary (superset of the Layer 2 Instinctive
#: ``FailureKind`` values, which are reused verbatim as plain strings).
FAILURE_SCHEMA_ERROR = 'schema_error'
FAILURE_PROVIDER_ERROR = 'provider_error'
FAILURE_GATE = 'gate_failure'
FAILURE_NO_PLACEMENT = 'no_valid_sleep_placement'


@dataclass(frozen=True)
class ArmRequest:
    """Everything one arm invocation may consume."""
    scenario: object                      # fixtures.Scenario
    sample_index: int
    max_rounds: int = DEFAULT_MAX_ROUNDS
    provider: object | None = None        # provider.LLMProvider for LLM arms


@dataclass
class RoundRecord:
    """One round of one arm run, trace-ready (arms attach tool results in-place).

    ``attempts`` honestly records how many transport attempts the provider
    made for this round's completion (1 when no retry was needed; legacy
    traces without the field are read as 1 via :func:`round_attempts`).
    """
    round_index: int
    kind: str                             # 'llm' | 'generator'
    messages: list | None
    raw_output: str | None
    parsed_blocks: list | None
    parse_error: str | None
    tool_calls: list | None
    usage: dict | None
    latency_ms: int | None
    model: str | None
    finish_reason: str | None = None
    attempts: int = 1

    def to_dict(self) -> dict:
        return {'round_index': self.round_index, 'kind': self.kind,
                'messages': self.messages, 'raw_output': self.raw_output,
                'parsed_blocks': self.parsed_blocks, 'parse_error': self.parse_error,
                'tool_calls': self.tool_calls, 'usage': self.usage,
                'latency_ms': self.latency_ms, 'model': self.model,
                'finish_reason': self.finish_reason, 'attempts': self.attempts}


def round_attempts(round_record) -> int:
    """Honest attempt count of one round record (dict or RoundRecord).

    Legacy trace rounds written before Issue #27 carry no ``attempts`` field;
    they are read as exactly one attempt. Invalid values (non-int, < 1) are
    also normalized to 1 rather than silently fabricated upward.
    """
    if isinstance(round_record, dict):
        value = round_record.get('attempts')
    else:
        value = getattr(round_record, 'attempts', None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else 1


@dataclass
class ArmRunResult:
    """Outcome of one arm run: full round history plus the submitted plan."""
    arm: str
    rounds: list[RoundRecord] = field(default_factory=list)
    final_blocks: list | None = None
    final_round_index: int | None = None
    failure_kind: str | None = None       # arm-level failures (schema/provider/...)
    failure_reasons: list[str] = field(default_factory=list)

    @property
    def parsed_ok(self) -> bool:
        return self.final_blocks is not None and self.failure_kind is None


class ToolSeam(Protocol):
    """Harness-provided Layer 1/2 seam for closed-loop arms."""

    def evaluate(self, blocks) -> object: ...
    def compare(self, baseline_report, candidate_report) -> object: ...
    def diagnostics(self, report) -> dict: ...
    def comparison(self, comparison) -> dict: ...


@runtime_checkable
class PlannerArm(Protocol):
    """Pluggable planner arm: a named strategy producing one traceable plan run."""

    name: str

    def plan(self, request: ArmRequest, tools: ToolSeam) -> ArmRunResult: ...


def parse_blocks_payload(content: str) -> list[dict]:
    """Parse the strict JSON output schema; raises ``ValueError`` when invalid."""
    text = (content or '').strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:]
        text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'response is not valid JSON: {exc}') from None
    if not isinstance(payload, dict) or set(payload) != {'sleep_blocks'}:
        raise ValueError('response must be an object with exactly one key "sleep_blocks"')
    blocks = payload['sleep_blocks']
    if not isinstance(blocks, list):
        raise ValueError('sleep_blocks must be a list')
    normalized = []
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f'sleep_blocks[{index}] must be an object')
        for key in ('id', 'start_utc', 'end_utc'):
            value = block.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'sleep_blocks[{index}] missing string field {key!r}')
        normalized.append({'id': block['id'], 'start_utc': block['start_utc'],
                           'end_utc': block['end_utc'],
                           'role': block.get('role', 'main')})
    return normalized


def _llm_round(request: ArmRequest, arm_name: str, messages, round_index: int):
    """Call the provider once and render one trace-ready RoundRecord."""
    provider = request.provider
    if provider is None:
        raise ProviderError(f'arm {arm_name!r} requires a provider')
    key = (request.scenario.scenario_id, arm_name, request.sample_index, round_index)
    try:
        response = provider.complete(messages, key=key)
    except ProviderError as exc:
        return RoundRecord(round_index=round_index, kind='llm', messages=list(messages),
                           raw_output=None, parsed_blocks=None, parse_error=str(exc),
                           tool_calls=None, usage=None, latency_ms=None, model=None,
                           attempts=round_attempts(exc)), exc
    raw_output = response.content
    parsed, parse_error = None, None
    try:
        parsed = parse_blocks_payload(raw_output)
    except ValueError as exc:
        parse_error = str(exc)
    return RoundRecord(round_index=round_index, kind='llm', messages=list(messages),
                       raw_output=raw_output, parsed_blocks=parsed,
                       parse_error=parse_error, tool_calls=None, usage=response.usage,
                       latency_ms=response.latency_ms, model=response.model,
                       finish_reason=response.finish_reason,
                       attempts=round_attempts(response)), None


class InstinctiveArm:
    """Layer 2 deterministic Instinctive Sleeper baseline (zero LLM cost)."""

    name = 'instinctive'
    sensitivity_triggers = (15.0, 30.0)

    def plan(self, request: ArmRequest, tools: ToolSeam) -> ArmRunResult:
        scenario = request.scenario
        result = simulate_instinctive_schedule(
            scenario.planner_snapshot(), reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours)
        failure_kind = result.failure_kind.value if result.failure_kind else None
        return ArmRunResult(
            arm=self.name,
            rounds=[RoundRecord(
                round_index=0, kind='generator', messages=None, raw_output=None,
                parsed_blocks=list(result.sleep_blocks) or None, parse_error=None,
                tool_calls=[{'name': 'simulate_instinctive_schedule',
                             'arguments': {'sol_trigger_minutes': result.sol_trigger_minutes,
                                           'seed': result.seed,
                                           'horizon_hours': scenario.horizon_hours},
                             'result': {'blocks': list(result.sleep_blocks),
                                        'is_feasible': result.is_feasible,
                                        'failure_kind': failure_kind,
                                        'failure_reasons': list(result.failure_reasons)}}],
                usage=None, latency_ms=None, model=None)],
            final_blocks=list(result.sleep_blocks), final_round_index=0,
            failure_kind=failure_kind, failure_reasons=list(result.failure_reasons))

    def sensitivity_blocks(self, request: ArmRequest, trigger_minutes: float) -> list[dict]:
        """One SOL-trigger sensitivity variant of the baseline plan."""
        scenario = request.scenario
        result = simulate_instinctive_schedule(
            scenario.planner_snapshot(), reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours, sol_trigger_minutes=trigger_minutes)
        return list(result.sleep_blocks)


class VanillaLLMArm:
    """Raw MiniMax M3.1 Flash: frozen snapshot + schema, no tools, no feedback."""

    name = 'vanilla_llm'

    def plan(self, request: ArmRequest, tools: ToolSeam) -> ArmRunResult:
        messages = vanilla_messages(request.scenario)
        record, error = _llm_round(request, self.name, messages, 0)
        if error is not None:
            return ArmRunResult(arm=self.name, rounds=[record], final_blocks=None,
                                final_round_index=None,
                                failure_kind=FAILURE_PROVIDER_ERROR, failure_reasons=[])
        if record.parse_error is not None:
            return ArmRunResult(arm=self.name, rounds=[record], final_blocks=None,
                                final_round_index=None,
                                failure_kind=FAILURE_SCHEMA_ERROR, failure_reasons=[])
        return ArmRunResult(arm=self.name, rounds=[record],
                            final_blocks=record.parsed_blocks, final_round_index=0)


class RoosterFullArm:
    """Deterministic Layer 3 ``app.planner`` ``balanced`` policy arm (zero LLM)."""

    name = 'rooster_full'

    def plan(self, request: ArmRequest, tools: ToolSeam) -> ArmRunResult:
        scenario = request.scenario
        result = plan_sleep_schedules(
            scenario.planner_snapshot(), reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours)
        balanced = result.balanced
        balanced_blocks = ([dict(block) for block in balanced.blocks]
                           if balanced is not None else None)
        stats = asdict(result.stats)
        round_record = RoundRecord(
            round_index=0, kind='generator', messages=None, raw_output=None,
            parsed_blocks=([dict(block) for block in balanced_blocks]
                           if balanced_blocks is not None else None),
            parse_error=None,
            tool_calls=[{'name': 'plan_sleep_schedules',
                         'arguments': {'policy': 'balanced',
                                       'reference_time_utc': scenario.reference_time_utc,
                                       'horizon_hours': scenario.horizon_hours},
                         'result': {'policy': 'balanced',
                                    'balanced_found': balanced is not None,
                                    'candidate_count': len(result.candidates),
                                    'balanced_blocks': balanced_blocks or [],
                                    'policy_selection': result.metadata.get(
                                        'policy_selection'),
                                    'search_backend': result.metadata.get(
                                        'search_backend'),
                                    'more_daytime_found':
                                        result.more_daytime is not None,
                                    'less_fatigue_found':
                                        result.less_fatigue is not None,
                                    'reserve_first_found':
                                        result.reserve_first is not None,
                                    'stats': stats}}],
            usage=None, latency_ms=None, model=None)
        if balanced_blocks is None:
            return ArmRunResult(arm=self.name, rounds=[round_record],
                                final_blocks=None, final_round_index=None,
                                failure_kind=FAILURE_NO_PLACEMENT, failure_reasons=[])
        return ArmRunResult(arm=self.name, rounds=[round_record],
                            final_blocks=[dict(block) for block in balanced_blocks],
                            final_round_index=0)


class LLMClosedLoopArm:
    """Legacy MiniMax M3.1 Flash + Layer 1/2 evaluation tools closed loop.

    Not registered in ``default_registry()``/``GLOBAL_REGISTRY`` and not
    exported in ``rooster_eval.ablation.__all__``: ``rooster_full`` is the
    deterministic ``app.planner`` ``balanced`` policy. Retained as a
    non-default helper class for LLM closed-loop experiments; use it only by
    direct import plus explicit ``register_arm`` / ``register_arm_in``.
    """

    name = 'llm_closed_loop'

    def plan(self, request: ArmRequest, tools: ToolSeam) -> ArmRunResult:
        max_rounds = max(1, int(request.max_rounds or DEFAULT_MAX_ROUNDS))
        # The conversation persists across rounds: every stateless
        # provider.complete() call sees the frozen snapshot, the JSON schema,
        # all prior submissions and all prior tool diagnostics.
        messages = closed_loop_messages(request.scenario)
        rounds: list[RoundRecord] = []
        candidates: list[tuple[int, list[dict], object]] = []   # (round, blocks, report)
        provider_error: ProviderError | None = None
        schema_errors = 0
        for round_index in range(max_rounds):
            record, error = _llm_round(request, self.name, messages, round_index)
            if error is not None:
                provider_error = error
                rounds.append(record)
                break
            if record.parse_error is not None:
                schema_errors += 1
                append_round_feedback(messages, raw_output=record.raw_output,
                                      diagnostics=None)
                rounds.append(record)
                continue
            report = tools.evaluate(record.parsed_blocks)
            comparison = tools.compare(candidates[-1][2], report) if candidates else None
            diagnostics = evaluation_feedback(report, comparison=comparison,
                                              round_index=round_index)
            tool_calls = [{'name': 'evaluate_sleep_plan',
                           'arguments': {'sleep_blocks': record.parsed_blocks},
                           'result': diagnostics}]
            if comparison is not None:
                tool_calls.append({'name': 'compare_sleep_plans',
                                   'arguments': {'baseline_round': candidates[-1][0],
                                                 'candidate_round': round_index},
                                   'result': comparison.to_dict()})
            record.tool_calls = tool_calls
            append_round_feedback(messages, raw_output=record.raw_output,
                                  diagnostics=diagnostics)
            rounds.append(record)
            candidates.append((round_index, record.parsed_blocks, report))
        if candidates:
            valid = [(index, blocks) for index, blocks, report in candidates
                     if report.validity_gate.passed]
            if valid:
                best_index, best_blocks = max(
                    valid, key=lambda item: _candidate_w_eff(candidates, item[0]))
                return ArmRunResult(arm=self.name, rounds=rounds, final_blocks=best_blocks,
                                    final_round_index=best_index)
            # no valid candidate: submit the last one and carry its structured
            # gate-failure codes into the View 1 breakdown
            last_index, last_blocks, last_report = candidates[-1]
            return ArmRunResult(arm=self.name, rounds=rounds, final_blocks=last_blocks,
                                final_round_index=last_index,
                                failure_kind=FAILURE_GATE,
                                failure_reasons=sorted(
                                    {reason.code
                                     for reason in last_report.validity_gate.failure_reasons}))
        failure = FAILURE_PROVIDER_ERROR if provider_error is not None else FAILURE_SCHEMA_ERROR
        return ArmRunResult(arm=self.name, rounds=rounds, final_blocks=None,
                            final_round_index=None, failure_kind=failure)


def _candidate_w_eff(candidates, round_index):
    for index, _, report in candidates:
        if index == round_index:
            return report.waking_quality.w_eff
    return float('-inf')


def evaluation_feedback(report, *, comparison=None, round_index=None) -> dict:
    """Single source of truth for the Layer 2 diagnostic feedback payload.

    Shared by the legacy ``LLMClosedLoopArm`` round feedback, the
    ``evaluate_sleep_plan`` tool-result trace entries and
    ``HarnessTools.diagnostics`` so the three copies cannot drift.
    ``comparison`` is the actual pairwise
    ``compare_sleep_plans`` result against the previous candidate (or ``None``
    for the first evaluated round).
    """
    payload = {'round': round_index,
               'validity_gate': report.validity_gate.to_dict(),
               'per_block_diagnostics': [block.to_dict()
                                         for block in report.per_block_diagnostics],
               'w_eff': report.waking_quality.w_eff,
               'd_bar_end': report.recovery_curve.d_bar_end,
               'reserve_score_end': report.recovery_curve.reserve_score[-1],
               'mean_cpd_hours': report.circadian_alignment.mean_cpd_hours,
               'compare_sleep_plans': comparison.to_dict() if comparison is not None else None}
    return payload


class ArmRegistry:
    """Name -> factory registry; duplicates are rejected (zero harness rewrite)."""

    def __init__(self):
        self._factories: dict[str, Callable[[], object]] = {}

    def register(self, name: str, factory: Callable[[], object]) -> None:
        if name in self._factories:
            raise ValueError(f'arm {name!r} is already registered')
        self._factories[name] = factory

    def create(self, name: str):
        if name not in self._factories:
            raise KeyError(f'unknown planner arm {name!r}; available: {sorted(self._factories)}')
        return self._factories[name]()

    def names(self) -> list[str]:
        return sorted(self._factories)


def default_registry() -> ArmRegistry:
    registry = ArmRegistry()
    registry.register('instinctive', InstinctiveArm)
    registry.register('vanilla_llm', VanillaLLMArm)
    registry.register('rooster_full', RoosterFullArm)
    return registry


#: Process-wide registry used by ``RunConfig(registry=None)``; new arms plug in
#: via :func:`register_arm` with zero harness rewrite.
GLOBAL_REGISTRY = default_registry()


def register_arm(name: str, factory: Callable[[], object]) -> None:
    """Register an additional arm in the process-wide registry."""
    GLOBAL_REGISTRY.register(name, factory)


def register_arm_in(registry: ArmRegistry, name: str, factory: Callable[[], object]) -> None:
    """Register an additional arm in an explicit registry."""
    registry.register(name, factory)
