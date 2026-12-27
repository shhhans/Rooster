"""Ticket #107 schedule contract routes.

Routes:
- ``POST /api/v1/schedule/propose``: direct atomic commit from the 6-tool
  Scheduling Agent turn (input_revision + Idempotency-Key + final conflicts).
- ``POST /api/v1/schedule/replan``: deterministic local Layer 3 solver on
  explicit authorized write window(s), no LLM.
- ``PATCH /api/v1/commitments/{commitment_id}``: authority-preserving edit.
- ``POST /api/v1/commitments/{commitment_id}/lock|unlock`` and
  ``DELETE /api/v1/commitments/{commitment_id}``: symmetric authority lifecycle.
- ``POST /api/v1/sleep/blocks/{block_id}/lock|unlock`` and
  ``DELETE /api/v1/sleep/blocks/{block_id}``: symmetric Sleep Block lifecycle.
- State reads exposing ``input_revision`` + pending-replan segments.

All responses pass through the strict landscape privacy sanitizer.
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel

from app.planner.agent import AgentProviderError, build_default_provider
from app.services.public_privacy import sanitize_public
from app.services.schedule_edits import (
    delete_commitment,
    delete_sleep_block,
    get_schedule_state,
    lock_sleep_block,
    patch_commitment_interval,
    set_commitment_authority,
    unlock_sleep_block,
)
from app.services.schedule_proposals import propose_schedule_commit
from app.services.schedule_replan import replan_schedule
from app.services.schedule_snapshot import ScheduleApiError
from app.services.timeline_service import TimelineService

router = APIRouter(prefix="/api/v1", tags=["schedule-contract"])


def _get_service(request: Request) -> TimelineService:
    svc = getattr(request.app.state, "timeline_service", None)
    if svc is None:
        svc = TimelineService()
        request.app.state.timeline_service = svc
    return svc


def _get_provider(request: Request) -> Any:
    for attr in (
        "scheduling_agent_provider",
        "schedule_agent_provider",
        "agent_provider",
        "planner_provider",
        "scheduling_provider",
        "schedule_provider",
        "chat_provider",
        "llm_provider",
        "agent",
    ):
        provider = getattr(request.app.state, attr, None)
        if provider is not None and hasattr(provider, 'complete'):
            return provider
    return build_default_provider()


def _header_value(request: Request, name: str) -> Optional[str]:
    value = request.headers.get(name)
    if value is not None:
        return value
    lowered = name.lower()
    for key, item in request.headers.items():
        if key.lower() == lowered:
            return item
    return None


def _idempotency_value(request: Request, body_value: Any) -> Any:
    if body_value is not None:
        if not isinstance(body_value, str) or body_value.strip():
            return body_value
    header = _header_value(request, 'Idempotency-Key')
    if header is not None:
        return header
    query = request.query_params.get('idempotency_key')
    if query is None:
        query = request.query_params.get('Idempotency-Key')
    return query


def _revision_value(request: Request, body_value: Any) -> Any:
    if body_value is None:
        header = _header_value(request, 'X-Input-Revision')
        if header is not None:
            text = header.strip()
            if text.isdigit():
                return int(text)
            return text
        query = request.query_params.get('input_revision')
        if query is not None:
            text = query.strip()
            if text.isdigit():
                return int(text)
            return text
    return body_value


class ProposeRequest(BaseModel):
    user_id: str
    message: Optional[str] = None
    user_message: Optional[str] = None
    text: Optional[str] = None
    reference_time_utc: Optional[str] = None
    horizon_hours: Optional[float] = None
    context: Optional[Any] = None
    memory: Optional[Any] = None
    max_steps: Optional[int] = None
    input_revision: Optional[Any] = None
    idempotency_key: Optional[str] = None


class PatchCommitmentRequest(BaseModel):
    start_utc: Optional[str] = None
    end_utc: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    title: Optional[str] = None
    target_pct: Optional[Any] = None
    timezone: Optional[str] = None
    input_revision: Optional[Any] = None
    idempotency_key: Optional[str] = None


class MutationRequest(BaseModel):
    input_revision: Optional[Any] = None
    idempotency_key: Optional[str] = None
    locked: Optional[Any] = None
    timing: Optional[str] = None
    authority: Optional[str] = None


class ReplanRequest(BaseModel):
    user_id: str
    input_revision: Optional[Any] = None
    idempotency_key: Optional[str] = None
    window_start_utc: Optional[Any] = None
    window_end_utc: Optional[Any] = None
    windows: Optional[Any] = None
    write_windows: Optional[Any] = None
    max_evaluations: Optional[Any] = None
    refine_evaluations: Optional[Any] = None
    max_blocks: Optional[Any] = None


def _raise_api_error(exc: ScheduleApiError) -> None:
    raise HTTPException(status_code=exc.status_code,
                        detail=sanitize_public(exc.detail())) from exc


@router.post("/schedule/propose")
def propose_schedule(req: ProposeRequest, request: Request) -> Any:
    svc = _get_service(request)
    message = req.message if req.message is not None else (
        req.user_message if req.user_message is not None else req.text)
    if message is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "invalid_message",
                "error": "INVALID_MESSAGE",
                "message": "message is required",
            },
        )
    try:
        payload = propose_schedule_commit(
            svc.store,
            user_id=req.user_id,
            message=message,
            input_revision=_revision_value(request, req.input_revision),
            idempotency_key=_idempotency_value(request, req.idempotency_key),
            reference_time_utc=req.reference_time_utc,
            horizon_hours=req.horizon_hours,
            context=req.context,
            memory=req.memory,
            provider=_get_provider(request),
            max_steps=(req.max_steps if req.max_steps is not None else 6),
        )
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    except AgentProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail=sanitize_public({
                "error_code": "agent_provider_error",
                "error": "AGENT_PROVIDER_ERROR",
                "message": str(exc),
            }),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=sanitize_public({
                "error_code": "invalid_request",
                "error": "INVALID_REQUEST",
                "message": str(exc),
            }),
        ) from exc
    return sanitize_public(payload)


@router.post("/schedule/replan")
def replan(req: ReplanRequest, request: Request) -> Any:
    svc = _get_service(request)
    try:
        payload = replan_schedule(
            svc.store,
            user_id=req.user_id,
            input_revision=_revision_value(request, req.input_revision),
            idempotency_key=_idempotency_value(request, req.idempotency_key),
            window_start_utc=req.window_start_utc,
            window_end_utc=req.window_end_utc,
            windows=req.windows,
            write_windows=req.write_windows,
            max_evaluations=req.max_evaluations,
            refine_evaluations=req.refine_evaluations,
            max_blocks=req.max_blocks,
        )
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=sanitize_public({
                "error_code": "invalid_replan_params",
                "error": "INVALID_REPLAN_PARAMS",
                "message": str(exc),
            }),
        ) from exc
    return sanitize_public(payload)


@router.get("/schedule/state")
@router.get("/schedule/pending-replan")
@router.get("/timeline")
@router.get("/timeline/state")
@router.get("/timeline/schedule")
@router.get("/schedule")
def schedule_state(
    request: Request,
    user_id: Optional[str] = Query(default=None),
) -> Any:
    if not isinstance(user_id, str) or not user_id.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "invalid_user",
                "error": "INVALID_USER",
                "message": "user_id is required",
                "written": False,
            },
        )
    svc = _get_service(request)
    return sanitize_public(get_schedule_state(svc.store, user_id.strip()))


@router.get("/commitments")
def list_commitments_route(
    request: Request,
    user_id: Optional[str] = Query(default=None),
) -> Any:
    if not isinstance(user_id, str) or not user_id.strip():
        raise HTTPException(status_code=400, detail={
            "error_code": "invalid_user", "error": "INVALID_USER",
            "message": "user_id is required", "written": False})
    svc = _get_service(request)
    state = get_schedule_state(svc.store, user_id.strip())
    return sanitize_public({
        'user_id': state['user_id'],
        'input_revision': state['input_revision'],
        'pending_replan_segments': state['pending_replan_segments'],
        'pending_replan': state['pending_replan'],
        'has_pending_replan': state['has_pending_replan'],
        'commitments': state['commitments'],
    })


@router.get("/sleep/blocks")
def list_sleep_blocks_route(
    request: Request,
    user_id: Optional[str] = Query(default=None),
) -> Any:
    if not isinstance(user_id, str) or not user_id.strip():
        raise HTTPException(status_code=400, detail={
            "error_code": "invalid_user", "error": "INVALID_USER",
            "message": "user_id is required", "written": False})
    svc = _get_service(request)
    state = get_schedule_state(svc.store, user_id.strip())
    return sanitize_public({
        'user_id': state['user_id'],
        'input_revision': state['input_revision'],
        'pending_replan_segments': state['pending_replan_segments'],
        'pending_replan': state['pending_replan'],
        'has_pending_replan': state['has_pending_replan'],
        'sleep_blocks': state['sleep_blocks'],
    })


@router.patch("/commitments/{commitment_id}")
def patch_commitment(
    commitment_id: str,
    req: PatchCommitmentRequest,
    request: Request,
) -> Any:
    svc = _get_service(request)
    start_value = req.start_utc if req.start_utc is not None else req.start
    end_value = req.end_utc if req.end_utc is not None else req.end
    try:
        payload = patch_commitment_interval(
            svc.store, commitment_id,
            start_utc=start_value,
            end_utc=end_value,
            title=req.title,
            target_pct=req.target_pct,
            input_revision=_revision_value(request, req.input_revision),
            idempotency_key=_idempotency_value(request, req.idempotency_key),
        )
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/commitments/{commitment_id}/lock")
def lock_commitment(
    commitment_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=True,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/commitments/{commitment_id}/unlock")
def unlock_commitment(
    commitment_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=False,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.patch("/commitments/{commitment_id}/authority")
@router.post("/commitments/{commitment_id}/authority")
def patch_commitment_authority(
    commitment_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    svc = _get_service(request)
    body_locked: Optional[bool] = None
    if req is not None:
        if isinstance(req.locked, bool):
            body_locked = req.locked
        elif req.timing in ('fixed', 'locked'):
            body_locked = True
        elif req.timing in ('flexible', 'unlocked'):
            body_locked = False
        elif req.authority in ('fixed', 'locked', 'true', True):
            body_locked = True
        elif req.authority in ('flexible', 'unlocked', 'false', False):
            body_locked = False
    if body_locked is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "invalid_authority",
                "error": "INVALID_AUTHORITY",
                "message": "provide locked boolean or timing ('fixed'|'flexible')",
            },
        )
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=body_locked,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


def _delete_commitment(request: Request, commitment_id: str,
                       req: Optional[MutationRequest]) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = delete_commitment(
            svc.store, commitment_id,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.delete("/commitments/{commitment_id}")
def delete_commitment_route(
    commitment_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    return _delete_commitment(request, commitment_id, req)


@router.post("/commitments/{commitment_id}/delete")
def delete_commitment_post_route(
    commitment_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    return _delete_commitment(request, commitment_id, req)


@router.post("/sleep/blocks/{block_id}/lock")
@router.post("/sleep-blocks/{block_id}/lock")
def lock_sleep_block_route(
    block_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = lock_sleep_block(
            svc.store, block_id,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/sleep/blocks/{block_id}/unlock")
@router.post("/sleep-blocks/{block_id}/unlock")
def unlock_sleep_block_route(
    block_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = unlock_sleep_block(
            svc.store, block_id,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


def _delete_sleep_block_route(request: Request, block_id: str,
                              req: Optional[MutationRequest]) -> Any:
    svc = _get_service(request)
    body_revision = req.input_revision if req is not None else None
    body_key = req.idempotency_key if req is not None else None
    try:
        payload = delete_sleep_block(
            svc.store, block_id,
            input_revision=_revision_value(request, body_revision),
            idempotency_key=_idempotency_value(request, body_key))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.delete("/sleep/blocks/{block_id}")
@router.delete("/sleep-blocks/{block_id}")
def delete_sleep_block_route(
    block_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    return _delete_sleep_block_route(request, block_id, req)


@router.post("/sleep/blocks/{block_id}/delete")
@router.post("/sleep-blocks/{block_id}/delete")
def delete_sleep_block_post_route(
    block_id: str,
    request: Request,
    req: Optional[MutationRequest] = Body(default=None),
) -> Any:
    return _delete_sleep_block_route(request, block_id, req)
