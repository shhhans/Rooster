"""M3 cross-track schedule proposals and direct Commitment edit APIs.

Routes:
- ``POST /api/v1/schedule/propose``
- ``POST /api/v1/schedule/proposals/{proposal_id}/accept``
- ``POST /api/v1/schedule/proposals/{proposal_id}/reject``
- ``PATCH /api/v1/commitments/{commitment_id}`` (drag/resize, auto-lock)
- ``POST /api/v1/commitments/{commitment_id}/lock``
- ``POST /api/v1/commitments/{commitment_id}/unlock``
- ``PATCH /api/v1/commitments/{commitment_id}/authority``

All responses pass through the strict landscape privacy serializer.
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel

from app.planner.agent import AgentProviderError, build_default_provider
from app.services.schedule_edits import (
    patch_commitment_interval,
    set_commitment_authority,
)
from app.services.schedule_proposals import (
    accept_proposal,
    create_proposal,
    get_default_proposal_store,
    reject_proposal,
    sanitize_public,
)
from app.services.schedule_snapshot import ScheduleApiError
from app.services.timeline_service import TimelineService

router = APIRouter(prefix="/api/v1", tags=["schedule-proposals"])


def _get_service(request: Request) -> TimelineService:
    svc = getattr(request.app.state, "timeline_service", None)
    if svc is None:
        svc = TimelineService()
        request.app.state.timeline_service = svc
    return svc


def _get_proposal_store(request: Request):
    store = getattr(request.app.state, "proposal_store", None)
    if store is None:
        store = getattr(request.app.state, "schedule_proposal_store", None)
    if store is None:
        store = get_default_proposal_store()
        request.app.state.proposal_store = store
    return store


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


class AcceptProposalRequest(BaseModel):
    lock_flexible_on_accept: bool = False


class PatchCommitmentRequest(BaseModel):
    start_utc: Optional[str] = None
    end_utc: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    title: Optional[str] = None
    target_pct: Optional[Any] = None
    timezone: Optional[str] = None


class AuthorityRequest(BaseModel):
    locked: Optional[bool] = None
    timing: Optional[str] = None
    authority: Optional[str] = None


def _raise_api_error(exc: ScheduleApiError) -> None:
    raise HTTPException(status_code=exc.status_code,
                        detail=sanitize_public(exc.detail())) from exc


@router.post("/schedule/propose")
def propose_schedule(req: ProposeRequest, request: Request) -> Any:
    svc = _get_service(request)
    proposal_store = _get_proposal_store(request)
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
        payload = create_proposal(
            svc.store,
            proposal_store,
            user_id=req.user_id,
            message=message,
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


@router.get("/schedule/proposals/{proposal_id}")
def get_schedule_proposal(proposal_id: str, request: Request) -> Any:
    proposal_store = _get_proposal_store(request)
    record = proposal_store.get(proposal_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_code": "proposal_not_found",
                "error": "PROPOSAL_NOT_FOUND",
                "message": f"proposal {proposal_id!r} was not found",
            },
        )
    payload = dict(record.public_payload)
    payload["status"] = record.status
    if record.decided_at:
        payload["decided_at"] = record.decided_at
    if record.accepted_payload:
        payload["accepted"] = record.accepted_payload
    return sanitize_public(payload)


@router.post("/schedule/proposals/{proposal_id}/accept")
def accept_schedule_proposal(
    proposal_id: str,
    request: Request,
    req: Optional[AcceptProposalRequest] = Body(default=None),
    lock_flexible_on_accept: Optional[bool] = Query(default=None),
) -> Any:
    svc = _get_service(request)
    proposal_store = _get_proposal_store(request)
    if req is not None and req.lock_flexible_on_accept is not None:
        lock_flag = bool(req.lock_flexible_on_accept)
    elif lock_flexible_on_accept is not None:
        lock_flag = bool(lock_flexible_on_accept)
    else:
        lock_flag = False
    try:
        payload = accept_proposal(
            svc.store, proposal_store, proposal_id,
            lock_flexible_on_accept=lock_flag)
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/schedule/proposals/{proposal_id}/reject")
def reject_schedule_proposal(proposal_id: str, request: Request) -> Any:
    proposal_store = _get_proposal_store(request)
    try:
        payload = reject_proposal(proposal_store, proposal_id)
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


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
        )
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/commitments/{commitment_id}/lock")
def lock_commitment(commitment_id: str, request: Request) -> Any:
    svc = _get_service(request)
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=True)
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.post("/commitments/{commitment_id}/unlock")
def unlock_commitment(commitment_id: str, request: Request) -> Any:
    svc = _get_service(request)
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=False)
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)


@router.patch("/commitments/{commitment_id}/authority")
@router.post("/commitments/{commitment_id}/authority")
def patch_commitment_authority(
    commitment_id: str,
    req: AuthorityRequest,
    request: Request,
) -> Any:
    svc = _get_service(request)
    locked: Optional[bool] = req.locked
    if locked is None:
        raw = req.timing if req.timing is not None else req.authority
        if raw in ('fixed', 'locked', True, 'true'):
            locked = True
        elif raw in ('flexible', 'unlocked', False, 'false'):
            locked = False
    if locked is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "invalid_authority",
                "error": "INVALID_AUTHORITY",
                "message": "provide locked boolean or timing ('fixed'|'flexible')",
            },
        )
    try:
        payload = set_commitment_authority(
            svc.store, commitment_id, locked=bool(locked))
    except ScheduleApiError as exc:
        _raise_api_error(exc)
    return sanitize_public(payload)
