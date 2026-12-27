"""FastAPI entry point for timeline and roster preview."""
from contextlib import asynccontextmanager
import json
import os
import uuid
import asyncio
import logging
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from app.api import sleep_router, timeline_router
from app.api.roster_routes import router as roster_router
from app.api.baseline_routes import router as baseline_router
from app.api.commute_routes import router as commute_router
from app.api.schedule_routes import router as schedule_router
from app.services.public_privacy import sanitize_public
from app.services.timeline_service import TimelineService


def create_app(timeline_db_path: str | None = None, *, scheduling_provider=None,
               scheduling_agent_provider=None, agent_provider=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.timeline_service = TimelineService(db_path=timeline_db_path)
        async def realize_loop():
            from app.services.sleep_realization import realize_completed_sleep
            while True:
                try:
                    await asyncio.to_thread(realize_completed_sleep, app.state.timeline_service.store)
                except Exception:
                    logging.getLogger(__name__).exception('Failed to realize completed sleep')
                await asyncio.sleep(60)
        task = asyncio.create_task(realize_loop())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            app.state.timeline_service.close()
    app = FastAPI(title="Rooster Backend", version="0.1.0", lifespan=lifespan)
    selected_provider = (scheduling_provider if scheduling_provider is not None
                         else scheduling_agent_provider if scheduling_agent_provider is not None
                         else agent_provider)
    if selected_provider is not None:
        app.state.scheduling_agent_provider = selected_provider

    @app.middleware("http")
    async def privacy_sanitize_all_json_responses(request: Request, call_next):
        response = await call_next(request)
        content_type = response.headers.get('content-type', '').lower()
        if 'application/json' not in content_type:
            return response
        body = b''
        async for chunk in response.body_iterator:
            body += chunk
        if not body:
            return response
        try:
            parsed = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return Response(content=body, status_code=response.status_code,
                            headers={k: v for k, v in response.headers.items()
                                     if k.lower() != 'content-length'},
                            media_type=response.media_type)
        cleaned = sanitize_public(parsed)
        new_body = json.dumps(cleaned, ensure_ascii=False).encode('utf-8')
        headers = {k: v for k, v in response.headers.items()
                   if k.lower() != 'content-length'}
        return Response(content=new_body, status_code=response.status_code,
                        headers=headers,
                        media_type=response.media_type or 'application/json')

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        field = '.'.join(str(x) for x in errors[0]['loc']) if errors else None
        return JSONResponse(status_code=400, content={'error_code': 'validation_error', 'message': 'Request body failed validation', 'field': field, 'request_id': str(uuid.uuid4())})

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict) and 'error_code' in exc.detail:
            return JSONResponse(status_code=exc.status_code,
                                content=sanitize_public(exc.detail))
        return JSONResponse(status_code=exc.status_code, content={'error_code': 'validation_error', 'message': str(exc.detail), 'field': None, 'request_id': str(uuid.uuid4())})
    origins = os.environ.get("ROOSTER_CORS_ORIGINS", "").strip()
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in origins.split(",") if x.strip()], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
    app.include_router(timeline_router)
    app.include_router(sleep_router)
    app.include_router(roster_router)
    app.include_router(baseline_router)
    app.include_router(commute_router)
    app.include_router(schedule_router)
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}
    return app


app = create_app()
