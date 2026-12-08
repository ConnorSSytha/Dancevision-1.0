"""WebSocket stream of job progress events.

Protocol: on connect the server sends ``{"kind": "snapshot", "jobs": [...]}`` with active jobs and
jobs finished in the last 15 minutes, then one ``{"kind": "job", "jobs": [job]}`` message per
update. Clients may send any text as a keep-alive; it is ignored.
"""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.schemas.jobs import JobEvent
from app.services.jobs import get_job_manager

router = APIRouter(tags=["events"])


@router.websocket("/api/ws")
async def job_events(ws: WebSocket) -> None:
    await ws.accept()
    manager = get_job_manager()
    queue = manager.bus.subscribe()
    try:
        snapshot = await asyncio.to_thread(manager.list, recent_seconds=15 * 60, limit=200)
        await ws.send_text(JobEvent(kind="snapshot", jobs=snapshot).model_dump_json())

        async def drain_client() -> None:
            while True:
                await ws.receive_text()

        reader = asyncio.create_task(drain_client())
        try:
            while True:
                getter = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait({getter, reader}, return_when=asyncio.FIRST_COMPLETED)
                if reader in done:
                    getter.cancel()
                    break
                event = getter.result()
                await ws.send_text(event.model_dump_json())
        finally:
            reader.cancel()
            with contextlib.suppress(BaseException):
                await reader
    except WebSocketDisconnect:
        pass
    finally:
        manager.bus.unsubscribe(queue)
