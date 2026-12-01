"""Ringkasan progres job untuk panel "Log Progres" di detail job.

Event disimpan sebagai satu JSON array per job di hash Redis (kompatibel
dengan SQLite shim desktop). Tidak memakai list operations agar kontrak
runtime tetap sama. Kegagalan menulis tidak pernah mengganggu job.
"""

from __future__ import annotations

import json
import time
from typing import Any

EVENTS_HASH = "gaeclip:job_events"
MAX_EVENTS = 200


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def list_events(client: Any, job_id: str) -> list[dict[str, Any]]:
    if client is None:
        return []
    try:
        raw = client.hget(EVENTS_HASH, job_id)
    except Exception:
        return []
    if not raw:
        return []
    try:
        data = json.loads(_text(raw))
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def _save(client: Any, job_id: str, events: list[dict[str, Any]]) -> None:
    try:
        client.hset(
            EVENTS_HASH,
            job_id,
            json.dumps(events[-MAX_EVENTS:], ensure_ascii=False),
        )
    except Exception:
        pass


def append_event(
    client: Any,
    job_id: str,
    stage: str,
    status: str,
    detail: str | None = None,
) -> None:
    """Tambah event, atau lewati bila identik dengan entri terakhir."""
    if client is None:
        return
    entry = {
        "created_at": time.time(),
        "stage": str(stage or ""),
        "status": str(status or ""),
        "detail": str(detail or ""),
    }
    events = list_events(client, job_id)
    if events:
        last = events[-1]
        if all(last.get(key) == value for key, value in entry.items() if key != "created_at"):
            return
    events.append(entry)
    _save(client, job_id, events)


def clear_events(client: Any, job_id: str) -> None:
    if client is None:
        return
    try:
        client.hdel(EVENTS_HASH, job_id)
    except Exception:
        pass
