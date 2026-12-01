"""Pengaturan status dan pengiriman notifikasi Telegram.

Notifikasi mengikuti pola yang sama dengan ocr-arsip: pesan dikirim di
background sehingga kegagalan Telegram tidak pernah menggagalkan job.
Kredensial memakai AppSettings (terenkripsi bersama secret lain), dan status
terakhir disimpan di hash ``gaeclip:notification_meta``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

from .app_settings import (
    AppSettings,
    TELEGRAM_CHAT_ID_PATTERN,
    TELEGRAM_TOKEN_PATTERN,
)
from .errors import GaeclipError, ValidationError

logger = logging.getLogger("gaeclip.telegram")

TELEGRAM_API = "https://api.telegram.org"
META_HASH = "gaeclip:notification_meta"
MAX_MESSAGE_LENGTH = 3900
MAX_ITEM_LINES = 8
MAX_FLAG_LINES = 6


class TelegramDeliveryError(GaeclipError):
    code = "TELEGRAM_DELIVERY_FAILED"


def _escape_md(text: str) -> str:
    """Escape karakter khusus Telegram Markdown v1 pada konten dinamis."""
    for ch in ("*", "_", "`", "["):
        text = text.replace(ch, f"\\{ch}")
    return text


def _code(text: Any) -> str:
    """Konten dinamis di dalam code span (backtick di dalamnya aman)."""
    return "`" + str(text or "").replace("`", "'") + "`"


def _safe_detail(text: str, token: str) -> str:
    """Jangan pernah mengembalikan/mencatat token di pesan error."""
    if token:
        text = text.replace(token, "***")
    return text[:300]


def _send_text(token: str, chat_id: str, text: str, timeout: float = 8.0) -> None:
    url = f"{TELEGRAM_API}/bot{token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = str(json.loads(exc.read().decode("utf-8", errors="replace")).get("description") or "")
        except Exception:
            pass
        message = f"Telegram API {exc.code}: {detail}" if detail else f"Telegram API {exc.code}"
        raise TelegramDeliveryError(_safe_detail(message, token)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TelegramDeliveryError(
            _safe_detail(f"Tidak dapat menghubungi Telegram: {exc}", token)
        ) from exc

    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        parsed = {}
    if not parsed.get("ok", True):
        description = str(parsed.get("description") or "Balasan Telegram tidak valid")
        raise TelegramDeliveryError(_safe_detail(description, token))


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _meta(client: Any) -> dict[str, str]:
    try:
        raw = client.hgetall(META_HASH) or {}
    except Exception:
        logger.warning("Gagal membaca meta notifikasi Telegram", exc_info=True)
        return {}
    return {_decode(key): _decode(value) for key, value in raw.items()}


def _record_result(client: Any, error: str = "") -> None:
    values = {"last_error": str(error)[:500] if error else ""}
    if not error:
        values["last_sent_at"] = str(time.time())
    try:
        # key=None keeps compatibility with store clients that require the
        # positional argument (real redis-py accepts it with a mapping).
        client.hset(META_HASH, None, mapping=values)
    except Exception:
        logger.warning("Gagal mencatat hasil notifikasi Telegram", exc_info=True)


def clear_last_error(client: Any) -> None:
    """Hapus error lama setelah konfigurasi diubah (seperti ocr-arsip)."""
    try:
        client.hset(META_HASH, "last_error", "")
    except Exception:
        logger.warning("Gagal membersihkan status error Telegram", exc_info=True)


def _settings(client: Any) -> dict[str, Any]:
    service = AppSettings(client)
    return {
        "enabled": bool(service.get("TELEGRAM_ENABLED")),
        "bot_token": str(service.get("TELEGRAM_BOT_TOKEN") or ""),
        "chat_id": str(service.get("TELEGRAM_CHAT_ID") or ""),
        "notify_finished": bool(service.get("TELEGRAM_NOTIFY_FINISHED")),
        "notify_failed": bool(service.get("TELEGRAM_NOTIFY_FAILED")),
    }


def get_public_status(client: Any) -> Dict[str, Any]:
    """Status untuk UI. Token asli tidak pernah dikembalikan."""
    settings = _settings(client)
    meta = _meta(client)
    token = settings["bot_token"]
    try:
        last_sent_at = float(meta.get("last_sent_at") or 0) or None
    except (TypeError, ValueError):
        last_sent_at = None
    return {
        "enabled": settings["enabled"],
        "chat_id": settings["chat_id"],
        "notify_finished": settings["notify_finished"],
        "notify_failed": settings["notify_failed"],
        "token_configured": bool(token),
        "token_suffix": token[-4:] if len(token) >= 4 else "",
        "last_sent_at": last_sent_at,
        "last_error": meta.get("last_error") or "",
    }


def send_test(
    client: Any,
    *,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Kirim pesan tes. Token/chat ID kosong memakai nilai tersimpan."""
    token = str(bot_token or "").strip()
    target = str(chat_id or "").strip()
    if target and not TELEGRAM_CHAT_ID_PATTERN.match(target):
        raise ValidationError("Chat ID harus angka (boleh negatif) atau @username.")
    if token and not TELEGRAM_TOKEN_PATTERN.match(token):
        raise ValidationError("Format Bot Token tidak valid (contoh: 123456789:AA...).")

    if not token or not target:
        saved = _settings(client)
        token = token or saved["bot_token"]
        target = target or saved["chat_id"]
    if not token:
        raise ValidationError("Bot Token belum diisi.")
    if not target:
        raise ValidationError("Chat ID belum diisi.")

    try:
        _send_text(token, target, "*✅ Tes notifikasi GaeClip berhasil.*", timeout=10.0)
    except Exception as exc:
        _record_result(client, str(exc))
        raise
    _record_result(client)
    return {"sent": True}


def _truncate(text: str) -> str:
    if len(text) <= MAX_MESSAGE_LENGTH:
        return text
    return text[:MAX_MESSAGE_LENGTH].rstrip() + "\n…"


def _format_finished(job: Dict[str, Any]) -> str:
    video = job.get("video") or {}
    raw_name = str(video.get("title") or job.get("source_url") or "Tanpa nama")
    partial = job.get("status") == "partial"
    header = (
        "*⚠️ Pemrosesan Selesai — Sebagian Gagal*"
        if partial
        else "*✅ Pemrosesan Selesai*"
    )
    lines = [header, "", _code(raw_name), "", "*📊 Ringkasan*"]
    lines.append(f"• Status: {'Sebagian klip gagal' if partial else 'Siap dipakai'}")

    channel = str(video.get("channel_name") or "").strip()
    if channel:
        lines.append(f"• Channel: {_escape_md(channel)}")
    source = str(job.get("source_url") or "").strip()
    if source:
        lines.append(f"• Sumber: {_escape_md(source)}")

    clips = list(job.get("clips") or [])
    tasks = list(job.get("clip_tasks") or [])
    task_lookup = {
        str(task.get("clip_id")): task
        for task in tasks
        if isinstance(task, dict)
    }
    failed_tasks = [task for task in tasks if task.get("status") == "failed"]
    if clips:
        suffix = f" ({len(failed_tasks)} gagal)" if failed_tasks else ""
        lines.append(f"• Klip: {len(clips)} berhasil{suffix}")

    curation = job.get("curation") or {}
    method = str(curation.get("curation_method") or curation.get("source") or "").strip()
    if method:
        lines.append(f"• Kurasi: {_escape_md(method)}")
    provider = str(curation.get("provider_name") or curation.get("provider") or "").strip()
    model = str(curation.get("model") or curation.get("model_used") or "").strip()
    label = " / ".join(part for part in (provider, model) if part)
    if label:
        lines.append(f"• Model: {_escape_md(label)}")

    if clips:
        lines.append("")
        lines.append("*🎬 Daftar Klip*")
        for index, clip in enumerate(clips[:MAX_ITEM_LINES], start=1):
            title = _escape_md(str(clip.get("title") or f"Klip {index}").strip())
            lines.append(f"{index}. *{title}*")
            task = task_lookup.get(str(clip.get("clip_id"))) or {}
            duration = clip.get("duration_seconds") or task.get("duration_seconds")
            try:
                if duration:
                    lines.append(f"   • Durasi: {int(round(float(duration)))} detik")
            except (TypeError, ValueError):
                pass
            try:
                score = float(clip.get("score"))
            except (TypeError, ValueError):
                score = None
            if score is not None:
                lines.append(f"   • Skor: {int(round(score * 100))}%")
        remaining = len(clips) - MAX_ITEM_LINES
        if remaining > 0:
            lines.append(f"… dan {remaining} klip lainnya")

    if failed_tasks:
        lines.append("")
        lines.append("*📝 Catatan*")
        for task in failed_tasks[:MAX_FLAG_LINES]:
            error = (task.get("error") or {}).get("message") or ""
            message = _escape_md(str(error or "Render gagal").strip())
            title = _escape_md(str(task.get("title") or "Klip").strip())
            lines.append(f"• {title}: {message}")

    return _truncate("\n".join(lines))


def _format_failed(job: Dict[str, Any], message: str) -> str:
    video = job.get("video") or {}
    raw_name = str(video.get("title") or job.get("source_url") or "Tanpa nama")
    lines = [
        "*❌ Pemrosesan Gagal*",
        "",
        _code(raw_name),
        "",
        f"• Tahap: {_escape_md(str(job.get('stage') or '-'))}",
        f"• Job ID: {_escape_md(str(job.get('job_id') or '-'))}",
        f"• Error: {_escape_md(str(message or 'Tanpa keterangan')[:500])}",
    ]
    return _truncate("\n".join(lines))


def _dispatch(client: Any, event: str, builder: Callable[[], str]) -> None:
    try:
        settings = _settings(client)
    except Exception:
        logger.warning("Gagal membaca pengaturan Telegram", exc_info=True)
        return
    if not settings["enabled"]:
        return
    if event == "finished" and not settings["notify_finished"]:
        return
    if event == "failed" and not settings["notify_failed"]:
        return
    token, chat_id = settings["bot_token"], settings["chat_id"]
    if not token or not chat_id:
        return

    def run() -> None:
        try:
            text = builder()
        except Exception as exc:
            logger.warning("Gagal membentuk pesan Telegram: %s", exc)
            _record_result(client, str(exc))
            return
        try:
            _send_text(token, chat_id, text)
        except Exception as exc:
            logger.warning("Gagal mengirim notifikasi Telegram: %s", exc)
            _record_result(client, str(exc))
        else:
            _record_result(client)

    threading.Thread(target=run, daemon=True, name="telegram-notify").start()


def notify_finished(client: Any, job: Dict[str, Any]) -> None:
    """Kirim notifikasi job selesai (completed/partial), bila diaktifkan."""
    _dispatch(client, "finished", lambda: _format_finished(job))


def notify_failed(client: Any, job: Dict[str, Any], message: str) -> None:
    """Kirim notifikasi job gagal, bila diaktifkan."""
    _dispatch(client, "failed", lambda: _format_failed(job, message))
