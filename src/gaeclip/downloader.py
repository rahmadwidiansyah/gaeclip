from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path

from .errors import ExternalCommandError
from .media import run_command
from .url import validate_youtube_url


MIN_SECTION_BYTES = 100_000
STREAM_URL_CACHE_TTL_SECONDS = 180.0
STREAM_URL_CACHE_MAX_ENTRIES = 32


class StreamUrlCache:
    """Thread-safe TTL + singleflight cache for resolved yt-dlp stream pairs."""

    def __init__(self, ttl_seconds: float = STREAM_URL_CACHE_TTL_SECONDS,
                 max_entries: int = STREAM_URL_CACHE_MAX_ENTRIES):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, str], tuple[float, tuple[str, str]]] = OrderedDict()
        self._inflight: dict[tuple[str, str, str], threading.Lock] = {}

    def _flight_lock(self, key: tuple[str, str, str]) -> threading.Lock:
        with self._lock:
            lock = self._inflight.get(key)
            if lock is None:
                lock = threading.Lock()
                self._inflight[key] = lock
            return lock

    def get_or_resolve(
        self,
        key: tuple[str, str, str],
        resolver,
    ) -> tuple[str, str]:
        now = time.monotonic()
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and (now - hit[0]) <= self.ttl_seconds:
                self._entries.move_to_end(key)
                return hit[1]
        flight_lock = self._flight_lock(key)
        with flight_lock:
            now = time.monotonic()
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None and (now - hit[0]) <= self.ttl_seconds:
                    self._entries.move_to_end(key)
                    return hit[1]
            resolved = resolver()
            with self._lock:
                self._entries[key] = (time.monotonic(), resolved)
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
            return resolved

    def invalidate(self, key: tuple[str, str, str]) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_STREAM_URL_CACHE = StreamUrlCache()


def _ytdlp_base_args() -> list[str]:
    """Shared resilience flags for every yt-dlp invocation.

    YouTube throttles bursty clients (HTTP 429) and escalates to bot
    checks ("Sign in to confirm you're not a bot"). These flags back
    off exponentially, space out metadata requests, and attach login
    cookies when the operator provides them via YTDLP_COOKIES_FILE
    (Netscape cookies.txt, e.g. exported from a logged-in browser).
    """
    import os

    args = [
        "--no-playlist",
        "--retries", "10",
        "--fragment-retries", "10",
        "--retry-sleep", "exp=2:30",
        "--sleep-requests", "1",
        # YouTube's n-sig JS challenge: solved locally via deno using the
        # EJS remote component (required since mid-2026; without it even
        # logged-in sessions get "The page needs to be reloaded").
        "--js-runtimes", "deno",
        "--remote-components", "ejs:github",
    ]
    cookies = os.getenv("YTDLP_COOKIES_FILE", "").strip()
    if cookies:
        args += ["--cookies", cookies]
    return args


def _check_media_size(path: Path, context: str) -> None:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ExternalCommandError(f"{context}: downloaded file is unreadable: {exc}") from exc
    if size < MIN_SECTION_BYTES:
        raise ExternalCommandError(
            f"{context}: downloaded file is too small ({size} bytes), likely a truncated section"
        )


def download_video(url: str, output_dir: Path, yt_dlp: str = "yt-dlp") -> Path:
    validate_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "source.%(ext)s"
    result = run_command([
        yt_dlp, *_ytdlp_base_args(), "--restrict-filenames",
        "--concurrent-fragments", "4",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
        "--merge-output-format", "mp4",
        "-o", str(output), url,
    ])
    files = sorted(output_dir.glob("source.*"))
    media = next((path for path in files if path.suffix.lower() in {".mp4", ".mkv", ".webm"}), None)
    if media is None:
        raise ExternalCommandError(f"yt-dlp completed without a media file: {result.stdout[-500:]}")
    _check_media_size(media, "download_video")
    return media


def video_metadata(url: str, yt_dlp: str = "yt-dlp") -> dict:
    validate_youtube_url(url)
    result = run_command([
        yt_dlp, *_ytdlp_base_args(), "--skip-download", "--dump-single-json", url,
    ])
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ExternalCommandError("yt-dlp returned invalid metadata JSON") from exc
    return payload


def video_duration(url: str, yt_dlp: str = "yt-dlp") -> float | None:
    duration = video_metadata(url, yt_dlp=yt_dlp).get("duration")
    return float(duration) if duration is not None else None


def _direct_stream_url(url: str, format_selector: str, yt_dlp: str = "yt-dlp") -> str:
    """Resolve a single direct (googlevideo) stream URL via `yt-dlp -g`."""
    result = run_command([
        yt_dlp, *_ytdlp_base_args(), "-g", "-f", format_selector, url])
    for line in result.stdout.splitlines():
        candidate = line.strip()
        if candidate.startswith("http"):
            return candidate
    raise ExternalCommandError(
        f"yt-dlp returned no stream URL for format {format_selector!r}"
    )


def _resolve_stream_pair(
    url: str,
    video_selector: str,
    yt_dlp: str = "yt-dlp",
) -> tuple[str, str]:
    """Resolve (video_url, audio_url) in ONE yt-dlp -g invocation when possible.

    Handles both separate streams (2 URLs -> (v, a)) and muxed streams
    (1 URL -> (v, v)). Falls back to two separate calls only if the combined
    selector fails or produces no URLs.
    """
    combined_selector = f"{video_selector}+ba/{video_selector}"
    try:
        result = run_command([
            yt_dlp, *_ytdlp_base_args(), "-g", "-f", combined_selector, url,
        ])
        urls = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip().startswith("http")
        ]
        if len(urls) >= 2:
            return urls[0], urls[1]
        if len(urls) == 1:
            return urls[0], urls[0]
    except ExternalCommandError:
        pass
    video_url = _direct_stream_url(url, video_selector, yt_dlp)
    audio_url = _direct_stream_url(url, "ba", yt_dlp)
    return video_url, audio_url


def _sanitize_error(message: str) -> str:
    """Strip signed stream URLs (sig tokens) from user-facing errors."""
    import re
    message = re.sub(r"https?://\S+", "<stream-url>", message)
    return message[-500:]


def download_video_section(
    url: str,
    output_dir: Path,
    start: float,
    end: float,
    name: str,
    yt_dlp: str = "yt-dlp",
    stream_cache: StreamUrlCache | None = None,
) -> Path:
    """Download only [start, end] with guaranteed video+audio streams.

    NOTE: yt-dlp's `--download-sections` cutting silently drops the video
    stream on fragmented DASH/HLS sources (ffmpeg copies 0 video frames but
    still exits 0). Instead we resolve direct stream URLs with `yt-dlp -g`
    and cut locally with ffmpeg using accurate seek + video re-encode.
    """
    from .media import verify_clip

    validate_youtube_url(url)
    if not end > start:
        raise ExternalCommandError(f"Invalid section range: start={start} end={end}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{name}.mp4"
    if output.exists():
        output.unlink()
    cache = stream_cache if stream_cache is not None else _STREAM_URL_CACHE
    last_error: str = "unknown error"
    # Try full quality first, then step down. URLs are cached with TTL +
    # singleflight per (url, selector) and invalidated immediately on error.
    for video_selector in ("bv*[height<=1080]", "bv*[height<=720]", "bv*[height<=480]"):
        cache_key = (url, video_selector, yt_dlp)
        try:
            video_url, audio_url = cache.get_or_resolve(
                cache_key,
                lambda sel=video_selector: _resolve_stream_pair(url, sel, yt_dlp),
            )
            if video_url == audio_url:
                input_args = [
                    "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", video_url,
                    "-map", "0:v:0", "-map", "0:a:0",
                ]
            else:
                input_args = [
                    "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", video_url,
                    "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", audio_url,
                    "-map", "0:v:0", "-map", "1:a:0",
                ]
            run_command([
                "ffmpeg", "-y", "-hide_banner", "-v", "warning",
                *input_args,
                # Near-transparent intermediate (CRF 16): this file is cut
                # again + re-encoded at final render, so a lossy CRF 20 here
                # would stack generation loss twice onto the output.
                "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart",
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero",
                "-shortest", str(output),
            ])
            _check_media_size(output, f"download_video_section {name}")
            verify_clip(output, expected_duration=end - start)
            return output
        except ExternalCommandError as exc:
            cache.invalidate(cache_key)
            last_error = _sanitize_error(str(exc))
            if output.exists():
                output.unlink()
            continue
    raise ExternalCommandError(
        f"download_video_section {name} gagal di semua kualitas, "
        f"kesalahan terakhir: {last_error}"
    )


def download_audio(url: str, output_dir: Path, yt_dlp: str = "yt-dlp") -> Path:
    validate_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "audio.%(ext)s"
    result = run_command([
        yt_dlp, *_ytdlp_base_args(), "--restrict-filenames", "-f", "ba",
        "-o", str(output), url,
    ])
    audio = next(iter(sorted(output_dir.glob("audio.*"))), None)
    if audio is None:
        raise ExternalCommandError(f"yt-dlp completed without an audio file: {result.stdout[-500:]}")
    return audio


def download_subtitles(
    url: str,
    output_dir: Path,
    language: str = "id",
    yt_dlp: str = "yt-dlp",
) -> Path | None:
    validate_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "subtitles.%(ext)s"
    try:
        run_command([
            yt_dlp, *_ytdlp_base_args(), "--skip-download",
            "--write-auto-subs", "--write-subs", "--sub-langs", language,
            "--sub-format", "vtt/srt", "--convert-subs", "vtt",
            "-o", str(output), url,
        ])
    except ExternalCommandError as exc:
        if "subtitle" not in str(exc).lower() and "subtitles" not in str(exc).lower():
            raise
    return next(iter(sorted(output_dir.glob("subtitles.*"))), None)
