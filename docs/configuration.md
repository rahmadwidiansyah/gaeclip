# Configuration Reference

Configuration is loaded from `.env` for local development and must be validated
before starting API/worker. `.env.example` contains names and local defaults; it
does not contain secrets.

| Variable | Type | Default | Service | Secret |
| --- | --- | --- | --- | --- |
| `GEMINI_API_KEY` | string | empty | worker | yes |
| `REDIS_URL` | URL | `redis://redis:6379/0` | api/worker | no |
| `STORAGE_ROOT` | path | `/app/storage` | api/worker | no |
| `API_HOST` | host | `127.0.0.1` local / `0.0.0.0` container | api | no |
| `API_PORT` | integer | `8000` | api | no |
| `NEXT_PUBLIC_API_BASE_URL` | URL | `http://127.0.0.1:8000` | frontend | no |
| `FRONTEND_HOST` | host | `127.0.0.1` | frontend | no |
| `FRONTEND_PORT` | integer | `3000` | frontend | no |
| `WORKER_CONCURRENCY` | integer | `1` | worker | no |
| `MAX_SOURCE_DURATION_SECONDS` | integer | `7200` | api/worker | no |
| `MAX_CLIPS` | integer | `3` | api/worker | no |
| `MIN_CLIP_DURATION_SECONDS` | integer | `30` | api/worker | no |
| `MAX_CLIP_DURATION_SECONDS` | integer | `60` | api/worker | no |
| `CLIP_BUFFER_SECONDS` | float | `1.5` | worker | no |
| `CLIP_DOWNLOAD_CONCURRENCY` | integer | `2` | worker | no |
| `CLIP_PROCESS_CONCURRENCY` | integer (`0` = auto: desktop 1, server `min(2, cpu//2)`) | `0` | worker | no |
| `CLEANUP_INTERMEDIATE_ON_COMPLETE` | boolean | `false` | worker | no |
| `MAX_TRANSCRIPT_CHARS` | integer | `400000` | worker | no |
| `MAX_ARTIFACT_BYTES` | integer | `524288000` | worker | no |
| `MAX_JOB_SECONDS` | integer | `3600` | worker | no |
| `MAX_LLM_OUTPUT_TOKENS` | integer | `4096` | worker | no |
| `MAX_CONCURRENT_JOBS` | integer | `1` | api/worker | no |
| `ARTIFACT_RETENTION_HOURS` | integer | `24` | worker | no |
| `INTERMEDIATE_RETENTION_HOURS` | integer | `6` | worker | no |
| `PUBLIC_MODE` | boolean | `false` | api | no |
| `API_AUTH_TOKEN` | string (secret, env-only) | `` | api | no |
| `JOB_RATE_LIMIT_PER_MINUTE` | integer | `60` | api | no |
| `AUDIT_MAX_BYTES` | integer (bytes) | `52428800` (50 MiB) | api | no |
| `SIGNED_URL_SECRET` | string (secret, env-only) | `` | api | no |
| `GEMINI_MODEL` | string | `gemini-3.8-flash` | worker | no |
| `GEMINI_TIMEOUT_SECONDS` | integer (seconds) | `300` | worker | no |
| `GEMINI_MAX_ATTEMPTS` | integer | `18` | worker | no |
| `GEMINI_RETRY_MAX_ATTEMPTS` | integer | `1` | worker | no |
| `GEMINI_TOTAL_BUDGET_SECONDS` | integer (seconds) | `300` | worker | no |
| `AI_MODEL_MODE` | enum (`automatic`/`manual`) | `automatic` | worker | no |
| `AI_PRIMARY_MODEL` | string (model id, empty = legacy `GEMINI_MODEL`) | `` | worker | no |
| `AI_FALLBACK_MODELS` | string (JSON list of model ids) | `[]` | worker | no |
| `AI_FREE_TIER_ONLY` | boolean | `true` | worker | no |
| `AI_FALLBACK_ON_FAILURE` | boolean | `true` | worker | no |
| `MODEL_DISCOVERY_CACHE_TTL` | integer (seconds, env-only) | `21600` | api | no |
| `RENDER_PROFILE` | enum (`fast`/`balanced`/`quality`) | `quality` | worker | no |
| `WHISPER_MODEL` | string | `small` | worker | no |
| `TRANSCRIPT_SOURCE` | enum (`youtube_first`/`whisper_only`/`youtube_only`) | `youtube_first` | worker | no |
| `TELEGRAM_ENABLED` | boolean | `false` | api/worker | no |
| `TELEGRAM_BOT_TOKEN` | string (secret, stored encrypted) | `` | api/worker | yes |
| `TELEGRAM_CHAT_ID` | string (number, negative number, or `@username`) | `` | api/worker | no |
| `TELEGRAM_NOTIFY_FINISHED` | boolean | `true` | worker | no |
| `TELEGRAM_NOTIFY_FAILED` | boolean | `true` | worker | no |

Gemini curation first attempts every provider/model pair once, then retries
the transient failures in a second pass. `GEMINI_MAX_ATTEMPTS` caps the total
attempts and `GEMINI_TOTAL_BUDGET_SECONDS` caps the wall-clock time spent on
one curation request. A stored `GEMINI_TIMEOUT_SECONDS` of exactly `30` is
retuned to `90` on migration; other values are left alone.

Telegram settings are application settings (Redis/SQLite-backed, managed from
Settings → Notifikasi). The `.env` entries are first-boot seeds only. Enabling
notifications requires both a valid Bot Token and Chat ID; sending happens on a
background thread so Telegram outages never fail a job. `GET
/api/v1/settings/notifications/telegram` exposes status only (no token), and
`POST /api/v1/settings/notifications/telegram/test` sends a test message using
the saved configuration.

`AI_FALLBACK_ON_FAILURE=false` makes curation strict: any AI rejection or
skip (including a missing API key/provider) raises `AI_CURATION_FAILED` and
the job fails instead of using heatmap, transcript heuristic, or deterministic
windows. Default `true` preserves the existing fallback chain.

Optional visual dependencies are installed with the `vision` extra. They are
deliberately not part of the base lock because PyTorch wheels differ by CPU,
CUDA, and operating system. See [visual-models](visual-models.md).
`requirements.lock` is currently minimal (pydantic stack only) and does not
yet pin `yt-dlp`/API/frontend dependencies. The Windows desktop build uses
`requirements-windows.lock` (exact Python 3.12 package set), and
`src-tauri/Cargo.lock` pins the Rust/Tauri crates.

## Implementation status (2026-09-14)

- Enforced by `Settings`: `MAX_*` limits, `MIN<MAX`, positive values,
  `CLIP_BUFFER_SECONDS` 0–5, `PUBLIC_MODE=true` requires a non-loopback host
  and a non-empty `API_AUTH_TOKEN`. The token enables bearer auth for the
  API (`GET /health/live` and the header-less clip/avatar/provider-media
  reads stay open).
- Documented but not enforced: `WORKER_CONCURRENCY` (Celery CLI flag, not `Settings`),
  `FRONTEND_HOST/PORT`, `LOG_LEVEL`, `REDIS_URL` (read via `os.getenv` directly).
- Retention enforcement is available via `gaeclip retention [--dry-run]` and can
  be scheduled with cron or a systemd timer.
- Audit logging writes structured JSON lines to `<STORAGE_ROOT>/audit.jsonl`;
  rotation occurs when the file exceeds `AUDIT_MAX_BYTES`.
- Rate limiting applies to mutating HTTP methods (POST/PUT/PATCH/DELETE) per IP
  or per bearer token (when `API_AUTH_TOKEN` is set). Override with
  `JOB_RATE_LIMIT_PER_MINUTE=0` to disable.
- Signed download URLs can be generated with `gaeclip.signed_urls.sign()` when
  `SIGNED_URL_SECRET` is configured; the middleware does not yet validate them
  (future work).
- A Prometheus-style metrics endpoint is exposed at `/metrics`.
- Backup and restore are CLI commands: `gaeclip backup <output.tar.gz>` and
  `gaeclip restore <input.tar.gz> [--target <dir>]`.
- Local `.env` drift: `GEMINI_MODEL` is `gemini-3.5-flash` locally vs default
  `gemini-2.5-flash`; legacy `FRONTEND_ORIGIN` (singular) vs canonical
  `FRONTEND_ORIGINS` (plural, now present).

## Validation rules

- `PUBLIC_MODE=false` requires API, frontend, and Redis host bindings to remain
  loopback/local. The application rejects `PUBLIC_MODE=true` unless
  `API_AUTH_TOKEN` is set; a public bind with `PUBLIC_MODE=false` is still the
  operator's responsibility and should be firewalled or fronted by Cloudflare
  Access.
- `MIN_CLIP_DURATION_SECONDS < MAX_CLIP_DURATION_SECONDS`.
- `MAX_CLIPS` and `MAX_CONCURRENT_JOBS` must be positive.
- retention values and timeouts must be positive.
- `STORAGE_ROOT` must be writable and have sufficient free space.
- `GEMINI_API_KEY` is required only when the selected curation provider is Gemini;
  mock/deterministic curation is allowed for tests.
- If Gemini times out or returns an invalid/error response, curation falls back
  automatically. When YouTube exposes an audience heatmap, fallback windows
  are ranked by its highest-intensity timestamps.
- Secrets must not be printed in startup logs.

The browser uses `NEXT_PUBLIC_API_BASE_URL`; `redis` and `api` Docker hostnames
are internal container DNS names and must never be put into a browser-facing
variable.
