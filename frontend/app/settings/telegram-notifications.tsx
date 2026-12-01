"use client";

import { useEffect, useState } from "react";
import { getTelegramStatus, testTelegram } from "../lib/api";
import type { TelegramStatus } from "../lib/types";

type Push = (message: string, kind?: "info" | "success" | "error") => void;

/** Status pengiriman dan tombol tes. Konfigurasi disimpan lewat Settings UI;
 *  tes memakai nilai yang sudah tersimpan (token tidak dikirim dari UI). */
export function TelegramStatusCard({
  apiBase,
  push,
  refreshKey,
}: {
  apiBase: string;
  push: Push;
  refreshKey: number;
}) {
  const [status, setStatus] = useState<TelegramStatus | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getTelegramStatus(apiBase)
      .then((value) => { if (!cancelled) setStatus(value); })
      .catch(() => { if (!cancelled) setStatus(null); });
    return () => { cancelled = true; };
  }, [apiBase, refreshKey]);

  const onTest = async () => {
    setBusy(true);
    try {
      const result = await testTelegram(apiBase);
      setStatus(await getTelegramStatus(apiBase));
      push(result.sent ? "Pesan tes Telegram terkirim" : "Tes selesai", "success");
    } catch (error) {
      push(error instanceof Error ? error.message : "Gagal mengirim pesan tes", "error");
      getTelegramStatus(apiBase).then(setStatus).catch(() => undefined);
    } finally {
      setBusy(false);
    }
  };

  const lastSent = status?.last_sent_at
    ? new Date(status.last_sent_at * 1000).toLocaleString("id-ID")
    : "—";

  return (
    <section className="card" aria-label="Status notifikasi Telegram">
      <div className="card-head">
        <h2>Status &amp; Tes Kirim</h2>
        <p>Gunakan pengaturan yang sudah disimpan. Notifikasi dikirim di background saat job selesai atau gagal.</p>
      </div>
      <ul className="kv">
        <li>
          <span>Status</span>
          <span className={`chip chip-${status?.enabled ? "ok" : "muted"}`}>
            {status ? (status.enabled ? "Aktif" : "Nonaktif") : "…"}
          </span>
        </li>
        <li>
          <span>Bot Token</span>
          <span className={`chip chip-${status?.token_configured ? "ok" : "muted"}`}>
            {status?.token_configured ? `Terkonfigurasi (••••${status.token_suffix})` : "Belum dikonfigurasi"}
          </span>
        </li>
        <li><span>Chat ID</span><span className="mono-sm">{status?.chat_id || "—"}</span></li>
        <li>
          <span>Job selesai</span>
          <span>{status?.notify_finished ? "Dikirim" : "Tidak dikirim"}</span>
        </li>
        <li>
          <span>Job gagal</span>
          <span>{status?.notify_failed ? "Dikirim" : "Tidak dikirim"}</span>
        </li>
        <li><span>Terakhir terkirim</span><span>{lastSent}</span></li>
      </ul>
      {status?.last_error && (
        <p className="banner banner-error" role="status">
          Pengiriman terakhir gagal: {status.last_error}
        </p>
      )}
      <div style={{ marginTop: 12 }}>
        <button type="button" className="btn btn-tonal btn-sm" onClick={onTest} disabled={busy}>
          {busy ? "Mengirim…" : "Tes kirim"}
        </button>
      </div>
    </section>
  );
}
