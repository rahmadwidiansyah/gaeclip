# Auto-Framing Inspeksi & Laporan Teknis — 2026-12-02

**Status:** Baca-saja, belum ada perubahan kode. Semua metrik diambil dari *real footage* dua orang (`c006416.mp4`, `c006981.mp4`, `c003454.mp4`, `c007908.mp4`, `c003529.mp4`) di container `gaeclip-app-1` (CPU-only PyTorch 2.15).

---

## 1. Inventaris Model & Dependensi

| Aset | Ukuran | Lokasi | Status Docker | Catatan |
|---|---|---|---|---|
| `blaze_face_short_range.tflite` | 224 KB | `models/` + image | ✅ ada | MediaPipe face detector, **short-range only** |
| `yolo26n-face.pt` | 5.9 MB | `models/` + image | ⚠️ file ada, tapi `ultralytics` **tidak terpasang** di image → adapter YOLO mati pakai |
| `pretrain_TalkSet.model` | 63 MB | `models/` + image | ✅ ada | TalkNet checkpoint; dimuat lazy saat first escalation |
| `face_landmarker.task` (opsional) | 3.7 MB | belum ship | ❌ | Paket berisi `face_landmarks_detector.tflite` + `face_blendshapes.tflite`; bisa ditambahkan via GCS |
| `pose_landmarker_lite.task` (opsional) | 5.8 MB | belum ship | ❌ | MediaPipe pose |
| Torch (CPU) | ~1.1 GB venv | image | ✅ `pip install torch --index-url https://download.pytorch.org/whl/cpu` | CUDA libs tidak tersedia; container pakai CPU saja |

**Docker image deps per-layer utama:** `python:3.12-slim`, `ffmpeg`, `libgl1/libegl1/libgles2` (ML backend), `node`, `deno`. `framing` extra hanya menarik `mediapipe>=0.10,<0.11`. `opencv` dan `ultralytics` **tidak masuk**.

**Desktop `.venv`:** `ultralytics` 5.0 MB, `torchvision` 11 MB, `polars` 4.7 MB sudah terinstall lokal untuk testing, tapi tetap tidak ada di image final.

---

## 2. Alur Deteksi Per-Frame

```
iter_analysis_frames()
  └─ AdaptiveSampler (motion-gated stride 1/2, still_threshold=0.02, windows=4)
     └─ BlazeFaceDetector.detect(frame, timestamp)
          └─ get_thread_local_mediapipe_detector(blaze_face_short_range.tflite, min_conf=0.4)
               └─ return boxes [ (x1,y1,x2,y2, conf) ] sorted desc, capped max_faces=6
                  └─ IoUTracker.update(ts, boxes)   ← greedy IoU ≥ 0.3, no velocity
                     └─ max_missed=4 → lost; reacquire after 12 missed frames @ IoU≥0.5
```

**Analisis input:**
- `analysis_fps_max = 15` Hz, `analysis_fps_min = 6` Hz, `analysis_max_width = 640` px (default)
- `GAECLIP_FRAMING_PERF_MODE=dev` → fixed 4 fps / 480 px (deterministik, bukan adaptive)
- `adaptive_sampling=True` default → decode full-fps, detect setiap frame ke-1 atau ke-2 (saat masih)
- `previous_frame` disimpan 1 buffer untuk `mouth_motion_ratio` (per-frame temporal, perlu consecutive decode)
- Tidak ada fallback head/body/pose tracker

**BlazeFace biaya per frame (640px):**

| conf | any-face% | both-l+R% | mean ms/frame |
|---|---|---|---|
| 0.2 | 97.9 | 56.3 | ~5.2 |
| 0.3 | 72.2 | 7.6 | — |
| 0.4 (default) | **29.3** | 0.6 | — |

BlazeFace **SHORT-RANGE** hanya merekam wajah menghadap depan (~±15°). Hasil verifikasi visual (`annot_*.jpg`):
- `t=2.0 s` (both frontal): 0.31, 0.44 ✓
- `t=15.0 s` (one 45° side): 0.44 frontal, left **hilang** ✓
- `t=40.0 s` (both side): left hilang, right terdeteksi 0.23; **bok bawah人体** salah deteksi sebagai wajah (conf 0.25)

BlazeFace Full-Range diunduh manual (`/tmp/opencode/blaze_face_full_range.tflite`, 1.08 MB float16):
| model | w | conf | any% | both% | left% | right% | ms/frame | box_w median |
|---|---|---|---|---|---|---|---|---|
| short | 640 | 0.2 | 97.9 | 56.3 | 58.2 | 96.0 | 5.22 | 0.28 |
| **full** | 640 | 0.4 | **100** | **92.8** | **94.3** | 98.9 | **9.9** | **0.058** |
| short | 1280 | 0.4 | 34.3 | 1.2 | 6.8 | 28.7 | 8.5 | — |
| **full** | 1280 | 0.4 | 100 | 92.8 | 93.9 | 98.9 | **12.4** | 0.061 |

Full-range box median ~0.06 vs short ~0.28 → box jauh lebih ketat di kepala, **bukan torso palsu**. Namun FP torso masih ada pada conf rendah di frame tertentu.

---

## 3. Tracker Behavior Saat Wajah Hilang (Side-Turn 0.5–3s)

Data `profile_tracking.py` (confidence=0.2, 819 frames, `c006416`):
- Tracks with ≥3 boxes: 12 dari 14 total
- Track length median: **51 frame (~3.4s)**
- Left-side gaps (>0.5s): 10, >1s: 6, **>3s: 1** (maks 3.27s)
- Right-side gaps: none >0.5s

**Di confidence 0.4 (default):**
- Left present hanya 3.4%, right 26.5%
- Left gap p95 **20.6s**, max 20.6s — **hampir 21 detik tanpa deteksi**
- Only 6 tracks total; track median 29 frame (1.9s)

**Tracker mekanik saat hilang:**
- `Track.box_at(t)` = nearest box at/before t → **stepwise hold** posisi terakhir
- Tidak ada velocity prediction / extrapolasi
- `track_lost_grace_ms` default 700 ms (`FramingConfig.from_env`) — setelah itu track tetap ada tapi `box_at` sudah stale
- `no_speaker_fallback_ms=1800`: jika tidak ada speaker qualified, fallback static center crop
- `anchor_stale_after_ms=1000`: deadzone reset anchor
- `reacquire_missed=12`, `reacquire_iou=0.5`: track ulang bila muncul kembali di area old pos

**Implikasi:** Side-turn <1s → kamera hold (deadzone likely menahan). Side-turn >2s → target bisa "melompat" ke position terakhir sebelum turns atau trigger fallback static jika semua track expired. Tidak ada "look-ahead" yang memperkirakan posisi berikutnya.

---

## 4. Matematika Trajectory

### 4.1 Kalman Filter (`smoothing.filter_run`)
- State: `[x, y, log_s, vx, vy, vs]` (6-dim)
- Process noise q=0.001, measurement noise R=0.02, velocity_decay=0.7
- Predict: `dx = vx*dt`, then `vx *= decay^(dt/0.5)` → **mean-reverting velocity**; momentum mati cepat saat target berhenti
- Update: Joseph form covariance; covariance follow update koreksi juga velociti
- Missing measurement → predict-only coast (caller ensure bounded gaps)

### 4.2 Deadzone (`apply_deadzone`)
- Default deadzone_x=0.04, deadzone_y=0.06 (normalized) → di 1280px = ±23px horizontal, ±38px vertical
- Anchor gate per contiguous `(label, scene)` run: tahan anchor sampai target keluar deadzone
- Exit ease (default 1.0s) memungkinkan transisi mulus keluar deadzone
- Hasil pengukuran drift 0.004/s (sangat pelan): **95% samples dihold**, cuma 2 unique x positions

### 4.3 Limit Motion (`limit_motion`)
- max_velocity=0.6 px/s normal (=60 px/second di 1280), max_acceleration=3.0
- Safety rail: clamp velocity & acceleration. Dalam praktik pengukuran, **limit_trips=0** di semua test clip — rail rarely needed karena deadzone + Kalman sudah smooth.

### 4.4 Merge (`merge_trajectory`)
- `max_position_delta=0.03`, `max_time_gap=0.75`, `sample_step=0.5s`
- Run stabil (displacement <3% frame width) → collapse jadi satu instruction
- Moving person → waypoint instructions agar renderer follow

### 4.5 Sample Keyframes → Sendcmd (`media.sample_keyframes`)
- `trajectory_sample_sec = 0.5s` (10 Hz nominal), lalu `render_trajectory_vertical` re-sample di `command_rate = min(fps_out, max(1, cmd_fps or 10))` → default **10 Hz sendcmd cadence**
- Interpolasi linear BETWEEN keyframes (per output frame basis) untuk source pixel crop; scene cuts = hard-cut duplicate-time pair
- Setiap nilai dibulatkan genap (`_even()`): `((int(round(v))/2)*2)` → max error ±1px
- **Tidak ada sub-pixel interpolation**; coordinate integer pixels

### 4.6 Keyframe Cadence & Hold
Dari `probe_traj.py` (conf=0.2 corrected):
| File | kf step mean | kf step max | kf hold % | cmd steps gt 2px | cmd steps gt 8px |
|---|---|---|---|---|---|
| c006981 | 0.0012 | 0.0627 | 97.6% | 15 | 5 |
| c003454 | 0.0011 | 0.042 | 97.2% | 15 | 15 |
| c007908 | 0.0024 | 0.0865 | 96.3% | 15 | 5 |
| c003529 | 0.0036 | 0.0781 | 93.8% | 40 | 10 |
| | | | | | |
| c006981 (@0.4) | 0.0028 | 0.0509 | 93.7% | 40 | 3 |
| c003454 (@0.4) | 0.0011 | 0.0419 | 97.2% | 15 | 15 |
| c007908 (@0.4) | 0.0019 | 0.0723 | 96.3% | 20 | 20 |
| c003529 (@0.4) | 0.0028 | 0.0701 | 94.5% | 35 | 5 |

**Kalman rise test (step 0.3→0.7, dt=0.5s):** t90 = 1.5 sample = **0.75s** setelah switch event. Deadzone (0.04 normalized ≈ 51px di 1280) + exit_ease 1.0s → practical pan butuh ~0.75–1.5s untuk mencapai target, sesuai pengamatan `median_px_p95 ≈ 0-10px` per step.

**Batasan kecepatan maksimum:**
- `max_crop_velocity=0.6` unit/s → di 854px = 512 px/s. Dengan cadence 10 Hz (100ms step), max step = 51px/step. Terukur `pan_px_s_max` 1200–4220 px/s di output (terjadi saat cross-scene cut, bukan tracking).

---

## 5. Speaker Switch Mechanism

### 5.1 Evidence Fusion
`FaceObservation.active_score` = weighted sum lip/audio/continuity × quality modifier:
- weights default: visual=0.55, audio=0.35, continuity=0.10
- `lip_score` = mouth-motion ratio normalized (`(ratio - 1.2) / 1.5`)
- `audio_score` = global VAD fraction × AV correlation (Pearson 1.2s window), floored 0.25 neutral
- `av_correlation=0.5` DEFAULT ketika kurang 3 samples — netral, bukan veto

**Masalah terbesar terukur:** di `c006416.conf0.2`, maximum `total_score` hanya **0.294** (speaker-009), threshold aktivasi **0.28** → hanya 1 sample yang lolos!

| conf | rows | tracks | act_rows_ge_028 | modes | instr |
|---|---|---|---|---|---|
| 0.2 | 280 | 20 | 1 | single speaker-009 (center 0.781) | 1 |
| 0.4 | 129 | 15 | 11 | split-screen rejected (gap 0.00) | 32 instr, 4 transitions |

Di conf 0.2, system hampir selalu memilih single speaker dengan center kanan (karena right side dominan dideteksi).

### 5.2 Target Manager
- `activation_threshold=0.28`, `switch_threshold=0.33`, `switch_hysteresis_sec=2.0`
- `ambiguity_margin=cfg.overlap_ambiguity_margin` (default ≈ 0) → jika margin < ambig, HOLD
- `score_smoothing_alpha=0.35` (EMA per-window, α=0.35 per 0.5s = tau≈1.4s)
- `min_speaker_hold_ms=900`, `min_speaker_switch_interval_ms=1000`
- `force_switch_score_margin=0.4`: score gap cukup besar bisa override hold

Switch behavior:
- Default `transition_style="cut"`: hard cut (duplicate-time pair)
- `ease` via env `GAECLIP_FRAMING_TRANSITION_STYLE=ease` (jarang dipakai)
- Subdivide-eased runs untuk acquisition-type discontinuities (scene start, occlusion recovery)

---

## 6. Temporal Density & FFmpeg Interpolation

- **Sendcmd cadence**: default 10 Hz (`cmd_fps=10`), 10 command lines per second
- Di 10 Hz, setiap command holding selama ~100ms stepwise sebelum command berikutnya
- Verifikasi `pan_cmd{10,25,30}_crop.txt`:
  - `cmd_fps=10`: 6.8 KB / 10s clip → 100 lines (4 axis × 25 commands)
  - `cmd_fps=25`: 17.1 KB → 250 lines
  - `cmd_fps=30`: 20.5 KB → 300 lines
- FFmpeg `sendcmd` filter: perintah applied saat timestamp melewati → **stepwise hold antar command**, lalu linear interpolation ANTARA command timestamps
- Karena Kalman output di-resample ke 0.5s grid (keyframe_step=0.5s) dan sendcmd tiap 0.1s, **output sebenarnya interpolate linear antara command points**, memberikan gerakan halus meski "staircase" 10 Hz
- Verifikasi render time 10s pan: cmd_fps=10 → 1.45s wall, size=1312 KB; tidak ada perbedaan perceptible dengan 25/30 Hz

---

## 7. Pengukuran Timing Per Stage

### Real footage c006981 (63.8s, 854×480):

**Wall clock (`analyze_section`):**
- conf=0.2: 4.82s | conf=0.4: 4.37s

**Per-stage breakdown (conf=0.2):**
| Stage | ms | Note |
|---|---|---|
| audio_decode | 304 | ffmpeg extract mono 16kHz |
| vad | 28 | numpy energy curve |
| vad_smooth | 0 | negligible |
| observations | 18 | `_observations_from_tracks` fusion |
| timeline | 25 | `build_speaker_timeline` |
| kalman | 22 | `filter_run` smoothing |
| merge/deadzone/limit/build_kf | ≈0 | fast numpy ops |
| **total** | **~4800** | analysis_duration ≈ wall |

Decoding dominates: ~2.17s decode-only, total 3.93s decode+detect (dari bench sebelumnya).

### Render timing (15s section, 854×480 src → 1080×1920 output):
| cmd_fps | wall s | output KB |
|---|---|---|
| 10 | 1.68 | 1415 |
| 25 | 1.64 | 1415 |
| 30 | 1.51 | 1415 |
| static | 1.46 | 1358 |

Render cost flat across cmd_fps (GPU-accelerated H.264 encode, GPU/CPU balanced).

---

## 8. Talking Net (TalkNet) Cost

**Container measurements (CPU, 1 thread):**
- Load: 0.31s, warmup: 0.21s, RSS snapshot: 343 MB
- Batch 1, T=12: **192 ms** per inference
- Batch 1, T=13: **229 ms**
- Batch 4, T=12: **836 ms** → 209 ms/face

**Live job logs (3 clips processed):**
| Job time | windows | triggers | faces scored | infer_ms_total |
|---|---|---|---|---|
| 08:07 | 31 | 40 ambiguous_margin, 3 low_conf | 45 | 4907 |
| 08:21 | 11 | 14 ambiguous | 14 | 1402 |
| 08:34 | 13 | 18 ambiguous | 18 | 1918 |

**Masalah critical terungkap di live logs:**
```
[TALKNET_FALLBACK] reason=score_failed: stack expects each tensor to be equal size,
but got [12, 112, 112] at entry 0 and [9, 112, 112] at entry 1
```
Stack mismatch karena tracks memiliki jumlah frame berbeda di window. **Skenario: batch scoring gagal berulang** → 6 fallback events di log terbaru, hanya sebagian kecil window yang berhasil discoring. Ini berarti **TalkNet escalation sering silent-fail** dan pipeline bergantung penuh heuristic.

**Container test dengan full-range model:**
- Short-range: wall 15.12s, transitions=9, rows=135, tn_infer_ms=4108, tn_faces=36
- Full-range: wall 35.75s (+137%), transitions=5 (-44%), rows=216 (+60%), tn_infer_ms=17468 (+325%), tn_faces=148 (+311%)

**Kesimpulan:** TalkNet beban tinggi (~200ms/window) dan sering fail karena shape mismatch. Benefit marginal di clip ini karena heuristic scores sudah cukup. Namun di kasus crowded/ambiguous (4+ people), TalkNet masih berguna.

---

## 9. Budget Sumber Daya (CPU/RAM/Dependencies)

### Host saat ini:
- 8 CPUs available, 9.6 GiB RAM, **1.1 GiB available**, 8.2 GiB swap used
- Container mem limit: none (0), shm: 64 MB
- Container CPU: none limited (0.6% perc on host during tests)

### Per-stage memory peak:
- Analysis peak RSS: ~201–230 MB (profil `analyze_section` dengan conf=0.2/0.4)
- TalkNet cold load adds 343 MB RSS (torch + model in CPU RAM)
- Total peak dengan TalkNet aktif: ~550-600 MB

### RAM Headroom:
- Host hanya **1.1 GB free** (dari 9.6 GB) dengan 8.2 GB swap
- Proses lain (Postgres, Immich ML, ocr-arsip, ujian-dashboard, cloudflared tunnel) juga berjalan
- FASE 2 parallel processing (`CLIP_PROCESS_CONCURRENCY=2`) meningkatkan risiko OOM jika beberapa job framing bersamaan

### Dependency budget:
- `mediapipe`: ~50 MB disk + GL/X11 runtime deps
- `torch cpu`: 1.1 GB (sudah ada)
- `ultralytics` (untuk YOLO): ~5 MB wheel, ringan
- Optional FaceLandmarker + PoseLandmarker: ~9.5 MB .task files

**Kesimpulan budget:** CPU headroom cukup (single-threaded ML ops). **RAM headroom yang mengikat**. Pemasangan model tambahan (FaceLandmarker/Pose/YOLO) akan menambah ~10-15 MB RAM per model active. TalkNet cold-load sudah 343 MB dan menjadi kandidat pertama untuk di-skip jika resource scarce.

---

## 10. Opsi Teknis yang Tersedia (Belum Dieksekusi)

### 10.1 Side-Detection & Human Awareness

| Opsi | Akurasi Side-Face | Smoothness | Model Size | CPU Impact | RAM Impact | Estimasi Implementasi |
|---|---|---|---|---|---|---|
| **A. Naikkan `min_detection_confidence` 0.4→0.3** | ++ (++ recall, baik untuk frontal) | — | 0 | — | 0 | trivial env var |
| **B. Swap ke `blaze_face_full_range.tflite`** | +++ (94% left, 99% right @ 0.4) | — | +1 MB file | +4-7 ms/frame @ 640px | 0 | ubah resolve_blaze_model path |
| **C. Tambah FaceLandmarker.blendshapes** | +++ (jawOpen=0.68 saat bicara, robust) | — | +3.7 MB file | **+54 ms/frame** @ 1280px per face, FP rate 0 | +30-50 MB | perlu crop+resize per face + state machine baru |
| **D. Pose Landmarker Lite** | +++ (body presence detection) | — | +5.8 MB file | ~20-40 ms/frame | +40-60 MB | model baru, integration kompleks |
| **E. YOLOv8n-face (via ultralytics)** | +++ | — | +5.9 MB .pt | +8-15 ms/frame | +minimal (wheel already there) | perlu pip install ultralytics, adapter rewrite |

**Rekomendasi prioritas:** B segera (biaya hampir nol, benefit besar). C/D/E opsional untuk quality tier.

### 10.2 Operator-Like Trajectory

| Opsi | Karakteristik | Latency | Smoothness Rating | CPU Add-on |
|---|---|---|---|---|
| **A. Turunkan deadzone 0.04/0.06→0.02/0.03** | Lebih responsif, sedikit lebih banyak micro-movement | ~0.4s↓ | Good | 0 |
| **B. Naikkan `kalman_measurement_noise` 0.02→0.05** | Less jitter, lebih "dreamy" smooth | ~0.6s | Better | 0 |
| **C. Naikkan `kalman_velocity_decay` 0.7→0.85** | Momentum bertahan lebih lama, look-ahead implicit | ~0.5s | Better | 0 |
| **D. Naikkan `trajectory_sample_sec` 0.5→0.3s** | Lebih banyak waypoints, smoother pans | - | Better | negligible |
| **E. Aktifkan `transition_style=ease`** | Pan eased 400ms over 8 steps (current default cut) | +400ms perceived | **Much better editorially** | 0 |
| **F. Naikkan `switch_transition_ms` 400→650** | Longer pan, lebih natural | +250ms | Better | 0 |
| **G. Perbaiki `PERSON_FREE_CORRECTED` offset bug** | Current correction creates cx-offset up to 0.3 dari keyframe actual position | - | Fixes jumps | logic fix |
| **H. Kalman predict forward saat track lost** | Extrapolate position during 0.5-2s blind | -1s latency | Better | small |

**Paling berdampak langsung (prioritas naik):** E → G → C + A, diikuti B dan H.

### 10.3 Speaker Scoring & Trigger Thresholds

Top concern: `active_score` ceiling ~0.30 dengan current setup. Ini membuat banyak jendela "ambig" atau terlalu rendah untuk trigger.

| Opsi | Dampak | Risiko |
|---|---|---|
| **Turunkan `speaker_activation_threshold` 0.28→0.22** | Lebih banyak window qualified → lebih banyak switches terdeteksi | False positive meningkat |
| **Naikkan `voice_presence_weight` atau reduce `face_quality_weight`** | Score lebih driven oleh audio/lip, bukan geometry | Trade-off kualitas |
| **Perbaiki TalkNet stack mismatch bug** | Fewer silent failures, more accurate disambiguation | Bugfix |
| **Naikkan `overlap_ambiguity_margin` 0→0.05** | Lebih agresif ambil keputusan kalau margin cukup | Kurang stabil di edge cases |

---

## 11. Ringkasan Masalah Inti

1. **Side-face drop-out masif di default conf 0.4**: 29% frame detectable, kiri jarang muncul (>20s gap max). Lower ke 0.3 atau ganti Full-Range model.
2. **Speaker activation ceiling ~0.30**: sistem sulit membedakan speaker aktif di scene crowded karena mouth-motion proxy + AV correlation lemah (AV correlation default 0.5 netral ketika samples <3).
3. **Deadzone 0.04/0.06 sangat lebar**: menahan kamera di posisi lama sampai target bergerak >23px (di 1280px). Untuk "operator-like" feel perlu turunkan.
4. **Default transition_style="cut"**: hard cut di setiap speaker switch, terasa janggal dibanding real operator yang menggunakan slow pan.
5. **TalkNet stack mismatch bug**: menyebabkan silence-fallback di banyak window crowded — potensi upgrade akurasi tapi belum stable.
6. **PERSON_FREE_CORRECTED artifact**: koreksi bounding-box kadang menghasilkan offset besar (sampai 0.3 dalam normal) dari keyframe yang seharusnya.

---

## 12. Next Steps (Menunggu Keputusan User)

Silakan pilih arah:
- **Paket A (Quick Win)**: conf 0.3 + Full-Range model + deadzone 0.02 + ease transition. Estimasi: +2-3ms/frame, +1MB model, significant improvement side-recall + smoothness.
- **Paket B (Quality Tier)**: +FaceLandmarker blendshapes + Kalman velocity_decay 0.85 + transition ease. Estimasi: +50ms/frame, +30-50 MB RSS.
- **Paket C (Full)**: +Pose landmark, +YOLO hybrid, +forward-predict missing frames, +TalkNet bugfix. Estimasi: +100ms/frame, +100+ MB RSS, complex integration.

Stop di sini menunggu diskusi.
