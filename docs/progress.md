# Progress

Phase 1: `docs/tasks.md` tasks 1–6 done. Phase 2: `docs/tasks-phase2.md`
tasks 7–12 done (order of work: 7, 8, 10, then 11, 12, 9); released v0.2.0.
A new session should read this file first, then `CLAUDE.md`.

## Status

| # | Task | Status |
|---|------|--------|
| 1 | Scaffold + domain model | done |
| 2 | Synthetic data + eval harness | done |
| 3 | StampRecognizer v1 | done |
| 4 | Offline video pipeline | done (synthetic-validated; real handheld clips not trackable) |
| 5 | Manual review UI | done |
| 6 | Shift admin + reports | done |
| 7 | Live capture | done (phase 2) |
| 8 | Operator GUI | done |
| 9 | Field data + tuning loop | done |
| 10 | Windows packaging | done (CI: build + clean-runner acceptance green) |
| 11 | Test suite hardening | done |
| 12 | Field test protocol (fa) | done |

## Environment notes

- Tesseract is a system binary: `apt-get install tesseract-ocr` (5.3.4 used).
- `pip install -e '.[dev]'`; tests: `python -m pytest`.
- Real samples: `tests/fixtures/images/` (3 video-player screenshots of A12 on
  kraft + 1 CCTV photo of A12 on a printed box), `tests/fixtures/videos/`
  (two phone videos, re-encoded to 640x352 @10 fps, no audio, ~2 MB total) and
  `tests/fixtures/frames/` (55 frames, 1 per second, hand-labeled: 28 with a
  visible A12, 27 without; `meta.background` = kraft / kraft_print / crate).
- Synthetic sets used for tuning/testing (not committed, regenerate):
  `behsard gen-synth --out /tmp/dev --n 300 --seed 100` (dev),
  `behsard gen-synth --out /tmp/test --n 500 --seed 200` (held-out test).
- Evaluate: `behsard eval --data <folder> --recognizer stamp --by background`.

## Task 1 — Scaffold + domain model

Plan:
- `pyproject.toml` (src layout, setuptools, pytest config), `config/behsard.yaml`,
  `behsard.config` loader, `behsard.cli` entry point.
- `core/models.py` dataclasses; `core/schema.sql`; `core/repository.py`
  (`Repository` protocol + `SqliteRepository`, all SQL in one place);
  `core/services.py` (`ShiftService`: open/close shift, assign
  worker↔stamp↔conveyor, copy assignments, `active_stamps(conveyor, ts)`).

Done: all of the above, 8 tests in `tests/test_core.py`.

## Task 2 — Synthetic data + eval harness

Plan:
- `eval/synth.py`: backgrounds (kraft, kraft with dark/yellow print, white
  with red print) + distractors (blue belt strip, carton seams); stamp text
  rendered with system bold sans fonts (PIL), rubber texture (speckle holes,
  uneven pressure), faint and partial variants, rotation (60% near
  0/90/180/270, 40% any), shear, multiply-blend navy/blue ink; camera effects
  (gain, colour cast, gradient light, gamma, blur, motion blur, noise, JPEG).
  Labels in `labels.json` with the active set (12–16 codes incl. one-char
  "confusers" such as A12/A17/B12) and meta (background, angle, faint, ...).
- `eval/harness.py`: `load_samples`, `evaluate(recognizer, samples)`,
  metrics + confusion + per-meta breakdown; `behsard gen-synth`, `behsard eval`.
- `recognition/base.py`: `Recognizer` protocol + `Result` (needed by eval).
- Real-image labels: `tests/fixtures/images/labels.json`.

Done: all of the above; tests in `tests/test_eval.py`.

Metric definitions (used for all numbers below):
- accuracy = stamped cartons auto-credited to the right stamp / stamped cartons
- rejection rate = cartons sent to manual review / all cartons
- error rate = wrongly auto-credited cartons / auto-accepted cartons
- top-1 = best candidate correct, ignoring the reject decision

## Task 3 — StampRecognizer v1

Plan: blue/ink mask → candidate regions → crop → rotation search → Tesseract →
fuzzy match to active stamps → confidence; tune on synthetic, check on real.

Done (`src/behsard/recognition/`):
- `ink.py`: ink map = pixel clearly darker **and** less yellow (Lab b*) than the
  local carton background (grey closing), OR saturated blue in HSV; long
  straight lines (seams, edges) removed. Candidates = collinear, similar-size,
  evenly spaced **triples** of character components (+ pairs / elongated
  singles as fallbacks), top `max_regions` (4).
- `stamp.py`: for each region, crop along the main axis (minAreaRect), try
  angle and angle+180 (and ±90 for squarish regions), binarise at ~40 px char
  height. Three evidence sources per variant, equal weights:
  Tesseract (psm 7, whitelist A-Z0-9, only on the 4 best variants) + fuzzy
  match, per-glyph template correlation (letter/digit by position), and
  whole-code template correlation (renders each active code). Per-stamp score
  = best over variants and images (+0.05 per extra agreeing image);
  confidence = 0.75·best + 0.75·margin; accept if ≥ `accept_threshold` (0.45)
  and margin ≥ `min_margin` (0.05).
- `match.py`: weighted Levenshtein with cheap OCR-confusion substitutions
  (0/O/D, 1/I/L/7, 2/Z, 5/S, 8/B, ...) and cheap deletion of thin glyphs
  ("1"/"I"), position coercion (letter + 2 digits), 3-char windows.
- `glyphs.py`: glyph and whole-code templates from system bold sans fonts.
- Registry names: `stamp` (default), `stamp-tesseract`, `stamp-glyphs`,
  plus weight ablations `stamp-w-*`.

Ideas not done yet (next steps for recognition):
- Learn templates from real stamp crops confirmed in manual review (the
  supervisor's corrections are stored as labels) — the real stamp font is the
  biggest unknown; this should lift accuracy a lot.
- Use more frames per carton (tracking gives 3); agreement bonus already exists.
- Restrict the search to a per-camera ROI (carton face) to cut clutter.
- Plastic crates with paper liner: out of scope for v1 (tagged `crate`).

## Task 4 — Offline video pipeline

Plan: per camera, track cartons by belt displacement + carton seams (not by
frames), pick best frames, pair L/R sightings into one CartonEvent, recognise
against the active stamps, write events + media; CLI with per-stamp summary.

Done:
- `tracking/tracker.py` `CartonTracker`:
  - belt shift per frame = phase correlation restricted to the columns that
    changed (so a partly visible carton is not swamped by static background);
    integrated into `offset`; conveyor coordinate `u = x - offset`.
  - carton edges = column peaks of |dI/dx| (40th percentile over the band, so
    stamps/prints don't count); tracked in `u`; **confirmed** only after ≥2
    consecutive-frame steps whose image motion equals the belt step (rejects
    static background and aliasing on periodic rollers/posts).
  - a confirmed edge crossing the counting line = boundary; consecutive
    boundaries with a plausible width (25%–160% of the view) = one carton.
  - frame buffer keyed by belt offset (≥2 px apart; while stopped only the
    sharpest is kept). Best frames = carton most centred, then sharpest;
    **cropped to the carton's own extent** (neighbouring cartons are in view
    and their stamps must not leak in). Full frames kept for review.
  - event time = moment the belt offset put the carton centre on the line
    (correct under stop-and-go).
  - `pair_sightings`: greedy time matching of L and R sightings within
    `pair_window_s`; unmatched sightings stay single (never double counted).
- `tracking/pipeline.py` `Pipeline.run(inputs, start)`: track → pair →
  `ShiftService.active_stamps` at event time → recognizer on all frames of
  both sides → `CartonEvent` (recognized / pending_review), media saved under
  `media/YYYYMMDD/conveyorN/` (paths stored relative to media dir),
  `RecognitionResult` for audit. No open shift → pending_review.
- `eval/synth_video.py` + `behsard gen-synth-video`: touching cartons,
  stop-and-go with ramps, motion blur on cartons, periodic static background,
  stamps on one side, mirrored right camera, `truth.json`.
- CLI: `behsard process-video --video V --camera ID [--video V2 --camera ID2]
  --start ISO [--conveyor N --side L]` prints the per-stamp summary.
- Tests: `tests/test_tracking.py`.

Results:
- Synthetic video pairs (seeds 0,1,2; 8 cartons each, stop-and-go): 24/24
  cartons counted, every event merged from both sides; one extra event
  (single spurious left-side sighting, seed 1). Recognition: 18/20 stamped
  cartons auto-credited, 2 to review, **0 wrong credits**; unstamped → review.
- Real sample videos (`IMG_5796`, `IMG_5797`): **0 cartons tracked.** These are
  handheld phone clips; the camera moves and pans, IMG_5797 looks along the
  conveyor in perspective, and kraft-to-kraft seams are weak/blurred. They do
  not match the planned fixed straight-on mounting, so they cannot validate
  the tracker; tried looser edge thresholds without success. **Next step:**
  record 1–2 minutes with the real mounted camera (fixed, manual exposure)
  and tune `TrackerParams` (`roi`, `edge_k`, `edge_rel`, `min_carton_frac`).
  The recognizer was evaluated on frames from these clips instead (Task 3).

## Task 5 — Manual review UI

Plan: FastAPI + HTMX, Persian RTL, queue of pending cartons with stamp crop +
full frame, keyboard-driven resolution against the active stamps of the
carton's conveyor and shift; every decision stored as a label.

Done:
- `review/service.py`: `ReviewService` (queue, `candidates(ev)` = active stamps
  of that conveyor at that time ordered by recognizer score, `resolve`),
  `reopen` (undo), `export_labels` → eval-format dataset (`behsard
  export-labels --out DIR`) using the exact carton crops the recognizer saw
  (`*_carton{i}.jpg`, now saved by the pipeline).
- `web/app.py` (`create_app`), `web/review_routes.py`, templates `base.html`,
  `review.html`, `_review_card.html`; `/media` serves saved frames;
  `htmx.min.js` 1.9.12 vendored in `web/static` (no CDN at runtime).
- Keyboard: `1`–`9` pick the n-th candidate, type a code (`A12`) + `Enter`,
  `0` = no stamp, `.` = not a carton, `Space` = skip, `Backspace`/`Esc` edit;
  uses `event.code` so it works with the Persian keyboard layout; Persian
  digits typed are normalised. After each decision the next card is swapped
  in with an undo button.
- Jalali dates and Persian digits via `web/fa.py` (`jdatetime`).
- `behsard serve` starts the UI (config `review.host/port`).
- Verified in headless Chromium on a demo DB built from a synthetic video
  (screenshot: `docs/review-ui.png`); tests in `tests/test_review.py`.

## Task 6 — Shift admin + reports

Plan: pages to open/close a shift and assign worker/stamp/conveyor quickly;
reports per worker/shift/day/conveyor with Jalali dates and Excel export.

Done:
- `/shifts`: open a shift (name preset صبح/عصر/شب, optional copy of a previous
  shift's assignments), list, close. `/shifts/{id}`: one-line keyboard form
  (worker with autocomplete — new names create the worker —, stamp code,
  conveyor; Enter adds; focus returns to the worker field; conveyor kept),
  assignments grouped per conveyor with coefficient, delete, copy-from-shift.
  Errors in Persian (duplicate stamp/worker, bad code, closed shift).
- `reports/counts.py`: `build_report(repo, start, end)` over credited cartons
  (recognized + resolved), groupings worker / shift / day / conveyor / detail,
  `adjusted` = count × conveyor coefficient, pending-review count shown as a
  warning (not yet counted).
- `reports/excel.py`: RTL workbook with sheets per grouping, per-carton detail
  and an info sheet; Jalali dates.
- `/reports` with Jalali date inputs (Persian or ASCII digits), presets
  (today, yesterday, 7/30 days), grouping select, Excel download.
- Verified in headless Chromium (screenshots `docs/shift-ui.png`,
  `docs/reports-ui.png`); tests in `tests/test_reports_admin.py`.

## What is left / next steps

1. **Task 7 (live capture)** — skipped as instructed: RTSP readers with
   reconnect, on-disk frame queue, worker feeding `Pipeline`.
2. **Tune tracking on real mounted-camera footage** (see Task 4 results).
3. **Recognition:** learn templates from supervisor-confirmed crops
   (`behsard export-labels`), per-camera ROI, then re-run `behsard eval`.
4. Plastic crates with paper liner (out of v1 scope).
5. Login/roles for the web UI if more than one supervisor uses it.

## Task 7 — Live capture service (phase 2)

Plan: reader thread per camera (OpenCV/FFmpeg, RTSP over TCP) with reconnect
and health; worker thread per camera running the tracker; online L/R merge;
single recognition thread persisting each carton immediately; optional
ffmpeg stream-copy recording with a disk guard.

Done (`src/behsard/live/`):
- `reader.py` `CameraReader`: RTSP or video file (simulated camera / replay,
  paced in real time, optional `speed` and `loop`); exponential backoff
  0.5→4 s (a returning camera is picked up in ≤ ~5 s); throttles to
  `process_fps` by grabbing and dropping extra frames; health (state, fps in/out,
  last frame age, reconnects, resolution). `redact()` hides passwords.
- `worker.py` `CameraWorker`: queue of 2 (newest wins, drops counted), runs
  `CartonTracker`, keeps the latest frame + overlay state, renders the
  annotated live JPEG (ROI, counting line, edges, last stamp + confidence).
- `service.py` `LiveService`: starts cameras from config, pairs L/R sightings
  online (held up to `pair_window_s` + 0.5 s, then released single), one
  recognition thread → `Pipeline.process_carton` (DB row + media written at
  once), recent-events ring buffer with latency, session counters, test mode
  (`mode="test"` events vs a stamp list), replay cameras (`mode="replay"`).
  `stop()` flushes held sightings and drains the recognition queue.
- `recorder.py`: ffmpeg `-c copy` segment recording (5 min files), stops
  when free disk < `live.min_free_gb`.
- Tracker frame buffer now stores **JPEG-encoded** frames (≤48, full
  resolution by default): raw 3200×1800 frames are 17 MB each.
- `SqliteRepository` is now guarded by an `RLock` (web + live threads).
- `carton_event.mode` column (prod/test/replay, auto-migrated): reports,
  review queue and status counters only use `prod`.
- Recognizer stops early once confident (≥0.8); pipeline interleaves L/R
  frames so the stamped side is read first.
- Config gains `live`, `test_mode`, more `tracking` keys, per-camera `url`
  or `host/user/password/channel`, `roi`, `record`; `save_config()`;
  relative paths resolve against the data home (folder above `config/`).
- `runtime.py`: finds bundled `tools/tesseract` and `tools/ffmpeg` (Windows).
- Tests: `tests/test_live.py` (reconnect, throttling, 2-camera end-to-end,
  test mode isolation, disk guard, config round-trip).

Measured here (4-core container, 2 simulated cameras 3200×1800 H.264 @10 fps,
5 min): RSS plateaus at 1.1–1.2 GB after warm-up (no upward trend), CPU ≈ 35 %
of the machine, 10 fps processed per camera, tracking ≈ 20 ms/frame, 53
cartons. Synthetic live run: 8/8 cartons, all L+R merged, 0 wrong credits;
latency from carton centre on the line to stored event 1–4.7 s at 2× speed.
The 2-hour / i5 acceptance run is part of Task 11's soak test.

## Task 8 — Operator GUI

Plan: extend the FastAPI/HTMX app into the operator console: dashboard with
live MJPEG + overlays + counters + health, camera wizard (connect, snapshot,
quality checks, ROI drawing, motion blur), test mode, replay; launcher that
opens the browser; Playwright smoke test.

Done:
- `/` dashboard: MJPEG per camera (`/live/{id}.mjpg`, 4 fps, 960 px) with ROI,
  counting line, carton edges (green = confirmed), last stamp + confidence;
  HTMX panel every 2 s: open-shift counters per stamp/worker/conveyor, pending
  count, camera health table, last cartons with latency. Nav badge shows
  pending reviews on every page.
- `/cameras` wizard: add/edit (Hikvision IP+user+password+channel 101/102, or
  any RTSP URL / video file as a simulated camera), test connection →
  snapshot + checks (sharpness, brightness, stamp letter height with Persian
  pass/fail hints), ROI drawn with the mouse on the snapshot + belt direction,
  motion-blur check from frames seen while moving, per-camera recording
  toggle, delete. Saved to the YAML config; camera restarts with new settings.
  Password is never sent back to the browser or logged.
- `/test`: test stamp list + on/off; cartons recognised against the list
  (`mode=test`), keyboard confirm/correct card (Enter on empty input = accept
  the system's guess), live accuracy table (accuracy / rejection / error, per
  stamp, unstamped).
- `/replay`: upload or pick a video, conveyor/side/speed → runs as a replay
  camera through the same live pipeline and dashboard (`mode=replay`).
- `/health`, `/api/status`, `/api/events` (JSON for launcher, CI and tests).
- `behsard.launcher` (`behsard-app`): data home, default config on first run,
  rotating log `data/logs/behsard.log`, server + browser; reuses a running
  instance. `behsard serve --open`.
- Keyboard JS moved to `web/static/review.js` (shared by review and test).
- Tests: `tests/e2e/test_smoke.py` (Playwright, Python): every page, add a
  simulated camera, test connection, draw ROI with the mouse, open shift and
  assign, live counts increase, resolve a review item by keyboard, Excel
  download. `scripts/screenshots.py` regenerates `docs/screenshots/`.

## Task 10 — Windows packaging + one-click run

Plan: PyInstaller one-folder build with bundled Tesseract + ffmpeg, portable
zip; GitHub Actions build → acceptance on a clean runner → release on tags;
first run creates data/config offline; README.fa.md.

Done:
- `packaging/behsard.spec`, `packaging/app_entry.py` → `Behsard.exe`
  (console window = log; closing it stops the app), `packaging/start.bat`,
  `packaging/build_windows.ps1` (Chocolatey Tesseract + ffmpeg copied to
  `tools/`, only `eng`/`osd` traineddata, zip `Behsard-windows-x64-<ver>.zip`).
- `runtime.py` finds `tools/tesseract` (sets `TESSDATA_PREFIX`) and
  `tools/ffmpeg`; glyph templates also use Windows fonts (Arial/Verdana/Tahoma
  Bold).
- `.github/workflows/windows.yml`: `build` (windows-latest) → `acceptance`
  (fresh runner: unzip, start `Behsard.exe`, wait `/health`, check first-run
  config, Playwright smoke test against it via `BEHSARD_URL`,
  `scripts/replay_check.py` replays a synthetic video and checks counts) →
  `release` (only on `v*` tags, `softprops/action-gh-release`).
- First run (`behsard.launcher.ensure_home`) creates `config/behsard.yaml`
  from the packaged default and `data/{media,logs,recordings,replays,exports}`
  next to the exe. Works offline (no runtime downloads).
- `README.fa.md` (Persian install/run/pages/troubleshooting, screenshots in
  `docs/screenshots/`).
- First CI run: **build OK, packaged app started on a clean runner and
  `/health` = OK**; the acceptance step then failed in the *test tooling*
  (synthetic generator had no Linux fonts on Windows → fixed: Hershey
  fallback renders 8-bit, Windows fonts added).

## Task 11 — Test suite hardening

Done:
- `behsard.sim.netcam`: `HttpCamera` (ffmpeg serves a looped video as
  H.264/MPEG-TS over HTTP, `drop(seconds)` = outage), `MediaMtx` +
  `RtspCamera` / `RtspConveyor` (two frame-synchronised side cameras from one
  ffmpeg publisher). Downloading/running MediaMTX was not allowed in this
  sandbox, so RTSP tests skip locally and run in CI (`tests.yml` installs
  MediaMTX). OpenCV's bundled FFmpeg cannot read MJPEG-over-HTTP, hence TS.
- `tests/test_netcam.py`: HTTP camera dropped for 20 s recovers in **6.7 s**
  (< 10 s; reader backoff cap now 3 s); live pipeline over the network path;
  RTSP 2-camera end-to-end + 20 s publisher kill (CI).
- `tests/test_end_to_end.py`: offline 2-camera synthetic conveyor — one event
  per carton, 0 wrong auto credits, and after resolving the review queue the
  per-stamp report equals the ground truth exactly; live paced 2-camera run —
  exact carton count, 0 double counts, 0 wrong credits, latency < 5 s.
- `tests/test_regression.py`: real fixtures — screenshots 100 %; frames
  accuracy ≥ 0.42, top-1 ≥ 0.70, error 0, unstamped false accepts 0.
- `scripts/soak.py` + `tests/test_soak.py` (`BEHSARD_SOAK_MINUTES`): 2 cameras
  3200×1800, memory growth < 10 %, CPU < 70 %, stored ≥ 90 % of shown cartons;
  nightly 120 min job in `tests.yml`.
- `.github/workflows/tests.yml`: Ubuntu, Tesseract + ffmpeg + MediaMTX +
  Playwright, full suite on every push; nightly soak.
- `docs/testing.md`: how to run everything locally.
- Speed: Tesseract is skipped on variants whose glyph score < 0.6
  (`tess_min_glyph`): same accuracy on real frames and synthetic dev, ~20 %
  faster (0.85 → 0.68 s per real frame).

## Task 12 — Field test protocol

Done: `docs/field-test.fa.md` (Persian): equipment list, mounting (45 cm,
straight-on, both cameras facing each other, light at 30–45°), laptop
static IP 192.168.1.100 and camera IPs, camera web settings (Day mode,
manual exposure 1/1000, WDR/anti-flicker/smart light/OSD off, H.264 CBR max
bitrate, 10–12 fps, I-frame 10), setup-wizard checks with pass criteria,
15-minute test-mode session with a mix of hard cases and the confirm/correct
keys, 2-minute raw recording per camera, what to zip and send (password
removed from config), troubleshooting table. Bundled into the Windows zip.

## Task 9 — Field data collection + tuning loop

Done:
- Every carton event already stores full-res best frames of both sides
  (`*_frame{i}.jpg`), the carton crops the recognizer saw (`*_carton{i}.jpg`),
  the stamp crop, recognizer candidates + scores (`meta`), and the final
  decision (status + `manual_review`). Test-mode labels keep their test stamp
  list as the `active` set.
- `review/field_export.py` + **«خروجی داده‌های میدانی»** button (`/advanced`):
  zip with `labeled/` (eval format, loadable by `behsard eval`),
  `events.jsonl` (all events, scores, decisions), `config.yaml` (passwords
  masked), `summary.json`; also kept in `data/exports/`.
- `eval/tuning.py` + `behsard rebuild-templates --data labeled/`: deterministic
  train/test split, learns whole-code and per-glyph templates from the best
  matching reading of each confirmed crop, prints before/after table on the
  held-out half, saves `data/templates/learned.npz` (learned from all
  samples). The recognizer loads it at start (`recognition.templates_path`).
- `/advanced`: recognizer and tracker thresholds editable with clamped ranges,
  "restore defaults", camera restart on save; shows loaded template count.
- Tests: `tests/test_field.py`.

Tuning result on the real frames (`tests/fixtures/frames`, split 29/26):

| metric | before | after |
|---|---|---|
| accuracy | 35.7 % | 78.6 % |
| rejection | 80.8 % | 57.7 % |
| error | 0 % | 0 % |
| top-1 | 78.6 % | 85.7 % |

Caveat: all real fixtures show the single stamp A12 and come from two clips,
so neighbouring seconds of one carton can fall in both halves; real gains
must be measured on field data with many stamps (exactly what the export +
rebuild loop is for). The learned file is **not** shipped by default.

## CI fixes found on GitHub runners (after tasks 7–12)

- **Python 3.12 bug:** `CameraReader`/`CameraWorker` (Thread subclasses) kept
  their stop flag in `self._stop`, which shadows `Thread._stop()` on Python
  < 3.13 → every camera thread crashed. Renamed `_stop_event`. (Dev box runs
  3.13, Windows build used 3.12.) CI and the Windows build now use 3.13.
- **Windows acceptance:** the runner ends processes started by a step when
  the step finishes → app start, smoke test and replay check in one step.
- **Tracker robustness** (found because the runner's font set produced
  different synthetic videos): (1) an edge confirmed only after it passed the
  counting line now counts (first carton entering while motion was being
  picked up was missed); (2) "moves with the belt" steps need ≥ 3 px belt
  travel, so static background edges cannot qualify while the belt slows
  down (gave a spurious carton after the last one). Now exact on 10 synthetic
  camera streams (5 video pairs × 3 font sets): every carton, no extras,
  times within 0.1 s.
- Tests pinned to ubuntu-24.04 (Tesseract 5.3.4, the version the regression
  thresholds were measured with; ubuntu-latest ships 5.5).

## Phase 2 final state (release v0.2.0)

CI (GitHub Actions, branch `claude/brave-galileo-0f4ujf`):
- `tests` (ubuntu-24.04): full suite green — unit, regression thresholds,
  end-to-end, HTTP + **RTSP/MediaMTX** camera tests (incl. 20 s drop), browser
  smoke test.
- `windows-build`: PyInstaller zip built; on a **clean Windows runner** the
  packaged `Behsard.exe` starts, creates config/data, `/health` OK, Playwright
  smoke test passes against it, replay check 8/8 cartons, 0 wrong credits.
- Release **v0.2.0 published**: https://github.com/ItsAliBhr/Behsard/releases/tag/v0.2.0
  (`Behsard-windows-x64-v0.2.0.zip`, 171 MB, commit bfec384). The session's git
  proxy cannot push tags, so the tag was created by the workflow: Actions →
  windows-build → Run workflow with `release_tag` (e.g. `v0.2.1`) builds,
  runs the clean-runner acceptance, then tags that commit and publishes.
  Pushing a `v*` tag from a normal git client works too.

Final numbers:
| Check | Result |
|---|---|
| Real screenshots (4) | 100 % correct, 0 % error |
| Real video frames (55) | 42.9 % auto-correct, 0 % error, top-1 71.4 % (0.68 s/frame) |
| Real frames after `rebuild-templates` (held-out half) | 78.6 % auto-correct, 0 % error (single stamp A12 — see caveat) |
| Synthetic test (500) | 58 % auto-correct, 0.4 % error |
| Synthetic conveyor streams (10 camera streams) | every carton counted, no extras, times ± 0.1 s |
| Live 2-camera synthetic | exact carton count, 0 double counts, 0 wrong credits, latency < 5 s |
| Camera outage 20 s | recovered in 6.7 s (< 10 s) |
| 2 cameras 3200×1800 @10 fps (4-core container) | CPU ≈ 35–38 % of machine; RSS ~1.1–1.25 GB, +5 % over 4 min after warm-up (2 h soak runs nightly in CI) |

Known limitations:
- **No real fixed-camera footage yet**: tracking is validated on synthetic
  video and simulated cameras only; the handheld sample clips cannot be
  tracked. First field step: record 2 min per mounted camera
  (`docs/field-test.fa.md`) and tune `/advanced`.
- Recognition on real footage is limited by the low-resolution phone clips and
  the unknown real stamp font; the template loop needs field labels with
  many different stamps.
- Memory ~1.2 GB for 2 full-res cameras; the 2 h < 10 % growth criterion is
  checked by the nightly soak job, not yet observed here.
- Plastic crates with paper liner are out of scope (low accuracy).
- No login/roles in the web UI; the app listens on 127.0.0.1 only by default.
- MediaMTX could not be run in the dev sandbox; RTSP tests run in CI only.

## First real fixed-camera test (user video, Hikvision 3200×1800, 2026-11-07)

User's replay of a fixed-camera clip (one box pushed by hand across a room
floor, box in the lower half of the frame, sofa/wall/laptop around it) showed
**nothing**. Findings and fixes (v0.2.1):
- **Tracking:** replay had no watch region, so the static background (upper
  half) dominated the motion estimate → 0 cartons. Replay now has a setup step
  that shows 4 frames of the video to draw the ROI on (shared `static/roi.js`
  with the camera wizard); the replay page shows the result and, when nothing
  was tracked, Persian hints (fixed camera, ROI on the carton strip,
  horizontal motion, carton ≥ ¼ of the ROI). With the ROI the clip gives 3
  carton events for its 3 passes (before: 0).
- **Recognition:** the stamp `A12` is readable (≈58 px letters) but the "1"
  prints very faintly and splits into dots, so A and 2 were never grouped and
  the stamp was not even a candidate. Added *gapped pairs* (first + last
  character, middle one missing) and `max_regions` 4 → 8. Real frames: accuracy
  43 % → **50 %**, top-1 71 % → **82 %**, error 0 %; synthetic unchanged.
  On the user's clip the best guess is now `A12` for all 3 cartons, but with
  low confidence (11–26 %) → confirmation, not auto-credit. Reading weak
  prints is fragile (JPEG re-compression flips results); remedy on site: a
  well-inked stamp and the camera closer (45 cm) so letters are ~2× larger.
- A blue-hue ranking cue helped this clip but hurt the phone frames (blue
  belt in view): kept as opt-in `recognition.blue_boost` (default off).
- Recognizer time budget 2.5 s per carton; live latency is now measured from
  the carton's trailing edge leaving the counting line (was: centre, which
  wrongly included belt stops).
- Regression thresholds raised: frames accuracy ≥ 0.48, top-1 ≥ 0.80.

## Counting by stamps becomes the default (v0.2.2, 2026-11-11)

The user reported "no output whatever I test". Reproduced through the real
UI (Playwright, original files, default settings): **all three real videos
gave 0 events** — the two handheld phone clips and the fixed Hikvision clip.
The seam tracker (cartons first, then stamps) has never produced output on
real footage, while frame-by-frame stamp reading worked on all of it.

Change: new default `tracking.mode: stamps` (`tracking/spotter.py`,
`StampSpotter`): every 0.25 s the recognizer returns all stamp candidates in
the watch region (`StampRecognizer.spot`, per-region decisions); candidates
are followed across reads (same code within 0.4 of the view, or any code
within 0.12; duplicates of one stamp in one read merged; a stamp hidden ≤ 8 s
in the same place is the same) and each track is counted once: recognized as
soon as it has 2 confident reads or one ≥ 0.6 (emitted immediately), sent to
review when it ends with one borderline read or ≥ 4 weak reads agreeing
(≥ 80 % of votes, mean ≥ 0.3), dropped otherwise. An unchanged view (stopped
belt) is not re-read. No L/R pairing is needed (a stamp is on one side).
`seams` mode is kept and selectable on `/advanced`.
- Replay: lossless (reader waits for the worker), on the video's clock, as
  fast as the PC allows; the setup page asks for **the stamps in the video**
  (required unless a shift/test mode supplies them); such events are stored as
  `test` so they can be confirmed on the test page. Result panel on `/replay`.
- Dashboard: live view draws each stamp candidate (green = confident) and
  warns when no stamp list is active (no shift, test mode off).
- Results through the UI (stamp list A12 B07 C15, full frame, no ROI):
  | Video | before | now | truth |
  |---|---|---|---|
  | IMG_5796 (phone, handheld) | 0 | 6 × A12, 0 wrong | 6 stamped cartons |
  | IMG_5797 (phone, handheld, panning) | 0 | 6 × A12, 0 wrong | ~5–6 stamped cartons/crates in view (camera pans, exact count unclear) |
  | Fixed Hikvision clip (one box moved by hand) | 0 | 4 × A12, 0 wrong | 3 appearances (4th: box moved while a hand covered the stamp) |
  With the 12-code list incl. look-alikes (A17, B12, K12, R12) IMG_5796 still
  gives only A12 (test `test_real_phone_video_gives_stamp_events`).
- Limits: cartons without a readable stamp give no event in this mode;
  handheld clips can be ±1–2 (camera motion splits/merges tracks); reading
  costs ~0.4–0.6 s per changed frame, so live cameras read as often as the
  CPU allows (frames in between are skipped).
- Tests: `tests/test_spotter.py` (scripted tracks, synthetic two cameras,
  real phone video); seam-mode tests set `mode="seams"` explicitly.
- Offline CLI `process-video` still uses the seam tracker.
- Load in stamps mode (2 simulated cameras 3200×1800, 3 min, 4-core
  container): CPU ≈ 51 % of the machine (seams mode: ≈ 38 %), RSS ≈ 0.8 GB.
- Released as **v0.2.2** (CI green: tests on Ubuntu, Windows build +
  clean-runner acceptance).

## Workshop field test feedback (v0.2.3, 2026-11-20)

User report from the real site: (1) live video extremely slow and nothing
detected, (2) UI weak/confusing, (3) some stamps have a single digit.
Footage: release `field-data-1` (3 videos: 161004 1280×720 wide view,
162246 3200×1800 near a conveyor curve with a blue belt, 172015 3200×1800
table test). Stamps seen: A24 (blue ink on white "Red Apple" cartons).

Findings and changes:
- **No detection**: the general ink map (darker + less yellow) marks red/black
  print, people and machinery on white cartons, so the stamp never ranked
  into the read slots. New strict blue-ink candidates (`blue_ink_map`, HSV
  hue 95–135, S ≥ 60) ranked two ways: by isolation (a stamp sits alone on
  the carton face; belt mesh and clothing are surrounded by more blue) and by
  plain ink score, `blue_regions: 6` each. Strict shape rules on this mask
  only: drop hairlines, pair a merged two-letter blob ("A2"+"4") with its
  neighbour by stroke height. `recognize()` tries the general path first and
  adds the blue path only when undecided (kept fixture numbers unchanged);
  `spot()` (live, stamps mode) uses both, per region.
- **Slow live video**: the preview drew the *last processed* frame, so it
  updated only once per read (~1 s). It now draws the newest camera frame
  with the latest marks. Replay now plays like a live camera by default
  ("every frame" is an option on the setup page). `spot()` runs Tesseract
  on the 2 best lines (was 4): 0.43 s vs 0.71 s per 3200×1800 frame here,
  same results; Tesseract (a process per call) is half the read time.
- **Single-digit stamps**: codes `A5` accepted (`^[A-Z][0-9]{1,2}$`); glyph
  reader also segments 2 glyphs when a short code is active; fuzzy match
  uses 2-windows with a stronger penalty (A1 vs A15). Synthetic check (80
  imgs, half short codes): short 14/30 auto-accepted, 1 error; 3-char 19/39,
  1 error. Assumption: the stamp shows `A5` (not `A05`); asked the user.
- Hard frames (7 stills, A24): 0/7 → 4/7 read, 0 wrong.
- Through the UI (replay, realtime pace, stamp list A24 A21 A14 B24 A12 C15,
  full frame): 162246 → 1 carton (A24); 172015 → 5 (4 A24 + 1 review A24);
  161004 → 5 (4 A24 + 1 review A24). Before: 0 everywhere. 0 wrong codes.
  True carton counts per video not yet known (asked the user).
- Regression fixtures unchanged: frames 0.50 / top-1 0.82, images 4/4.
- Open: UI confusion (waiting for the user's specifics), true counts.

## Workshop export conveyor1 (v0.2.5, 2026-12-03)

User feedback on v0.2.4: "not bad", needs faster recognition, better UI.
Export `conveyor1.zip` (main branch): 15 saved cartons, active list
A12 A24 B2, only A24 really used. 12 crops are A24; 3 (#10, #13, #14) are
rollers / blue crate mesh. Single frames also showed the camera date
overlay (top-left) reading weakly as B2 (a two-character code is an easy
match for clutter).
- `background_texture()`: median gradient of the surface around the ink at
  a fixed character height: carton faces 4-10, rollers/mesh 30-100.
  `texture_factor` scales scores (1.0 up to 16, 0.3 from 46).
  Phone-frame regression set 0.50 -> 0.5357 accuracy (threshold now 0.51).
- `tracking.osd_mask`: camera text zones (top-left date, bottom-right name)
  painted over before reading in stamps mode.
- `spot()`: glyph reading first; Tesseract only for regions with
  confidence >= 0.2 (~1 call per frame): 0.46 -> 0.39 s per frame on the
  export + field stills, and 19/22 vs 16/22 stills read, 0 wrong.
- Reader tries hardware video decoding (`live.hw_decode`), falls back.
- Dashboard: live view beside a panel (tiles, counts since start incl.
  test/replay, shift table, recent cartons, camera status); the
  "no stamp list" warning only for cameras that really have none; unsure
  cartons show "A24 ؟".
- Replay 172015 with A24 A12 B2: 8 cartons, 7 auto A24 + 1 review (A24),
  0 wrong (v0.2.3 gave 5 with another list); true count still unknown.

## Phase 3 — real line video data.2 (v0.3.0, 2026-12-05)

Plan: `docs/tasks-phase3.md`. Footage `field-data-2/data.2.mp4` (no labels
from the user; analysed by eye): 3200x1800, 166 s, curve of the line;
stamps A24, blue, thin font, written **vertically**, often under the red
"Red Apple" print. Truth used: every stamped carton is A24; list given to
the app A24 A12 B2.
- Detection (task 13): Lab-based blue ink (pixel b* <= -12, blob median
  b* <= -18), crops binarised from continuous blueness, `carton_map`
  ranking (light/unsaturated/smooth surroundings), weak blue candidates
  not read, live reads skip the general ink map when blue is convincing.
- Eval (task 14): `scripts/video_eval.py` (offline stamps-mode run).
  data.2: 5 events, all distinct A24 cartons, 0 wrong (before: same 5 but
  the second-half ones weaker); misses = stamps under the red "e" or cut
  by the carton edge (est. 12-15 stamped cartons in view). Video 172015:
  8 events, 0 wrong (unchanged).
- Speed (task 15): `live/readpool.py` process pool (cores - 1), spotter
  applies results in order (`_pending`), `live.read_workers`. data.2 at 4
  reads/s: 275 s -> 70 s on 4 cores; single frame 0.37 -> 0.22 s.
  Hardware video decoding tried first (`live.hw_decode`).
- UI (task 17): grouped navigation with icons, setup checklist on the
  dashboard, shift page grid, camera setup without seams-only controls.
- Tried and dropped: learning glyph templates from data.2 crops via
  `tuning.learn` (only 2 usable samples: whole-code match picks too few).
- Next: stamps under red print need masked glyph matching or a small
  learned classifier trained on review-confirmed crops.

## Stamp reading v4 (v0.4.0, 2026-12-15)

New line videos at the final camera position (`feild-data2`) + app export
`conveyor1.rar`. Full analysis, design and results: `docs/redesign-v4.md`.
- `recognition/neural/`: fast pre-scan (blueness at 1/4 size, word blobs,
  deskewed full-resolution crops), StampNet (small CTC network, ONNX, run
  with OpenCV DNN: no new dependency), exact CTC likelihood per active code.
- Training: `tools/train_stampnet.py` (PyTorch on the dev machine only) on
  synthetic crops (`eval/synth_crops.py`); model `recognition/models/stampnet.onnx`.
- Benchmark: `scripts/bench_line.py` + `docs/fielddata/line_truth.json`:
  v0.3 18/26 counted, 8 missed, 230 ms/read -> v4 26/26 (all auto), 0 missed,
  ~25 ms/read. Kraft cartons (navy ink) handled by relative blueness.
- Config: `recognition.engine` (stampnet | stamp), `net_accept` 0.85,
  `net_background` off, `tracking.spot_interval_s` 0.1, burst 0.05,
  `spot_solid_conf` 0.97. Classic engine kept as fallback.

## Decisions
- **Neural reader runs in OpenCV DNN, trained elsewhere**: the PC needs no
  PyTorch; the 1.4 MB ONNX model ships with the app.
- **No temporal background model by default**: it erased stamps over roller
  highlights; the network rejects static blue clutter itself.
- **Parallel reads in processes, not threads**: the read is Python-heavy
  (GIL); one pool shared by all cameras, results applied in order.
- **Blue-ink path is a fallback in `recognize()`** but always on in `spot()`:
  keeps the tuned kraft results while reading white cartons live.
- **Replay defaults to live pacing**: what the user sees matches a real camera.

- **Timestamps** are naive local site time stored as ISO strings. Single site,
  single time zone; avoids tz bookkeeping. Jalali conversion only in the UI.
- **Shift is global** (not per conveyor). Assignments carry the conveyor.
  A stamp and a worker may appear at most once per shift (DB unique keys).
  Moving a worker mid-shift = delete assignment and re-add.
- **Stamp code** is the generic worker token (`stamp.code`); a future printed
  label would reuse the same table, so counting/reports don't change.
- **CartonEvent.status** ∈ recognized / pending_review / resolved / no_stamp /
  not_carton. Only recognized and resolved are credited to workers.
- **Conveyors and cameras** are defined in YAML and synced into the DB
  (`behsard init-db`); workers, stamps and shifts live only in the DB.
- Camera credentials are not stored in config; they come from env vars.
- The originally committed `tests/fixtures/videos/IMG_5796.MOV` was a 2-byte
  placeholder; the user later uploaded the real videos, which replaced it as
  downscaled `.mp4` copies.

- Negative (unstamped) samples are labeled `stamp: null`; 10% of synthetic data.
- Synthetic stamps are never drawn over the blue belt strip (a stamp is on
  the carton), but the belt is always a distractor for the blue mask.

- **Ink detection is relative, not just HSV-blue.** In the real phone footage
  the navy ink measures as neutral dark grey (HSV S≈30–55) on kraft, and the
  CCTV box has a navy *printed* graphic, so a strict blue mask both misses
  stamps and catches print. The conveyor belt is also blue. Relative
  darkness+blueness w.r.t. the local background, plus HSV blue, plus
  size/shape filtering and the closed-set reader, handles all of these.
- **Tesseract is not enough on its own** (it drops the thin "1": `A2`, `AIZ`),
  so two cheap closed-set template scorers were added; Tesseract stays as one
  of three evidence sources, limited to 4 calls per image for speed.
- `OMP_THREAD_LIMIT=1` for Tesseract (otherwise parallel workers thrash).
- Accept threshold 0.45 chosen from sweeps: keeps error ≤ 3% on synthetic dev
  and 0% on real frames. Wrong credits are worse than manual reviews.
- **Default counting = stamp tracks, not carton seams** (2026-11-11): real
  footage showed seams are not reliably visible but stamps are; the goal is
  cartons per worker, and only stamped cartons can be credited anyway.
- **Counting by seams in conveyor coordinates** (now the optional `seams` mode), not by photo-eye or frame
  counting: cartons touch and stop, so only travelled distance + seam
  crossings are reliable. Carton width limits assume one carton is 25–160% of
  the view (40–50 cm carton in a ~1 m field of view at 45 cm).
- **Review candidates are restricted** to stamps active on the carton's
  conveyor at its time (closed set); a stamp not assigned there cannot be
  chosen — the supervisor fixes the shift assignment first, or marks no stamp.
- No login in the pilot: the reviewer is recorded as "supervisor".
- Async route handlers share the single SQLite connection on the event loop
  thread (single supervisor, small queries) — no extra locking needed.
- **Live timestamps are wall-clock** at frame read time (also for simulated
  and replayed files), so pairing and latency work the same everywhere.
- **Buffered frames are JPEG (q92)**: memory bound with full-res crops kept.
- **One recognition thread**: cartons arrive every 1.5–3 s per conveyor and
  recognition stops early when confident; Tesseract runs single-threaded.
- **Recording = ffmpeg stream copy** (no re-encode, negligible CPU); only for
  RTSP cameras.
- **Test-mode/replay events are stored with `mode`** instead of in a separate
  DB, so the same review/label tools work, but production numbers stay clean.
- Camera passwords are stored in the local config file (data folder on the
  site laptop, not the repo) and never logged (`redact`).
- **Learned templates are added to, not replacing, the font templates**, so
  stamps never seen in the field still work; they are only used after
  `rebuild-templates` writes the file (opt-in per site).
- **Tuning gain is always reported on a held-out half** of the labeled data.
- **Portable one-folder zip, not an installer**: unzip and double-click;
  data lives next to the exe (backup = copy `config/` and `data/`).
- **Console window kept** for the exe: visible log, obvious way to stop.
- **Network-camera simulator = ffmpeg** (HTTP/MPEG-TS locally, RTSP via
  MediaMTX in CI); the same synthetic video drives files, HTTP and RTSP.
- **"Exact counts" are asserted after review**: the recognizer may send a
  carton to review (never a wrong credit); the supervisor's decision makes
  the final report exact. Live tests assert exact carton counts, 0 double
  counts and 0 wrong credits.
- **Live view = MJPEG** (plain `<img>`, no JS client) at 4 fps / 960 px.
- **Simulated camera = a video file path in the camera URL** (paced in real
  time, looped); same code path as RTSP.
- Unpaired sightings wait `pair_window_s` + 3 s (wall clock) for the other
  camera before being stored alone, so a lagging camera under CPU load does
  not split one carton into two events.
- Browser tests use Python Playwright so the same test runs on the Windows CI
  runner against the packaged app (`BEHSARD_URL`).
- **Work day = shift start date**, so a night shift crossing midnight is
  reported on one day; cartons without a shift use their own date.
- Reports count only credited cartons (recognized + resolved); pending ones
  are shown as a warning so incomplete numbers are visible.
- Per-conveyor coefficient is applied as a separate "adjusted" column; raw
  counts are never altered.
- Default processing at 10 fps (all frames of 10 fps video); the edge
  confirmation needs small frame-to-frame motion.
- The real-frame test active set deliberately contains one-character
  confusers of A12 (A17, B12, K12, R12, H11, M21) to be pessimistic.

## Recognition accuracy

Metrics as defined in Task 2. `stamp` recognizer, accept_threshold 0.45.

| Dataset | n (stamped/none) | accuracy | rejection | error | top-1 | time/img |
|---|---|---|---|---|---|---|
| Real screenshots `fixtures/images` | 4 (4/0) | 100% | 0% | 0% | 100% | 1.5 s (1600 px) |
| Real video frames `fixtures/frames` | 55 (28/27) | 42.9% | 78.2% | 0% | 71.4% | 0.74 s |
| Synthetic test (seed 200) | 500 (450/50) | 58.0% | 47.6% | 0.4% | 72.0% | 0.82 s |

Synthetic test by background: kraft 73.8% acc, kraft_print 49.0%, white_red
49.6%; partial stamps 26.2%. Real frames by background: kraft 83% (5/6),
kraft_print 35% (6/17), crate 20% (1/5; out of scope).
No unstamped carton was ever auto-credited (0 false accepts on 77 negatives).
Real video frames are 640x352 phone footage (stamp chars ~12–20 px), much
lower resolution than the planned 3200x1800 cameras at 45 cm.
