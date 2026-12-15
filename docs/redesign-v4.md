# Stamp reading v4: problem analysis and redesign (2026-12-15)

## 1. Data looked at

| Source | What | Notes |
|---|---|---|
| `feild-data2/20261210-123048_000.mp4` | 244 s, 3200x1800 @ 20 fps | final camera position (low, at the roller curve) |
| `feild-data2/20261210-123618_000.mp4` | 302 s, same camera | same position; camera handled by people at 82-97 s of the first video |
| `conveyor1.rar` (app export, v0.3.x) | 8 saved cartons | 3 real stamps read, 1 hand-held stamp (A2), 1 blurred non-stamp, 3 wrong/unclear |
| older footage (`field-data-1`, `field-data-2`) | table tests, other positions | secondary regression only |

Carton passages were found automatically (large red "Red Apple" print in
the lower 2/3 of the frame) and every passage was inspected at full
resolution: 12 passages in the first video, 15 in the second.
Ground truth (by eye, full resolution) is in `docs/fielddata/line_truth.json`.

## 2. What the scene really looks like

* **Camera**: low, at conveyor height, looking across a roller curve. The
  blue belt (dotted texture), metal rollers, a control box, the hall, people
  and the camera's text overlays fill most of the frame.
* **Cartons**: white "Red Apple" cartons, one every ~10-30 s, between white
  plastic crates (no stamp, white liner). A carton enters at the right,
  swings left around the curve and is in view **1-3 s**; its face turns by
  up to ~40 deg while it passes. Most of the time **no carton is in view**.
* **Stamps**: blue/navy rubber stamp, bold sans font, codes seen: **A2, A3
  (one digit) and A24**. Normally upright above "Red" at the left of the
  face, but also at the end of "Apple", **upside down (180 deg)**, **rotated
  90 deg**, or on the side face. Very often the stamp **overlaps the red
  print** ("R", "e", "Apple") which cuts the blue strokes. Character height
  at 3200 px: ~40-120 px. Some passages show the unstamped side only.
* **Blue that is not a stamp**: the belt (large, static, dotted), blue
  clothing, reflections on rollers, the "Camera 01" overlay on the belt.

## 3. Why v0.3 is weak here

1. **Hand-made reading** (binarise -> segment 2-3 glyphs -> font templates +
   Tesseract): breaks as soon as a stroke is cut by red print, a character
   is thin/blurred, or the code length is 2 instead of 3. Tesseract is also
   a process start per call (slow on Windows).
2. **Every frame is fully analysed** (two ink maps, ~20 candidate regions,
   rotations) even though most frames contain no carton: 0.2-0.4 s/frame.
3. **Static blue is re-detected every frame** (belt dots, overlay) and
   competes with the real stamp for the few read slots.
4. **Fuzzy text matching** against the active list is fragile for 2-char
   codes (A2 vs A24 vs A3).

## 4. Design v4

```
frame (3200x1800)
  |  1. pre-scan at 1/4 size (800x450): blueness (Lab b*, hue), ~5 ms
  |  2. static-blue background model per camera (belt, overlays): removed
  |  3. blue "word" blobs (morph close) -> oriented boxes; none -> skip frame
  v
crops at FULL resolution of each box (2 channels: blueness, redness),
deskewed; 2 or 4 orientations (0/180, +90/270 for square-ish boxes)
  |  4. StampNet: small fully-convolutional CTC network (ONNX, ~0.3 M params)
  |     run with OpenCV DNN (no new dependency, CPU, ~1-2 ms per crop)
  v
per-column character probabilities
  |  5. closed-set scoring: exact CTC likelihood of every ACTIVE code
  |     (plus the free best reading and "no text") -> posterior per code
  v
Spot(code, confidence, position) -> StampSpotter (tracking, unchanged)
```

Key tricks:
* **Read only what changes**: no blue blob in the moving part of the frame
  -> no reading at all (most frames). Expected ~10-30 ms per frame instead
  of 200-400 ms, so 8-10 reads/s per camera on one core: a carton in view
  for 1.5 s is read 12-15 times instead of 3-6.
* **Blueness/redness input instead of RGB**: the network sees ink, not the
  carton print; the red channel tells it where strokes may be hidden.
* **CTC + exact closed-set likelihood**: no character segmentation, codes
  of length 2 and 3 handled the same way, A2/A24/A3 compared with real
  probabilities instead of edit distances.
* **Training on synthetic crops that look like this line** (bold sans
  fonts, blue ink texture, red "Red Apple" occluders, blur, low resolution,
  rotation, partial stamps, belt texture and other negatives), validated
  on the real passages (never trained on them).
* Unchanged: tracking/counting (`StampSpotter`), shifts, review, reports,
  UI; the reader plugs into the existing `Recognizer`/`spot()` interfaces.

## 5. How success is measured

`scripts/bench_line.py` runs the full live path (reader + spotter) over the
line videos and compares carton events with the passage truth:
* stamped cartons counted / missed, events with a wrong code, false
  events (no stamped carton), time per frame and per video.
Old phone/table data stays as a secondary regression check.

## 6. Results (2026-12-15)

Line videos (final camera position), `scripts/bench_line.py`, truth = 26
stamped objects (24 cartons + 2 crates whose liner is stamped):

| | v0.3 (classic) | v4 (StampNet) |
|---|---|---|
| stamped objects counted | 18 (15 auto, 3 review) | **26 (26 auto)** |
| missed | 8 | **0** |
| wrong code | 0 | 0 auto, 1 review guess |
| extra events | 6 | 3 (crate liner stamped twice, one carton seen side then front, camera being handled) |
| time per read | 230-243 ms | **22-35 ms** |
| 546 s of video | 644 s (slower than real time) | ~300 s, reading every frame while a stamp is in view |

Through the web app (replay at live pace, 302 s video): 21 events, 19 auto,
2 review, 49 of 6052 frames dropped (<1 %), kept real time.

Older footage (not the final position, codes all A24): 172015 6 events,
161004 4, data2 4; all correct codes (v0.3: 8 / 5 / 5).

Lessons from tuning on the real videos:
* the static-blue background model **hurt**: roller highlights became
  "static" and stamps passing over them were erased; the network rejects
  the belt by itself, so it is off by default (`recognition.net_background`);
* near stamps have wide letter gaps in pixels: letters are joined by the gap
  between their boxes relative to their size;
* one sharp frame may be all there is: the spotter reads every frame for
  1.5 s after a stamp is seen (`tracking.spot_burst_interval_s`);
* a confident read of another code at the same spot is the next carton.

Next: fine-tune StampNet with real crops (harvest tool), mostly for partly
hidden and blurred stamps; merge two stamps on one crate liner.
