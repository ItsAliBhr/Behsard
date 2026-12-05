# Phase 3 tasks (from field video data.2, 2026-12-05)

Footage: release `field-data-2` / `data.2.mp4`, 3200x1800 @ 20 fps, 166 s,
real line. 0-54 s: camera at the curve, queue of touching cartons (stop and
go); 60-166 s: camera moved, cartons pass one by one (~12-15 stamped).
Stamps: blue, thin strokes, **written vertically** near a side of the face,
often over the red "Red Apple" print, sometimes cut by the carton edge.

| # | Task | Goal (measurable) |
|---|---|---|
| 13 | Ink colour v2 (Lab blue + per-blob blueness) | stamp blobs kept, belt/clothing/metal dropped: candidate precision on data.2 sheets |
| 14 | Labelled region set from data.2 + eval script | recall/precision of stamp regions, read accuracy, time/frame |
| 15 | Speed: ROI-first pipeline, low-res pre-scan, multi-core reads | live reads/s per camera >= 2 on 4 cores at 3200x1800 |
| 16 | Counting on the real video | one event per stamped carton, no double counts on the stopped queue |
| 17 | UI: setup wizard (one page: camera -> ROI -> stamps -> start), modern review page, live counters | fewer steps; every screen readable at a glance |
| 18 | Release v0.3.0 + Persian notes | |
