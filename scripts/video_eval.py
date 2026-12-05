"""Run stamps-mode counting over a video file offline and report.

    python scripts/video_eval.py VIDEO --stamps A24 A12 B2 [--truth A24] [--fps 4] [--out DIR]

Uses the same StampSpotter + StampRecognizer as the live service, reading
every frame on the video's clock (no frames dropped), and prints each
carton event, the read time per frame and, with --truth, how many events
carry a wrong code. --out saves the best frame of every event for review.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from behsard.config import load_config
from behsard.recognition.stamp import StampRecognizer
from behsard.tracking.spotter import SpotterParams, StampSpotter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--stamps", nargs="+", required=True)
    ap.add_argument("--truth", nargs="*", default=[], help="codes really on the cartons")
    ap.add_argument("--fps", type=float, default=4.0, help="reads per video second")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=1, help="parallel reader processes (live: cores - 1)")
    a = ap.parse_args()
    cfg = load_config()
    rec = StampRecognizer(cfg.recognition)
    times: list[float] = []

    def spot(img, active):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        r = rec.spot(img, active)
        times.append(time.perf_counter() - t0)
        return r

    sp = StampSpotter("eval", spot, lambda ts: a.stamps, SpotterParams(interval_s=1.0 / a.fps))
    pool = None
    if a.workers > 1:
        from behsard.live.readpool import ReadPool

        pool = ReadPool(cfg.recognition, a.workers)
        sp.pool, sp.max_inflight = pool, a.workers
    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    t0 = datetime(2026, 1, 1)
    n = 0
    events = []
    if a.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * src_fps))
        n = int(a.start * src_fps)
    step = max(1, int(round(src_fps / a.fps)))
    wall = time.perf_counter()
    while True:
        ok = cap.grab()
        if not ok or (a.end and n / src_fps > a.end):
            break
        if n % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                events += [(n / src_fps, s) for s in sp.update(frame, t0 + timedelta(seconds=n / src_fps))]
        n += 1
    events += [(n / src_fps, s) for s in sp.flush()]
    wall = time.perf_counter() - wall
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    wrong = 0
    for i, (t, s) in enumerate(events, 1):
        res = s.result
        code, guess = res.stamp, res.best_guess
        bad = bool(a.truth) and (code or guess) not in a.truth
        wrong += bad
        first = (s.ts - t0).total_seconds()
        print(f"{i:3d} first {first:6.1f}s  {'auto  ' if code else 'review'} {guess or '-':4s} "
              f"conf {res.confidence:.2f} reads {s.meta.get('reads')} {'WRONG' if bad else ''}")
        if out and s.full_frames:
            cv2.imwrite(str(out / f"{i:03d}_{guess}_{first:.0f}s.jpg"), s.full_frames[0])
    auto = sum(1 for _, s in events if s.result.stamp)
    print(f"events {len(events)} (auto {auto}, review {len(events) - auto}), wrong {wrong}")
    if pool is not None:
        pool.shutdown()
        print(f"video {n / src_fps:.0f}s processed in {wall:.0f}s with {a.workers} workers; stats {sp.stats}")
    if times:
        print(f"reads {len(times)}, mean {sum(times) / len(times):.2f}s, max {max(times):.2f}s; "
              f"video {n / src_fps:.0f}s processed in {wall:.0f}s; stats {sp.stats}")


if __name__ == "__main__":
    main()
