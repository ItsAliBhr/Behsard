"""Benchmark the live counting path on the line videos against passage truth.

    python scripts/bench_line.py VIDEO_DIR [--engine stampnet] [--out DIR]

Runs StampSpotter + the configured reader on every video listed in
docs/fielddata/line_truth.json (frames on the video clock, nothing dropped)
and reports per passage which codes were counted, then totals:
  hit     a stamp in the truth counted with the right code
  miss    a stamp in the truth not counted
  wrong   an event inside a passage with a code not on those cartons
  extra   an event outside every passage (or in a passage without stamps)
and the reading time per frame.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from behsard.config import load_config
from behsard.recognition.registry import get_recognizer
from behsard.tracking.spotter import SpotterParams, StampSpotter

TRUTH = Path(__file__).resolve().parent.parent / "docs" / "fielddata" / "line_truth.json"


def run_video(path: Path, engine: str, active: list[str], interval: float, out: Path | None,
              model: str = "") -> tuple[list, dict]:
    cfg = load_config()
    import os

    if os.environ.get("BEHSARD_NET_BACKGROUND") == "0":
        cfg.recognition.net_background = False
    if model:
        from behsard.recognition.neural.reader import StampReader

        rec = StampReader(cfg.recognition, model=model)
    else:
        rec = get_recognizer(engine, cfg.recognition)
    spot = rec.for_camera("bench").spot if hasattr(rec, "for_camera") else rec.spot
    times: list[float] = []

    def timed(img, act):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        r = spot(img, act)
        times.append(time.perf_counter() - t0)
        return r

    fast = engine == "stampnet"
    params = SpotterParams(interval_s=interval, solid_conf=cfg.tracking.spot_solid_conf if fast else 0.6,
                           burst_interval_s=cfg.tracking.spot_burst_interval_s if fast else 0.0)
    sp = StampSpotter("bench", timed, lambda ts: active, params)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    t0 = datetime(2026, 1, 1)
    step = 1  # every frame is offered; the spotter decides when to read
    events, n, wall = [], 0, time.perf_counter()
    while cap.grab():
        if n % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                events += sp.update(frame, t0 + timedelta(seconds=n / fps))
        n += 1
    events += sp.flush()
    wall = time.perf_counter() - wall
    rows = []
    for i, s in enumerate(events):
        t = (s.ts - t0).total_seconds()
        code = s.result.stamp or s.result.best_guess
        rows.append({"t": round(t, 1), "code": code, "auto": s.result.stamp is not None,
                     "conf": round(s.result.confidence, 2), "reads": s.meta.get("reads")})
        if out is not None and s.full_frames:
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{path.stem}_{t:06.1f}_{code}.jpg"), cv2.resize(s.full_frames[0], (960, 540)))
    stats = {"frames": n, "video_s": n / fps, "wall_s": wall, "reads": len(times),
             "read_ms": 1000 * sum(times) / max(1, len(times)), "read_ms_max": 1000 * max(times or [0])}
    return rows, stats


def score(rows: list, truth: list) -> dict:
    res = {"hit": 0, "miss": 0, "wrong": 0, "extra": 0, "review": 0, "auto": 0}
    used = [False] * len(rows)
    lines = []
    # an event near two passages belongs to the one that has its code
    owner: list[int | None] = []
    for r in rows:
        near = [p for p in truth if p["t"][0] - 1.0 <= r["t"] <= p["t"][1] + 1.0]
        fit = [p for p in near if p["codes"] and r["code"] in p["codes"]]
        owner.append(id(fit[0]) if len(near) > 1 and fit else None)
    for p in truth:
        a, b = p["t"]
        # an event is dated by the first sight of the stamp
        evs = [i for i, r in enumerate(rows) if a - 1.0 <= r["t"] <= b + 1.0 and not used[i]
               and owner[i] in (None, id(p))]
        for i in evs:
            used[i] = True
        got = [rows[i]["code"] + ("" if rows[i]["auto"] else "?") for i in evs]
        if p["codes"] is None:
            lines.append(f"  {a:6.1f}-{b:6.1f} truth ?        got {got}")
            continue
        want = list(p["codes"])
        left = list(want)
        for i in evs:
            c = rows[i]["code"]
            if c in left:
                left.remove(c)
                res["hit"] += 1
                res["auto" if rows[i]["auto"] else "review"] += 1
            elif c in want:
                pass  # second event of the same stamp: counted as extra below
                res["extra"] += 1
            else:
                res["wrong" if want else "extra"] += 1
        res["miss"] += len(left)
        lines.append(f"  {a:6.1f}-{b:6.1f} truth {str(want):10s} got {got}{'  MISS ' + str(left) if left else ''}")
    for i, r in enumerate(rows):
        if not used[i]:
            res["extra"] += 1
            lines.append(f"  event outside passages at {r['t']}s: {r['code']}{'' if r['auto'] else '?'}")
    res["lines"] = lines
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir")
    ap.add_argument("--engine", default="stampnet")
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--model", default="", help="StampNet ONNX file to use instead of the bundled one")
    ap.add_argument("--no-bg", action="store_true", help="stampnet without the static-blue background")
    a = ap.parse_args()
    if a.no_bg:
        import os

        os.environ["BEHSARD_NET_BACKGROUND"] = "0"
    truth = json.loads(TRUTH.read_text())
    tot = {"hit": 0, "miss": 0, "wrong": 0, "extra": 0, "review": 0, "auto": 0}
    for name, passages in truth["videos"].items():
        if a.only and a.only not in name:
            continue
        rows, st = run_video(Path(a.video_dir) / name, a.engine, truth["active"], a.interval,
                             Path(a.out) if a.out else None, a.model)
        r = score(rows, passages)
        print(f"{name}: {st['video_s']:.0f}s video in {st['wall_s']:.0f}s, {st['reads']} reads, "
              f"{st['read_ms']:.1f} ms/read (max {st['read_ms_max']:.0f})")
        print("\n".join(r["lines"]))
        for k in tot:
            tot[k] += r[k]
    n = tot["hit"] + tot["miss"]
    print(f"TOTAL stamps {n}: hit {tot['hit']} (auto {tot['auto']}, review {tot['review']}), miss {tot['miss']}, "
          f"wrong {tot['wrong']}, extra {tot['extra']}")


if __name__ == "__main__":
    main()
