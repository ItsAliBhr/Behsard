"""Collect real candidate crops from a video for checking/fine-tuning StampNet.

    python tools/harvest_crops.py VIDEO OUT_DIR [--every 0.4] [--active A24 A2 A3]

Saves OUT_DIR/crops.npz (network inputs, upright orientation chosen by the
current model) and OUT_DIR/index.json (time, model reading, posterior) plus
contact sheets OUT_DIR/sheet_*.jpg numbered like the index, so labels can be
set by looking at the sheets (index.json "label" field).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from behsard.recognition.neural.detect import Detector
from behsard.recognition.neural.reader import run_net, score_codes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--every", type=float, default=0.4)
    ap.add_argument("--active", nargs="+", default=["A2", "A3", "A24"])
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=1e9)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    det = Detector()
    step = max(1, round(fps * a.every))
    xs, idx, tiles = [], [], []
    n = 0
    while cap.grab():
        t = n / fps
        n += 1
        if (n - 1) % max(1, round(fps * 0.2)) != 0 or t > a.end:  # background learns at 5 Hz
            if t > a.end:
                break
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        cands = det.find(frame)
        if (n - 1) % step != 0 or t < a.start or not cands:
            continue
        crops = np.stack([c for cand in cands for _, c in cand.crops])
        lps = run_net(crops)
        k = 0
        for cand in cands:
            best = None
            for j, (rot, x) in enumerate(cand.crops):
                post, free, flp = score_codes(lps[k + j], a.active)
                code = max(post, key=post.__getitem__)
                if best is None or (post[code], flp) > (best[0], best[3]):
                    best = (post[code], code, free, flp, x, rot)
            k += len(cand.crops)
            conf, code, free, _, x, rot = best  # type: ignore[misc]
            xs.append(x)
            idx.append({"i": len(idx), "t": round(t, 1), "code": code, "conf": round(conf, 3), "free": free,
                        "rot": rot, "label": None})
            v = np.zeros((32, 96, 3), np.uint8)
            v[..., 0] = (x[0] * 255).astype(np.uint8)
            v[..., 1] = (x[0] * 110).astype(np.uint8)
            v[..., 2] = (x[1] * 255).astype(np.uint8)
            v = cv2.resize(v, (192, 64), interpolation=cv2.INTER_NEAREST)
            tile = np.zeros((80, 192, 3), np.uint8)
            tile[:64] = v
            cv2.putText(tile, f"{len(idx) - 1} {free or '-'} {code}{conf:.2f}", (2, 76), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 255), 1)
            tiles.append(tile)
    np.savez_compressed(out / "crops.npz", x=np.stack(xs) if xs else np.zeros((0, 2, 32, 96), np.float32))
    (out / "index.json").write_text(json.dumps(idx, indent=0))
    per = 80
    for s in range(0, len(tiles), per):
        ts = tiles[s : s + per]
        ts += [np.zeros_like(ts[0])] * ((-len(ts)) % 8)
        cv2.imwrite(str(out / f"sheet_{s // per:02d}.jpg"), np.vstack([np.hstack(ts[i : i + 8]) for i in range(0, len(ts), 8)]))
    print(len(idx), "crops")


if __name__ == "__main__":
    main()
