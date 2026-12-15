"""StampNet reader: detection (detect.py) + CTC network + closed-set scoring.

The network gives, for each of 24 columns of a crop, log-probabilities of
"blank" and the 36 characters. For every *active* stamp code the exact CTC
likelihood P(code | crop) is computed; together with "no text" and the
network's own free reading this gives a posterior over the closed set, so
A2 / A24 / A3 are compared with real probabilities and a crop that reads as
anything else (or nothing) is rejected.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from behsard.config import RecognitionConfig
from behsard.recognition.base import Result, Spot
from behsard.recognition.neural.detect import Candidate, DetectParams, Detector

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "stampnet.onnx"
_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _net(path: str) -> cv2.dnn.Net:
    net = cv2.dnn.readNetFromONNX(path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def log_softmax(z: np.ndarray, axis: int) -> np.ndarray:
    m = z.max(axis=axis, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))


def run_net(x: np.ndarray, path: str | Path = MODEL_PATH) -> np.ndarray:
    """N x 2 x 32 x 96 -> N x T x 37 log-probabilities."""
    net = _net(str(path))
    with _LOCK:  # cv2.dnn.Net is not re-entrant
        net.setInput(x.astype(np.float32))
        y = net.forward()
    return log_softmax(y[:, :, 0, :].transpose(0, 2, 1), axis=2)


def ctc_logprob(lp: np.ndarray, code: str) -> float:
    """log P(code | crop) by the CTC forward algorithm (lp: T x C, blank = 0)."""
    lab = [ALPHABET.index(c) + 1 for c in code]
    ext = [0]
    for k in lab:
        ext += [k, 0]
    S, T = len(ext), lp.shape[0]
    if T < len(lab):
        return -1e9
    neg = -1e30
    a = np.full(S, neg)
    a[0] = lp[0, 0]
    if S > 1:
        a[1] = lp[0, ext[1]]
    ext_a = np.array(ext)
    # transitions s-2 -> s allowed when ext[s] is a label different from ext[s-2]
    skip = np.zeros(S, bool)
    for s in range(2, S):
        skip[s] = ext[s] != 0 and ext[s] != ext[s - 2]
    for t in range(1, T):
        prev1 = np.concatenate([[neg], a[:-1]])
        prev2 = np.concatenate([[neg, neg], a[:-2]])
        prev2 = np.where(skip, prev2, neg)
        m = np.maximum(np.maximum(a, prev1), prev2)
        a = m + np.log(np.exp(a - m) + np.exp(prev1 - m) + np.exp(prev2 - m)) + lp[t, ext_a]
    tail = a[-2:] if S > 1 else a[-1:]
    m = tail.max()
    return float(m + np.log(np.exp(tail - m).sum()))


def greedy(lp: np.ndarray) -> tuple[str, float]:
    """Best-path reading and its log-probability."""
    k = lp.argmax(1)
    score = float(lp[np.arange(len(k)), k].sum())
    s, prev = [], 0
    for c in k:
        if c != prev and c != 0:
            s.append(ALPHABET[c - 1])
        prev = int(c)
    return "".join(s), score


def score_codes(lp: np.ndarray, active: Sequence[str]) -> tuple[dict[str, float], str, float]:
    """Posterior over the active codes (+ free reading, + no text) for one crop."""
    logs = {c: ctc_logprob(lp, c) for c in active}
    free, free_lp = greedy(lp)
    others = [float(lp[:, 0].sum())]  # nothing written
    if free and free not in logs:
        others.append(ctc_logprob(lp, free))
    vals = np.array(list(logs.values()) + others)
    m = vals.max()
    p = np.exp(vals - m)
    p /= p.sum()
    return {c: float(p[i]) for i, c in enumerate(logs)}, free, free_lp


class StampReader:
    """Recognizer + live ``spot()`` with the StampNet network.

    One instance per camera (``for_camera``): the detector keeps that
    camera's static-blue background. The network is shared.
    """

    name = "stampnet"

    def __init__(self, cfg: RecognitionConfig | None = None, learn_background: bool = True,
                 params: DetectParams | None = None, model: str | Path | None = None) -> None:
        self.cfg = cfg or RecognitionConfig()
        self.model = Path(model) if model else MODEL_PATH
        self.params = params or DetectParams()
        self.det = Detector(self.params, learn_background=learn_background)
        self.accept = self.cfg.net_accept
        self.min_report = 0.15  # weaker candidates are not reported at all

    def for_camera(self, camera_id: str = "") -> StampReader:
        return StampReader(self.cfg, True, self.params, self.model)

    # ---- core ----------------------------------------------------------
    def read(self, img: np.ndarray, active: Sequence[str], cands: list[Candidate] | None = None) -> list[Spot]:
        active = [a.strip().upper() for a in active if a.strip()]
        if not active:
            return []
        cands = self.det.find(img) if cands is None else cands
        if not cands:
            return []
        x = np.stack([crop for c in cands for _, crop in c.crops])
        lps = run_net(x, self.model)
        H, W = img.shape[:2]
        out: list[Spot] = []
        k = 0
        for c in cands:
            best: tuple[float, str, dict[str, float], str, int] | None = None
            for rot, _ in c.crops:
                post, free, free_lp = score_codes(lps[k], active)
                k += 1
                code = max(post, key=post.__getitem__)
                # orientation: the one whose reading is most likely
                key = (post[code], free_lp)
                if best is None or key > (best[0], best[4]):
                    best = (post[code], code, post, free, free_lp)  # type: ignore[assignment]
            assert best is not None
            conf, code, post, free, _ = best
            if conf < self.min_report:
                continue
            accepted = conf >= self.accept
            res = Result(
                stamp=code if accepted else None, confidence=round(conf, 4), crop=c.colour,
                raw_text=free, scores={a: round(v, 4) for a, v in post.items()}, best_guess=code, image_index=0,
            )
            out.append(Spot(code, accepted, conf, (c.center[0] / W, c.center[1] / H), c.size[1] / W, res))
        return out

    # ---- interfaces ----------------------------------------------------
    def spot(self, img: np.ndarray, active_stamps: Sequence[str]) -> list[Spot]:
        return self.read(img, active_stamps)

    def recognize(self, images: Sequence[np.ndarray], active_stamps: Sequence[str]) -> Result:
        """Best stamp over several still images (no background learning)."""
        det = Detector(self.params, learn_background=False)
        best: Result | None = None
        for i, img in enumerate(images):
            for s in self.read(img, active_stamps, det.find(img)):
                if best is None or s.confidence > best.confidence:
                    best = s.result
                    best.image_index = i
        return best or Result(stamp=None, confidence=0.0)


def _factory(cfg: RecognitionConfig):  # type: ignore[no-untyped-def]
    if not MODEL_PATH.exists():  # model not built: classic reader
        from behsard.recognition.stamp import StampRecognizer

        return StampRecognizer(cfg)
    return StampReader(cfg)


def register_builtin() -> None:
    from behsard.recognition.registry import register

    register("stampnet", _factory)


def available() -> bool:
    return MODEL_PATH.exists()


def draw_debug(img: np.ndarray, spots: Sequence[Spot]) -> np.ndarray:  # pragma: no cover - debugging aid
    out = img.copy()
    H, W = img.shape[:2]
    for s in spots:
        cx, cy = int(s.pos[0] * W), int(s.pos[1] * H)
        cv2.circle(out, (cx, cy), 40, (0, 255, 0) if s.accepted else (0, 165, 255), 4)
        cv2.putText(out, f"{s.code} {s.confidence:.2f}", (cx - 60, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    return out
