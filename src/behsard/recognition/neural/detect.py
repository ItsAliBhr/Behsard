"""Find stamp candidates fast and cut them out for the network.

1. Pre-scan at low resolution: *blueness* from Lab b* (stamp ink ~ -27,
   bluish greys -5..-12, red print positive) and saturation.
2. Static blue (belt, overlays, blue machine parts) is learned per camera by
   a slow running average and removed: a stamp moves with its carton.
3. Blue pixels are merged into "word" blobs; each blob gives an oriented box.
4. The box is cut at FULL resolution, turned so the text line is horizontal,
   and converted to the 2-channel network input (blueness, redness).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

NET_H, NET_W = 32, 96  # network input size
KRAFT_B = 12.0  # Lab b* above which a surface counts as yellowish (kraft carton)


@dataclass
class DetectParams:
    scan_width: int = 800  # pre-scan width (3200 -> 1/4)
    blue_on: float = 0.33  # blueness for a pixel to count as ink in the pre-scan
    min_sat: int = 45
    bg_rate: float = 0.01  # background learning rate per scan
    bg_static: float = 0.35  # background value above which a pixel is static blue
    bg_min: int = 9  # static blue must be at least this wide (scan pixels) to be removed
    min_h: int = 4  # text height bounds at scan resolution (px)
    max_h: int = 80
    max_long: int = 200
    min_ink: int = 12  # blue pixels in a blob (scan resolution)
    max_candidates: int = 6
    min_blue: float = 0.45  # mean blueness of a blob (stamps 0.6-0.8, denim/rails 0.4)
    min_value: int = 95  # mean brightness of its ink (dark clothing ~80, stamps 110-150)
    max_elong: float = 6.5  # text blobs are short lines; rails/edges are long
    pad_long: float = 0.25  # crop margin along the text, fraction of its length
    pad_short: float = 0.35  # across the text, fraction of its height
    # camera text overlays (fractions x, y, w, h of the full frame)
    osd: tuple[tuple[float, float, float, float], ...] = ((0.0, 0.0, 0.5, 0.07), (0.6, 0.88, 0.4, 0.12))


@dataclass
class Candidate:
    center: tuple[float, float]  # full-resolution pixels
    size: tuple[float, float]  # (along the text, across), full-resolution pixels
    angle: float  # degrees: direction of the text line
    ink: int  # blue pixels at scan resolution
    blue: float = 0.0  # mean blueness of its ink (ranking)
    crops: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (rotation, 2xHxW float32)
    colour: np.ndarray | None = None  # upright BGR crop for the review UI


def blue_red(img: np.ndarray, local: bool = True, ref_out: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Blueness and redness in 0..1 (float32) from Lab a*/b*.

    ``local``: blueness relative to the surrounding surface (how much bluer
    than the carton around it), so navy ink on yellowish kraft counts like
    blue ink on white, and large blue areas (the belt) cancel out.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    a = lab[..., 1].astype(np.float32) - 128.0
    b8 = lab[..., 2]
    b = b8.astype(np.float32) - 128.0
    if local:
        h, w = b8.shape
        sm = cv2.resize(b8, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
        sm = cv2.medianBlur(sm, 7)
        ref = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128.0
        # on a clearly yellowish surface (kraft, b* > KRAFT_B) ink is measured
        # against that surface; elsewhere (white cartons, belt) as is
        blue = np.clip((np.where(ref > KRAFT_B, ref - b, -b) - 6.0) / 30.0, 0.0, 1.0)
        if ref_out is not None:
            ref_out.append(ref)
    else:
        blue = np.clip((-b - 6.0) / 30.0, 0.0, 1.0)
    red = np.clip((a - 10.0) / 40.0, 0.0, 1.0)
    return blue, red


def crop_blue_red(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blueness of a cut-out stamp patch relative to the patch's own surface."""
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    a = lab[..., 1].astype(np.float32) - 128.0
    b = lab[..., 2].astype(np.float32) - 128.0
    ref = float(np.median(b))
    blue = np.clip(((ref - b if ref > KRAFT_B else -b) - 6.0) / 30.0, 0.0, 1.0)
    return blue, np.clip((a - 10.0) / 40.0, 0.0, 1.0)


class Detector:
    """Per-camera state: the static-blue background."""

    def __init__(self, params: DetectParams | None = None, learn_background: bool = True) -> None:
        self.p = params or DetectParams()
        self.learn = learn_background
        self.bg: np.ndarray | None = None
        self.last_mask: np.ndarray | None = None
        self.last_blue = np.zeros((1, 1), np.float32)
        self.last_value = np.zeros((1, 1), np.uint8)
        self.last_ref = np.zeros((1, 1), np.float32)

    # ---- pre-scan ------------------------------------------------------
    def scan(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        H, W = img.shape[:2]
        s = self.p.scan_width / W if W > self.p.scan_width else 1.0
        small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        refs: list = []
        blue, _ = blue_red(small, ref_out=refs)
        self.last_ref = refs[0] if refs else np.zeros(blue.shape, np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1]
        self.last_blue, self.last_value = blue, hsv[..., 2]
        mask = ((blue >= self.p.blue_on) & (sat >= self.p.min_sat)).astype(np.uint8)
        h, w = mask.shape
        for x, y, ow, oh in self.p.osd:
            mask[int(y * h) : int((y + oh) * h), int(x * w) : int((x + ow) * w)] = 0
        if self.learn:
            m = mask.astype(np.float32)
            if self.bg is None or self.bg.shape != m.shape:
                self.bg = m.copy()  # first frame: everything blue is background
            else:
                cv2.accumulateWeighted(m, self.bg, self.p.bg_rate)
            static = (self.bg >= self.p.bg_static).astype(np.uint8)
            # only large static areas (belt, painted parts) are removed: thin
            # static streaks (roller highlights, rails) are rejected by shape
            # anyway, and erasing them would also erase stamps passing over them
            static = cv2.morphologyEx(static, cv2.MORPH_OPEN, np.ones((self.p.bg_min, self.p.bg_min), np.uint8))
            static = cv2.dilate(static, np.ones((7, 7), np.uint8))  # edges of static blue flicker
            mask &= 1 - static
        self.last_mask = mask
        return mask, s

    def candidates(self, img: np.ndarray) -> list[Candidate]:
        mask, s = self.scan(img)
        if not mask.any():
            return []
        ink = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # characters: small closing keeps strokes of one character together
        chars = cv2.dilate(ink, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(chars, connectivity=8)
        parts = [i for i in range(1, n) if stats[i][4] >= 6 and max(stats[i][2], stats[i][3]) <= self.p.max_long]
        # words: join characters of similar height whose gap is small relative
        # to their height (near stamps have wide gaps in pixels, far ones small)
        parent = {i: i for i in parts}

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def charlike(i: int) -> bool:  # long thin pieces (rails, edges) are never joined
            w, h = stats[i][2], stats[i][3]
            return max(w, h) <= 3.0 * max(1, min(w, h))

        def gap(i: int, j: int) -> float:
            xi, yi, wi, hi = stats[i][:4]
            xj, yj, wj, hj = stats[j][:4]
            dx = max(0, max(xi, xj) - min(xi + wi, xj + wj))
            dy = max(0, max(yi, yj) - min(yi + hi, yj + hj))
            return float(np.hypot(dx, dy))

        for ai, i in enumerate(parts):
            if not charlike(i):
                continue
            si = max(stats[i][2], stats[i][3])
            for j in parts[ai + 1 :]:
                if not charlike(j):
                    continue
                sj = max(stats[j][2], stats[j][3])
                big = max(si, sj)
                g = gap(i, j)
                # pieces of one character (rubber texture, red print cutting a
                # stroke) touch; neighbouring characters are similar in size
                # and less than ~0.7 of their size apart
                if g <= 0.15 * big or (big <= 2.2 * min(si, sj) and g <= 0.7 * big):
                    parent[root(i)] = root(j)
        groups: dict[int, list[int]] = {}
        for i in parts:
            groups.setdefault(root(i), []).append(i)
        out: list[Candidate] = []
        for members in groups.values():
            xs0 = min(stats[i][0] for i in members)
            ys0 = min(stats[i][1] for i in members)
            xs1 = max(stats[i][0] + stats[i][2] for i in members)
            ys1 = max(stats[i][1] + stats[i][3] for i in members)
            x, y, w, h = xs0, ys0, xs1 - xs0, ys1 - ys0
            if max(w, h) > self.p.max_long * 1.3 or max(w, h) < 6:
                continue
            sub = np.isin(labels[y : y + h, x : x + w], members) & (ink[y : y + h, x : x + w] > 0)
            cnt = int(sub.sum())
            if cnt < self.p.min_ink:
                continue
            ys, xs = np.nonzero(sub)
            pts = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
            if rw < rh:
                rw, rh, ang = rh, rw, ang + 90.0
            if not (self.p.min_h <= rh <= self.p.max_h) or rw > self.p.max_long:
                continue
            if cnt / max(1.0, rw * rh) > 0.85 and rh > 10:  # solid blob: belt piece, clothing
                continue
            if rw / max(rh, 1.0) > self.p.max_elong:
                continue
            bl = float(self.last_blue[y : y + h, x : x + w][sub].mean())
            val = float(self.last_value[y : y + h, x : x + w][sub].mean())
            kraft = float(self.last_ref[y : y + h, x : x + w][sub].mean()) > KRAFT_B
            # dark ink is normal on kraft; elsewhere dark blue is clothing
            if bl < self.p.min_blue or (val < self.p.min_value and not kraft):
                continue
            out.append(Candidate((cx / s, cy / s), (max(rw, rh) / s, rh / s), ang, cnt, bl))
        out.sort(key=lambda c: -c.blue)
        return out[: self.p.max_candidates]

    # ---- crops ---------------------------------------------------------
    def cut(self, img: np.ndarray, c: Candidate) -> Candidate:
        """Fill ``c.crops`` (network inputs) and ``c.colour`` from the full image."""
        long_, short = c.size
        L = long_ + 2 * self.p.pad_long * long_ + 2 * self.p.pad_short * short
        S = short * (1 + 2 * self.p.pad_short)
        S = max(S, 0.28 * L)  # keep some height so the network sees context
        upright = rotated_patch(img, c.center, c.angle, L, S)
        c.colour = upright
        rots = [0, 180] if L / max(S, 1) >= 1.2 else [0, 180, 90, 270]
        blue, red = crop_blue_red(upright)
        c.crops = [(r, to_net(blue, red, r)) for r in rots]
        return c

    def find(self, img: np.ndarray) -> list[Candidate]:
        return [self.cut(img, c) for c in self.candidates(img)]


def rotated_patch(img: np.ndarray, center: tuple[float, float], angle: float, L: float, S: float) -> np.ndarray:
    """Axis-aligned patch L x S around ``center`` with the text direction horizontal."""
    L, S = max(4.0, L), max(4.0, S)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += L / 2 - center[0]
    M[1, 2] += S / 2 - center[1]
    return cv2.warpAffine(img, M, (int(round(L)), int(round(S))), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def to_net(blue: np.ndarray, red: np.ndarray, rot: int = 0) -> np.ndarray:
    """2xNET_HxNET_W input: blueness (normalised to the crop's ink) and redness."""
    if rot:
        k = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot]
        blue, red = cv2.rotate(blue, k), cv2.rotate(red, k)
    h, w = blue.shape
    s = NET_H / h
    nw = min(NET_W, max(1, int(round(w * s))))
    sy = NET_H / h
    sx = nw / w
    b = cv2.resize(blue, (nw, NET_H), interpolation=cv2.INTER_AREA if min(sx, sy) < 1 else cv2.INTER_LINEAR)
    r = cv2.resize(red, (nw, NET_H), interpolation=cv2.INTER_AREA if min(sx, sy) < 1 else cv2.INTER_LINEAR)
    hi = float(np.percentile(b, 99)) if b.size else 1.0
    b = np.clip(b / max(hi, 0.25), 0, 1)
    out = np.zeros((2, NET_H, NET_W), np.float32)
    x0 = (NET_W - nw) // 2
    out[0, :, x0 : x0 + nw] = b
    out[1, :, x0 : x0 + nw] = r
    return out
