"""Synthetic training crops for StampNet (see docs/redesign-v4.md).

Every sample imitates what ``recognition.neural.detect`` cuts out of a line
camera frame: a stamp text line (letter + 1-2 digits, bold sans font, blue
rubber-stamp ink) more or less centred and horizontal, possibly crossed by
the red carton print, blurred, at low resolution, with belt texture or other
blue clutter around it. A share of samples are *negatives* (label ""): clutter
only, or a stamp turned upside down / sideways (the reader tries every
orientation and only the upright one may read as text).

Output: the 2-channel network input (blueness, redness) and the label.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from behsard.recognition.neural.detect import to_net

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FONT_DIR = Path(__file__).resolve().parent.parent / "recognition" / "fonts"
LETTERS = ALPHABET[:26]
DIGITS = ALPHABET[26:]
RED_WORDS = ["Red", "Apple", "Re", "ed", "pple", "le", "R", "e", "Ap", "dA"]


@lru_cache(maxsize=None)
def _fonts() -> list[str]:
    return sorted(str(p) for p in FONT_DIR.glob("*") if p.suffix in (".ttf", ".otf"))


@lru_cache(maxsize=256)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def random_code(rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.85:
        n = 1 if rng.random() < 0.45 else 2
        return str(rng.choice(list(LETTERS))) + "".join(rng.choice(list(DIGITS), n))
    # other strings so every character is also learned out of its usual place
    n = int(rng.integers(1, 5))
    return "".join(rng.choice(list(ALPHABET), n))


def render_text(rng: np.random.Generator, text: str, size: int, font: str | None = None) -> np.ndarray:
    """Antialiased text mask (float32 0..1), tight box, with letter spacing."""
    f = _font(font or str(rng.choice(_fonts())), size)
    track = int(size * rng.uniform(-0.04, 0.22))
    widths = [max(1, int(f.getlength(ch))) for ch in text]
    W = sum(widths) + track * (len(text) - 1) + size
    H = int(size * 1.6)
    im = Image.new("L", (max(W, 4), H), 0)
    d = ImageDraw.Draw(im)
    x = size // 2
    for ch, w in zip(text, widths):
        d.text((x, size * 0.2), ch, font=f, fill=255)
        x += w + track
    m = np.asarray(im, np.float32) / 255.0
    ys, xs = np.nonzero(m > 0.1)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    return m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _ink(rng: np.random.Generator, m: np.ndarray) -> np.ndarray:
    """Rubber-stamp look: stroke width, uneven ink, gaps, faint prints."""
    h = m.shape[0]
    k = max(1, int(round(h * rng.uniform(0.0, 0.06))))
    if rng.random() < 0.3:
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    elif rng.random() < 0.3:
        m = cv2.erode(m, np.ones((k, k), np.uint8))
    noise = cv2.resize(rng.random((max(2, h // 6), max(2, m.shape[1] // 6))).astype(np.float32), m.shape[::-1])
    m = m * (1.0 - rng.uniform(0.0, 0.6) * noise)
    if rng.random() < 0.3:  # gaps: ink missing in spots
        holes = cv2.resize((rng.random((max(2, h // 4), max(2, m.shape[1] // 4))) < 0.15).astype(np.float32), m.shape[::-1])
        m = m * (1.0 - holes)
    return m * rng.uniform(0.45, 1.0)


def _warp(rng: np.random.Generator, img: np.ndarray, out_hw: tuple[int, int], center: tuple[float, float],
          angle: float, shear: float, sx: float) -> np.ndarray:
    h, w = out_hw
    cx, cy = center
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    A = R @ np.array([[sx, shear], [0, 1]], np.float32)
    ih, iw = img.shape[:2]
    t = np.array([cx, cy], np.float32) - A @ np.array([iw / 2, ih / 2], np.float32)
    M = np.hstack([A, t[:, None]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def _belt(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Dotted/dashed belt texture (blue on blue)."""
    out = np.zeros((h, w), np.float32)
    step = rng.uniform(4, 14)
    ang = rng.uniform(-60, 60)
    base = rng.uniform(0.25, 0.55)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.deg2rad(ang)
    u = xx * np.cos(a) + yy * np.sin(a)
    v = -xx * np.sin(a) + yy * np.cos(a)
    dots = ((np.mod(u, step) < step * 0.35) & (np.mod(v, step * 1.7) < step * 0.4)).astype(np.float32)
    out = base + 0.35 * dots
    return out


def _clutter(rng: np.random.Generator, h: int, w: int, blue: np.ndarray) -> None:
    """Blue things that are not a stamp: strokes, blobs, bars, highlights."""
    for _ in range(int(rng.integers(1, 4))):
        kind = rng.random()
        col = float(rng.uniform(0.3, 1.0))
        if kind < 0.35:  # stroke / curve
            pts = np.stack([rng.uniform(-0.2 * w, 1.2 * w, 4), rng.uniform(-0.2 * h, 1.2 * h, 4)], 1).astype(np.int32)
            cv2.polylines(blue, [pts], False, col, int(rng.integers(1, max(2, h // 6))))
        elif kind < 0.6:  # solid blob
            c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
            ax = (int(rng.uniform(2, w / 2)), int(rng.uniform(2, h / 1.5)))
            cv2.ellipse(blue, c, ax, float(rng.uniform(0, 180)), 0, 360, col, -1)
        elif kind < 0.8:  # bar (rail, edge)
            y = int(rng.uniform(0, h))
            cv2.line(blue, (0, y), (w, y + int(rng.uniform(-h / 3, h / 3))), col, int(rng.integers(2, max(3, h // 3))))
        else:  # partial character of a neighbouring text
            m = render_text(rng, str(rng.choice(list(ALPHABET))), int(h * rng.uniform(0.5, 1.0)))
            x = int(rng.choice([-m.shape[1] * 0.6, w - m.shape[1] * 0.4]))
            y = int(rng.uniform(0, max(1, h - m.shape[0])))
            _paste_max(blue, m * col, x, y)


def _paste_max(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    h, w = dst.shape
    sh, sw = src.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + sw), min(h, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    dst[y0:y1, x0:x1] = np.maximum(dst[y0:y1, x0:x1], src[y0 - y : y1 - y, x0 - x : x1 - x])


def _red_print(rng: np.random.Generator, h: int, w: int, th: int) -> np.ndarray:
    red = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 3))):
        word = str(rng.choice(RED_WORDS))
        m = render_text(rng, word, int(th * rng.uniform(0.9, 2.2)))
        m = _warp(rng, m, (m.shape[0] + 4, m.shape[1] + 4), ((m.shape[1] + 4) / 2, (m.shape[0] + 4) / 2),
                  rng.uniform(-15, 15), rng.uniform(-0.4, 0.1), 1.0)
        x = int(rng.uniform(-m.shape[1] * 0.5, w - m.shape[1] * 0.3))
        y = int(rng.uniform(-m.shape[0] * 0.3, h - m.shape[0] * 0.4))
        _paste_max(red, m * rng.uniform(0.5, 1.0), x, y)
    if rng.random() < 0.3:  # curve of the apple drawing
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.ellipse(red, c, (int(th * rng.uniform(0.5, 2)), int(th * rng.uniform(0.5, 2))), 0,
                    float(rng.uniform(0, 360)), float(rng.uniform(60, 300)), float(rng.uniform(0.5, 1)),
                    int(rng.integers(1, max(2, th // 5))))
    return red


def make_sample(rng: np.random.Generator, negative: bool | None = None) -> tuple[np.ndarray, str]:
    """One (2xHxW float32 network input, label) pair."""
    if negative is None:
        negative = rng.random() < 0.3
    th = int(rng.integers(36, 72))  # text height at render resolution
    text = random_code(rng)
    label = text
    mode = "text"
    if negative:
        r = rng.random()
        mode = "flip" if r < 0.3 else ("side" if r < 0.45 else "clutter")
        label = ""
    # partial stamp: one end cut by the carton edge / out of the crop
    cut = None
    if mode == "text" and len(text) >= 2 and rng.random() < 0.08:
        cut = "left" if rng.random() < 0.5 else "right"
        label = text[1:] if cut == "left" else text[:-1]
    m = _ink(rng, render_text(rng, text, th))
    mh, mw = m.shape
    # crop geometry: like detect.cut (text box + margins)
    H = int(mh * rng.uniform(1.35, 2.1))
    W = int(mw + mh * rng.uniform(0.3, 1.4))
    if mode == "side":
        H, W = W, H
    W = max(W, int(0.28 * 0 + H * 0.9))
    cx = W / 2 + rng.uniform(-0.08, 0.08) * W
    cy = H / 2 + rng.uniform(-0.12, 0.12) * H
    if cut == "left":
        cx -= mw * rng.uniform(0.25, 0.4)
    elif cut == "right":
        cx += mw * rng.uniform(0.25, 0.4)
    angle = rng.normal(0, 4)
    if mode == "flip":
        angle += 180
    elif mode == "side":
        angle += 90 if rng.random() < 0.5 else -90
    blue = np.zeros((H, W), np.float32)
    if mode != "clutter":
        t = _warp(rng, m, (H, W), (cx, cy), angle, rng.uniform(-0.25, 0.25), rng.uniform(0.7, 1.15))
        blue = np.maximum(blue, t)
    # background blueness
    bg = rng.uniform(0.0, 0.15) + rng.normal(0, rng.uniform(0.005, 0.04), (H, W)).astype(np.float32)
    if rng.random() < 0.5:
        gx = np.linspace(0, rng.uniform(-0.1, 0.1), W, dtype=np.float32)
        bg = bg + gx[None, :]
    if rng.random() < (0.25 if mode != "clutter" else 0.5):
        belt = _belt(rng, H, W)
        region = np.zeros((H, W), np.float32)
        if rng.random() < 0.5:
            region[int(rng.uniform(0.3, 1.0) * H) :, :] = 1
        else:
            region[:, : int(rng.uniform(0.1, 0.5) * W)] = 1
        if mode == "clutter":
            region[:] = 1 if rng.random() < 0.5 else region
        bg = np.maximum(bg, belt * region)
    if rng.random() < (0.3 if mode != "clutter" else 0.9):
        _clutter(rng, H, W, blue)
    # red print crossing the stamp: hides part of the blue strokes
    red = np.zeros((H, W), np.float32)
    if rng.random() < 0.55:
        red = _red_print(rng, H, W, th)
        hide = rng.uniform(0.2, 0.85)
        blue = blue * (1.0 - hide * np.clip(red * 1.3, 0, 1))
    blue = np.maximum(blue, bg)
    # optics: blur, motion, low resolution, noise
    sig = rng.uniform(0, 0.08) * th
    if sig > 0.3:
        blue = cv2.GaussianBlur(blue, (0, 0), sig)
        red = cv2.GaussianBlur(red, (0, 0), sig)
    if rng.random() < 0.25:
        k = int(rng.uniform(2, 0.35 * th))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), float(rng.uniform(-30, 30)), 1), (k, k))
        ker /= max(ker.sum(), 1e-6)
        blue = cv2.filter2D(blue, -1, ker)
        red = cv2.filter2D(red, -1, ker)
    low = rng.uniform(7, 26) / th  # effective character height in camera pixels
    if low < 1:
        sz = (max(2, int(W * low)), max(2, int(H * low)))
        blue = cv2.resize(cv2.resize(blue, sz, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        red = cv2.resize(cv2.resize(red, sz, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    blue = np.clip(blue * rng.uniform(0.6, 1.0) + rng.normal(0, rng.uniform(0.0, 0.04), blue.shape), 0, 1).astype(np.float32)
    red = np.clip(red + rng.normal(0, 0.02, red.shape), 0, 1).astype(np.float32)
    return to_net(blue, red, 0), label


def preview(path: str, n: int = 48, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(n):
        x, lab = make_sample(rng)
        im = np.zeros((40, 96, 3), np.uint8)
        im[:32, :, 0] = (x[0] * 255).astype(np.uint8)
        im[:32, :, 2] = (x[1] * 255).astype(np.uint8)
        im[:32, :, 1] = (x[0] * 120).astype(np.uint8)
        cv2.putText(im, lab or "-", (2, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        tiles.append(cv2.resize(im, (192, 80), interpolation=cv2.INTER_NEAREST))
    tiles += [np.zeros_like(tiles[0])] * ((-len(tiles)) % 6)
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]))
