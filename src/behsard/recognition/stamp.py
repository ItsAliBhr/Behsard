"""StampRecognizer v1.

Pipeline per image:
    ink map (relative darkness/blueness + HSV blue) -> character-sized
    components -> 3-character candidate regions -> crop along the region's
    main axis -> rotation search (axis, +180, +-90 for squarish regions) ->
    binarise -> two closed-set readers:
        * Tesseract (whitelist A-Z0-9, single line) + fuzzy match
        * glyph templates (per-position letter/digit correlation)
    -> combined per-stamp score over all regions, rotations and images ->
    confidence; below threshold -> manual review.

Tesseract is the expensive step (one process per call), so it only runs on
the few variants the cheap glyph reader ranks highest.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract

from behsard.config import RecognitionConfig
from behsard.recognition.base import Result
from behsard.recognition.glyphs import GlyphScorer
from behsard.recognition.ink import (
    InkParams, Region, _iou, blue_hue_map, blue_ink_map, carton_map, ink_map, propose_regions,
)
from behsard.recognition.match import clean, match_scores
from behsard.recognition.registry import register

# Tesseract's OpenMP threading only adds overhead on tiny line images and
# makes parallel workers fight for cores.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
TESS_CONFIG = (
    f"--psm 7 --oem 1 -c tessedit_char_whitelist={WHITELIST} "
    "-c load_system_dawg=0 -c load_freq_dawg=0"
)
TEXT_H = 40  # target character height for OCR, px
# Binarisation threshold relative to Otsu (< 1 keeps thin/faint strokes).
BIN_FACTOR = 0.75


@dataclass
class Reading:
    image_index: int
    region_index: int
    angle: float
    line: np.ndarray  # binarised line, black on white
    crop: np.ndarray  # colour crop, rotated upright
    region_score: float
    glyph_text: str = ""
    glyph_pos: list[dict[str, float]] = field(default_factory=list)
    glyph_pos2: list[dict[str, float]] | None = None  # two-glyph reading (single-digit codes)
    glyph_best: float = 0.0
    text: str = ""  # Tesseract text ("" if not run / nothing read)
    ocr_conf: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    pos: tuple[float, float] = (0.5, 0.5)  # region centre, fractions of the image
    size: float = 0.0  # character height, fraction of the image width
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # region box in the work image
    texture: float = 0.0  # background_texture() around the region (busy = not a carton face)


@dataclass
class Spot:
    """One stamp candidate found in a single frame (see ``StampRecognizer.spot``)."""

    code: str  # best matching active stamp
    accepted: bool  # confident enough to credit on its own
    confidence: float
    pos: tuple[float, float]
    size: float
    result: Result


def rotated_crop(
    img: np.ndarray, strength: np.ndarray, region: Region, angle: float, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate so the region's text line is horizontal; return (colour, strength) crops."""
    (cx, cy), _, _ = cv2.minAreaRect(region.points.astype(np.float32))
    pts = region.points.astype(np.float32)
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rp = pts @ M[:, :2].T + M[:, 2]
    x0, y0 = rp.min(axis=0)
    x1, y1 = rp.max(axis=0)
    m = margin * region.char_h
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w, h = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    M[0, 2] -= x0
    M[1, 2] -= y0
    colour = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    st = cv2.warpAffine(strength, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return colour, st


def binarise(strength: np.ndarray, char_h: float) -> np.ndarray:
    """Ink strength crop -> black text on white at ~TEXT_H character height."""
    s = np.clip(strength.astype(np.float32), 0, None)
    scale = TEXT_H / max(char_h, 1.0)
    s = cv2.resize(s, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hi = float(np.percentile(s, 99)) or 1.0
    u8 = np.clip(s / hi * 255, 0, 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (3, 3), 0)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, bw = cv2.threshold(u8, BIN_FACTOR * otsu, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    out = 255 - bw
    return cv2.copyMakeBorder(out, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255)


def background_texture(colour: np.ndarray, strength: np.ndarray, char_h: float) -> float:
    """Median gradient of the surface around the ink (0 = smooth).

    A stamp sits on a smooth carton face; rollers, crate mesh, clothing and
    print give a busy background. Measured at a fixed character height so
    near and far stamps compare.
    """
    if colour.size == 0 or strength.size == 0:
        return 0.0
    sc = 32.0 / max(char_h, 1.0)
    g = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    st = cv2.resize(strength.astype(np.float32), (g.shape[1], g.shape[0]))
    hi = float(np.percentile(st, 99)) or 1.0
    u8 = np.clip(st / hi * 255, 0, 255).astype(np.uint8)
    _, ink = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.dilate(ink, np.ones((7, 7), np.uint8))
    gf = g.astype(np.float32)
    grad = np.abs(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))
    bg = grad[ink == 0]
    return float(np.median(bg)) if bg.size > 20 else 0.0


TEXTURE_OK = 16.0  # carton faces measured 4-10 (white and printed cartons)
TEXTURE_BAD = 46.0  # rollers / crate mesh: 30-100


def texture_factor(texture: float) -> float:
    return float(np.clip(1.0 - 0.7 * (texture - TEXTURE_OK) / (TEXTURE_BAD - TEXTURE_OK), 0.3, 1.0))


def base_angles(region: Region) -> list[float]:
    """Rotations that make the region's long axis horizontal (+ flips)."""
    _, (rw, rh), a = cv2.minAreaRect(region.points.astype(np.float32))
    base = a if rw >= rh else a - 90.0
    long_, short = max(rw, rh), max(1.0, min(rw, rh))
    angles = [base, base + 180.0]
    if long_ / short < 1.7:  # squarish: text direction ambiguous
        angles += [base + 90.0, base - 90.0]
    return angles


def glyph_norm(ncc: float) -> float:
    """Map glyph correlation to 0..1 (0.45 ~ random glyph, 0.9 ~ clean match)."""
    return float(np.clip((ncc - 0.45) / 0.45, 0.0, 1.0))


class StampRecognizer:
    name = "stamp"

    def __init__(
        self,
        cfg: RecognitionConfig | None = None,
        ink: InkParams | None = None,
        tesseract_top_k: int = 4,
        use_tesseract: bool = True,
        use_glyphs: bool = True,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        early_accept: float = 0.8,
        tess_min_glyph: float = 0.6,
        load_templates: bool = True,
        time_budget: float = 2.5,
    ) -> None:
        self.cfg = cfg or RecognitionConfig()
        self.early_accept = early_accept
        self.time_budget = time_budget  # seconds per carton (0 = no limit)
        # skip Tesseract on variants where the glyph reader sees nothing
        # stamp-like (saves ~150 ms per call on unstamped cartons)
        self.tess_min_glyph = tess_min_glyph
        self.ink = ink or InkParams()
        self.tesseract_top_k = tesseract_top_k
        self.spot_tess_k = 1  # Tesseract lines per stamp-like region in spot()
        self.spot_ocr_min = 0.2  # ... a region is stamp-like from this glyph-only confidence
        self._short_codes = False  # any single-digit code (A5) among the active ones
        self.use_tesseract = use_tesseract
        self.use_glyphs = use_glyphs
        wt, wg, ww = weights
        if not use_tesseract:
            wt = 0.0
        if not use_glyphs:
            wg = ww = 0.0
        total = wt + wg + ww
        # weights of (tesseract, per-glyph, whole-code) evidence
        self.weights = (wt / total, wg / total, ww / total)
        from behsard.recognition.glyphs import load_learned

        # learned templates from real crops (file from `behsard rebuild-templates`);
        # load_templates=False keeps whatever is in memory (tuning script)
        self.learned_templates = load_learned(self.cfg.templates_path) if load_templates else -1
        self.glyphs = GlyphScorer()
        from behsard.runtime import configure_tesseract

        bundled = configure_tesseract() if self.cfg.tesseract_cmd == "tesseract" else None
        cmd = bundled or shutil.which(self.cfg.tesseract_cmd) or self.cfg.tesseract_cmd
        pytesseract.pytesseract.tesseract_cmd = cmd

    # ---- public --------------------------------------------------------
    def recognize(self, images: Sequence[np.ndarray], active_stamps: Sequence[str]) -> Result:
        """Read images in order; stop early once the answer is confident.

        Callers should interleave views (left, right, left, ...) so the side
        carrying the stamp is reached early.
        """
        active = [s.strip().upper() for s in active_stamps]
        self._short_codes = any(len(c) == 2 for c in active)
        readings: list[Reading] = []
        result = Result(stamp=None, confidence=0.0)
        t0 = time.perf_counter()
        for i, img in enumerate(images):
            # general ink first (as tuned on kraft cartons); the strict
            # blue-ink candidates only when that did not settle it, so blue
            # clutter cannot spoil a clear read
            ink_reads = self.read_image(img, i, source="ink")
            readings.extend(ink_reads)
            result = self.decide(readings, active)
            if result.stamp is None:
                readings.extend(self.read_image(img, i, source="blue", skip=[r.box for r in ink_reads]))
                both = self.decide_best(readings, active)
                if both.stamp is not None:
                    result = both
            if result.stamp is not None and result.confidence >= self.early_accept and i + 1 < len(images):
                break
            # live latency guard: decide with what has been read so far
            if self.time_budget and time.perf_counter() - t0 > self.time_budget:
                break
        return result

    # ---- steps ---------------------------------------------------------
    def read_image(
        self, img: np.ndarray, image_index: int = 0, source: str = "all",
        skip: Sequence[tuple[int, int, int, int]] = (),
        tess_k: int | None = None,
    ) -> list[Reading]:
        """Read every candidate region. ``source``: "all", "blue" (strict
        blue-ink candidates) or "ink" (general ink map); regions overlapping
        a box in ``skip`` (already read) are left out; "auto" = blue first,
        general ink only when blue found nothing convincing."""
        img = self._resize(img)
        # 1) strictly blue ink: stamps on white/printed cartons, where the
        #    general ink map below also marks print, people and machinery
        cands: list[tuple[Region, np.ndarray]] = []
        seen = list(skip)
        bmask, bstrength = blue_ink_map(img) if source != "ink" else (None, None)
        #    ranked two ways (isolated ink first, then plain ink score) so
        #    belt mesh or blue clothing cannot take every slot
        cmap = carton_map(img) if bmask is not None else None
        for iso in (True, False) if bmask is not None and self.cfg.blue_regions > 0 else ():
            for r in propose_regions(
                bmask, bstrength, max_regions=self.cfg.blue_regions, isolate=iso, strict=True, carton=cmap
            ):
                if r.score < self.cfg.blue_min_score:
                    break  # ranked: the rest is clutter
                if not any(_iou(r.box, b) > 0.5 for b in seen):
                    cands.append((r, bstrength))
                    seen.append(r.box)
        # "auto" (live): the general ink map only when no convincing blue
        # stamp candidate was found (white cartons: it adds only clutter)
        if source == "auto" and any(r.score >= self.cfg.blue_confident for r, _ in cands):
            source = "blue"
        # 2) general ink (darker + less yellow than the carton): navy/grey
        #    looking ink on kraft
        if source != "blue":
            mask, strength = ink_map(img, self.ink)
            for r in propose_regions(
                mask, strength, max_regions=self.cfg.max_regions,
                blue=blue_hue_map(img) if self.cfg.blue_boost else None,
            ):
                if not any(_iou(r.box, b) > 0.5 for b in seen):
                    cands.append((r, strength))
                    seen.append(r.box)
        readings: list[Reading] = []
        for ri, (region, smap) in enumerate(cands):
            tex = -1.0
            for angle in base_angles(region):
                colour, st = rotated_crop(img, smap, region, angle, margin=0.35)
                if st.size == 0 or min(st.shape) < 4:
                    continue
                r = Reading(
                    image_index, ri, angle % 360, binarise(st, region.char_h), colour, region.score
                )
                bx, by, bw, bh = region.box
                r.pos = ((bx + bw / 2) / img.shape[1], (by + bh / 2) / img.shape[0])
                r.size = region.char_h / img.shape[1]
                r.box = region.box
                if tex < 0:
                    tex = background_texture(colour, st, region.char_h)
                r.texture = tex
                r.glyph_text, r.glyph_pos = self.glyphs.read(r.line)
                if r.glyph_pos:
                    r.glyph_best = float(np.mean([max(p.values()) for p in r.glyph_pos]))
                if self._short_codes:
                    t2, r.glyph_pos2 = self.glyphs.read(r.line, 2)
                    if r.glyph_pos2:
                        b2 = float(np.mean([max(p.values()) for p in r.glyph_pos2]))
                        if b2 > r.glyph_best:
                            r.glyph_best, r.glyph_text = b2, t2
                readings.append(r)
        if self.use_tesseract and readings:
            order = sorted(
                readings, key=lambda r: (r.glyph_best, r.region_score), reverse=True
            )
            k = self.tesseract_top_k if tess_k is None else tess_k
            for r in order[:k] if self.use_glyphs else order:
                if self.use_glyphs and r.glyph_best < self.tess_min_glyph:
                    continue
                r.text, r.ocr_conf = self._ocr_line(r.line)
        return readings

    def spot(self, img: np.ndarray, active_stamps: Sequence[str]) -> list[Spot]:
        """All stamp candidates in one frame, decided region by region.

        Unlike :meth:`recognize` (one answer per carton) this returns every
        region with a best guess, so several stamped cartons in view are all
        reported; the caller tracks them over time.
        """
        active = [s.strip().upper() for s in active_stamps]
        if not active:
            return []
        self._short_codes = any(len(c) == 2 for c in active)
        by_region: dict[int, list[Reading]] = {}
        # live: Tesseract (a process start, ~0.1-0.3 s each) only on regions
        # the glyph reader already finds stamp-like, to confirm them
        for r in self.read_image(img, 0, source="auto", tess_k=0):
            by_region.setdefault(r.region_index, []).append(r)
        out = []
        for rs in by_region.values():
            res = self.decide(rs, active)
            if res.best_guess is None:
                continue
            if self.use_tesseract and res.confidence >= self.spot_ocr_min:
                for r in sorted(rs, key=lambda r: r.glyph_best, reverse=True)[: self.spot_tess_k]:
                    if not r.text:
                        r.text, r.ocr_conf = self._ocr_line(r.line)
                res = self.decide(rs, active)
            out.append(
                Spot(res.best_guess, res.stamp is not None, res.confidence, rs[0].pos, rs[0].size, res)
            )
        return out

    def decide_best(self, readings: list[Reading], active: Sequence[str]) -> Result:
        """Pooled decision, unless one region alone is clearly a stamp.

        Pooling every region lets clutter elsewhere in the frame (belt,
        clothing, print) eat the margin of a clearly read stamp; a region
        accepted on its own is trusted when no other region is accepted as
        a different code.
        """
        pooled = self.decide(readings, active)
        if pooled.stamp is not None:
            return pooled
        groups: dict[tuple[int, tuple[int, int, int, int]], list[Reading]] = {}
        for r in readings:
            groups.setdefault((r.image_index, r.box), []).append(r)
        if len(groups) < 2:
            return pooled
        acc = [res for rs in groups.values() if (res := self.decide(rs, active)).stamp is not None]
        if acc and len({a.stamp for a in acc}) == 1:
            return max(acc, key=lambda a: a.confidence)
        return pooled

    def score_reading(self, r: Reading, active: Sequence[str]) -> dict[str, float]:
        tess = match_scores([r.text], active) if r.text else {c: 0.0 for c in active}
        tw = 0.55 + 0.45 * r.ocr_conf
        wt, wg, ww = self.weights
        glyph = GlyphScorer.code_scores(r.glyph_pos, active, r.glyph_pos2) if wg else {}
        whole = GlyphScorer.whole_code_scores(r.line, active) if ww else {}
        # busy background (rollers, crate mesh, clothing): not a carton face
        f = texture_factor(r.texture)
        return {
            c: f * (
                wt * tess[c] * tw
                + wg * glyph_norm(glyph.get(c, 0.0))
                + ww * glyph_norm(whole.get(c, 0.0))
            )
            for c in active
        }

    def decide(self, readings: list[Reading], active: Sequence[str]) -> Result:
        if not readings or not active:
            return Result(stamp=None, confidence=0.0)
        per_code: dict[str, float] = {c: 0.0 for c in active}
        support: dict[str, set[int]] = {c: set() for c in active}
        best_for: dict[str, Reading] = {}
        for r in readings:
            r.scores = self.score_reading(r, active)
            for code, s in r.scores.items():
                if s >= 0.6:
                    support[code].add(r.image_index)
                if s > per_code[code]:
                    per_code[code] = s
                    best_for[code] = r
        # agreement across several images of the same carton adds confidence
        for code in active:
            extra = max(0, len(support[code]) - 1)
            # not capped: capping at 1.0 makes several codes tie
            per_code[code] = per_code[code] + 0.05 * min(extra, 3)
        ranked = sorted(per_code.items(), key=lambda kv: kv[1], reverse=True)
        best_code, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best - second
        confidence = float(np.clip(0.75 * best + 0.75 * margin, 0.0, 1.0))
        top = best_for.get(best_code) or max(readings, key=lambda r: r.region_score)
        accepted = confidence >= self.cfg.accept_threshold and margin >= self.cfg.min_margin
        raw = top.text or top.glyph_text
        return Result(
            stamp=best_code if accepted else None,
            confidence=round(confidence, 4),
            crop=top.crop,
            raw_text=raw,
            scores={k: round(v, 4) for k, v in ranked[:5]},
            best_guess=best_code if best > 0 else None,
            image_index=top.image_index,
        )

    # ---- helpers -------------------------------------------------------
    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        s = self.cfg.work_max_side / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return img

    def _ocr_line(self, image: np.ndarray) -> tuple[str, float]:
        data = pytesseract.image_to_data(
            image, config=TESS_CONFIG, output_type=pytesseract.Output.DICT
        )
        words, confs = [], []
        for i, word in enumerate(data["text"]):
            word = clean(word or "")
            if word:
                words.append(word)
                confs.append(max(0.0, float(data["conf"][i])) / 100.0)
        return "".join(words), float(np.mean(confs)) if confs else 0.0


register("stamp", lambda cfg: StampRecognizer(cfg))
register("stamp-tesseract", lambda cfg: StampRecognizer(cfg, use_glyphs=False))
register("stamp-glyphs", lambda cfg: StampRecognizer(cfg, use_tesseract=False))
for _name, _w in {"w-pos": (0, 1, 0), "w-whole": (0, 0, 1), "w-tp": (0.5, 0.5, 0), "w-tw": (0.5, 0, 0.5), "w-eq": (1, 1, 1)}.items():
    register(f"stamp-{_name}", lambda cfg, _w=_w: StampRecognizer(cfg, use_tesseract=_w[0] > 0, weights=_w))
