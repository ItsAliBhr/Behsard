"""StampNet reader v4: CTC scoring, detector, and (if the model is present) reading."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from behsard.recognition.neural.detect import Detector, to_net
from behsard.recognition.neural.reader import ALPHABET, MODEL_PATH, StampReader, ctc_logprob, log_softmax, score_codes


def test_ctc_logprob_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    # restrict to 3 symbols (blank, A, 2) so brute force stays small
    sub = log_softmax(rng.normal(size=(5, 3)), axis=1)
    lp = np.full((5, len(ALPHABET) + 1), -1e9)
    lp[:, 0] = sub[:, 0]
    lp[:, ALPHABET.index("A") + 1] = sub[:, 1]
    lp[:, ALPHABET.index("2") + 1] = sub[:, 2]
    small = lp[:, [0, ALPHABET.index("A") + 1, ALPHABET.index("2") + 1]]
    for code in ("A", "A2", "A22", "2A"):
        mapped = "".join({"A": "A", "2": "2"}[c] for c in code)
        b = _brute_small(small, code)
        assert ctc_logprob(lp, mapped) == pytest.approx(b, abs=1e-6)


def _brute_small(lp: np.ndarray, code: str) -> float:
    idx = {"A": 1, "2": 2}
    lab = [idx[c] for c in code]
    total = -np.inf
    for path in itertools.product(range(3), repeat=lp.shape[0]):
        out, prev = [], 0
        for k in path:
            if k != prev and k != 0:
                out.append(k)
            prev = k
        if out == lab:
            total = np.logaddexp(total, sum(lp[t, k] for t, k in enumerate(path)))
    return float(total)


def test_score_codes_prefers_the_written_code() -> None:
    T = 24
    lp = np.full((T, len(ALPHABET) + 1), np.log(1e-4))
    lp[:, 0] = np.log(0.99)
    lp[8, :] = np.log(1e-4)
    lp[8, ALPHABET.index("A") + 1] = np.log(0.99)
    lp[12, :] = np.log(1e-4)
    lp[12, ALPHABET.index("2") + 1] = np.log(0.99)
    lp = log_softmax(lp, axis=1)
    post, free, _ = score_codes(lp, ["A2", "A24", "A3"])
    assert free == "A2" and post["A2"] > 0.9 and post["A24"] < 0.1


def _frame_with_stamp(text: str = "A24") -> np.ndarray:
    img = np.full((900, 1600, 3), (205, 205, 210), np.uint8)
    cv2.rectangle(img, (500, 300), (1100, 700), (235, 235, 240), -1)  # carton face
    cv2.putText(img, text, (620, 520), cv2.FONT_HERSHEY_DUPLEX, 4.0, (170, 60, 20), 9)  # blue ink (BGR)
    return img


def test_detector_finds_blue_text_and_learns_static_blue() -> None:
    det = Detector(learn_background=False)
    c = det.find(_frame_with_stamp())
    assert c and 600 < c[0].center[0] < 1000 and c[0].crops[0][1].shape == (2, 32, 96)
    # a blue thing that never moves becomes background
    det2 = Detector()
    img = _frame_with_stamp()
    for _ in range(3):
        det2.find(img)
    assert det2.find(img) == []


def test_to_net_shapes_and_range() -> None:
    x = to_net(np.random.rand(40, 200).astype(np.float32), np.zeros((40, 200), np.float32), 90)
    assert x.shape == (2, 32, 96) and 0 <= x.min() and x.max() <= 1


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
def test_reader_reads_a_clean_stamp() -> None:
    r = StampReader(learn_background=False)
    spots = r.read(_frame_with_stamp("A24"), ["A2", "A24", "A3"])
    assert spots and spots[0].code == "A24"
