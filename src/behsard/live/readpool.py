"""Parallel stamp reading on all CPU cores.

Reading one 3200x1800 frame takes ~0.3-0.5 s of mostly single-threaded
Python/OpenCV work, so one core reads ~2-3 frames/s. The pool runs a
:class:`StampRecognizer` in each of N worker processes; the spotter
submits frames and applies the results in order, so N cores read ~N times
as many frames. Shared by all cameras.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

_REC: Any = None


def _init(rec_cfg: dict[str, Any]) -> None:
    global _REC
    from behsard.config import RecognitionConfig
    from behsard.recognition.stamp import StampRecognizer

    _REC = StampRecognizer(RecognitionConfig(**rec_cfg))


def _spot(img: np.ndarray, active: Sequence[str]) -> list[Any]:
    return list(_REC.spot(img, active))


def default_workers() -> int:
    """Leave one core for video decoding, the web server and the OS."""
    return max(1, min(8, (os.cpu_count() or 2) - 1))


class ReadPool:
    def __init__(self, rec_cfg: Any, workers: int = 0) -> None:
        self.workers = workers or default_workers()
        self._ex = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init,
            initargs=(asdict(rec_cfg),),
        )
        log.info("stamp read pool: %d worker processes", self.workers)

    def submit(self, img: np.ndarray, active: Sequence[str]) -> Future[list[Any]]:
        return self._ex.submit(_spot, img, list(active))

    def shutdown(self) -> None:
        self._ex.shutdown(wait=False, cancel_futures=True)
