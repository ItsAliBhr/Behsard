"""LiveService: cameras -> tracking -> L/R merge -> recognition -> DB, in real time.

Threads:
* one :class:`CameraReader` per camera (network/file I/O, reconnects);
* one :class:`CameraWorker` per camera (tracking, bounded queue);
* one recognition thread (Tesseract is the slow part; cartons arrive every
  1.5-3 s per conveyor, so one thread keeps up);
* one housekeeping thread that releases unpaired sightings after the pairing
  window and checks recordings' disk space.

Every carton is written to the DB and disk by ``Pipeline.process_carton``
as soon as it is recognised, so closing the app or losing a camera loses at
most the carton currently in view.
"""

from __future__ import annotations

import logging
from datetime import datetime
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from behsard.config import Config
from behsard.core.models import CartonEvent, CartonStatus
from behsard.core.repository import Repository
from behsard.core.services import ShiftService, normalize_stamp_code
from behsard.live.reader import CameraReader, redact, rtsp_url
from behsard.live.recorder import Recorder
from behsard.live.worker import CameraWorker
from behsard.recognition.base import Recognizer
from behsard.tracking.pipeline import Pipeline
from behsard.tracking.spotter import SpotterParams, StampSpotter
from behsard.tracking.tracker import CartonSighting, TrackerParams

log = logging.getLogger(__name__)

HOLD_GRACE_S = 3.0  # extra wait for the other side's sighting


def camera_url(cam: dict[str, Any]) -> str:
    """URL for a camera entry: explicit ``url`` (RTSP or video file) or host."""
    if cam.get("url"):
        return str(cam["url"])
    return rtsp_url(
        str(cam.get("host", "")),
        str(cam.get("user", "")),
        str(cam.get("password", "")),
        str(cam.get("channel", "101")),
        int(cam.get("port", 554)),
    )


def tracker_params(cfg: Config, cam: dict[str, Any]) -> TrackerParams:
    t = cfg.tracking
    roi = cam.get("roi") or t.roi
    return TrackerParams(
        roi=tuple(float(v) for v in roi),  # type: ignore[arg-type]
        work_width=t.work_width,
        edge_k=t.edge_k,
        edge_rel=t.edge_rel,
        min_carton_frac=t.min_carton_frac,
        max_carton_frac=t.max_carton_frac,
        frames_per_sighting=t.frames_per_sighting,
        store_max_side=t.store_max_side,
    )


@dataclass
class _Held:
    sighting: CartonSighting
    arrived: float  # wall clock


@dataclass
class LiveCamera:
    cfg: dict[str, Any]
    reader: CameraReader
    worker: CameraWorker
    replay: bool = False
    recorder: Recorder | None = None

    @property
    def id(self) -> str:
        return str(self.cfg["id"])


@dataclass
class RecentEvent:
    event_id: int
    camera_ids: list[str]
    conveyor_id: int
    label: str
    confidence: float
    status: str
    mode: str
    at: float
    latency_s: float  # carton left the counting line -> event stored


@dataclass
class LiveStats:
    cartons: int = 0
    by_stamp: Counter[str] = field(default_factory=Counter)
    pending: int = 0


class LiveService:
    def __init__(
        self,
        cfg: Config,
        repo: Repository,
        recognizer: Recognizer,
        on_event: Callable[[CartonEvent], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo = repo
        self.pipeline = Pipeline(
            repo,
            recognizer,
            cfg.media_dir,
            pair_window_s=cfg.tracking.pair_window_s,
        )
        self.shifts = ShiftService(repo)
        self.cameras: dict[str, LiveCamera] = {}
        self.on_event = on_event
        self.recent: deque[RecentEvent] = deque(maxlen=200)
        self.session = LiveStats()  # since start (all modes)
        self._pool: Any = None  # parallel stamp readers (created on first stamps-mode camera)
        self._held: dict[int, list[_Held]] = {}
        self._held_lock = threading.Lock()
        self._rec_q: queue.Queue[tuple[int, CartonSighting | None, CartonSighting | None]] = queue.Queue()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.started = False

    # ---- lifecycle -----------------------------------------------------
    def start(self) -> None:
        if self.started:
            return
        self._stop.clear()
        for target, name in ((self._recognition_loop, "recognition"), (self._housekeeping, "housekeeping")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        for cam in self.cfg.cameras:
            if cam.get("enabled", True):
                self.start_camera(cam)
        self.started = True

    def stop(self) -> None:
        for cid in list(self.cameras):
            self.stop_camera(cid)
        # flush cartons that are waiting for their partner, then let the
        # recognition thread finish the queue so nothing is lost on exit
        self._flush_held(force=True)
        deadline = time.time() + 30
        while not self._rec_q.empty() and time.time() < deadline:
            time.sleep(0.05)
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        self._threads.clear()
        self.started = False

    def start_camera(self, cam: dict[str, Any], replay: bool = False) -> LiveCamera:
        cid = str(cam["id"])
        if cid in self.cameras:
            self.stop_camera(cid)
        mode = str(cam.get("mode", self.cfg.tracking.mode))
        spotter = None
        rec = self.pipeline.recognizer
        fast = hasattr(rec, "for_camera")  # stampnet: per-camera state, fast enough in-thread
        if mode == "stamps" and hasattr(rec, "spot"):
            t = self.cfg.tracking
            roi = tuple(float(v) for v in (cam.get("roi") or t.roi))
            spot = rec.for_camera(cid).spot if fast else rec.spot
            spotter = StampSpotter(
                cid, spot, lambda ts, cam=cam: self.active_codes(cam, ts),
                SpotterParams(
                    roi=roi, interval_s=t.spot_interval_s if fast else max(0.25, t.spot_interval_s),
                    gap_s=t.spot_gap_s, solid_conf=t.spot_solid_conf if fast else 0.6,
                    burst_interval_s=t.spot_burst_interval_s if fast else 0.0,
                    osd_mask=tuple(tuple(float(v) for v in m) for m in t.osd_mask),  # type: ignore[misc]
                ),  # type: ignore[arg-type]
            )
        if spotter is not None and not fast:
            pool = self._read_pool()
            if pool is not None:
                spotter.pool = pool
                spotter.max_inflight = pool.workers
        worker = CameraWorker(
            cid, str(cam.get("side", "L")).upper(), int(cam.get("conveyor_id", 1)),
            tracker_params(self.cfg, cam), self._on_sighting, spotter=spotter,
            # replay "every frame": nothing dropped, runs as fast as this PC can
            lossless=replay and not bool(cam.get("realtime", False)),
        )
        url = camera_url(cam)
        reader = CameraReader(
            cid, url, worker.submit,
            # stampnet bursts to every frame while a stamp is in view
            process_fps=float(cam.get("process_fps", max(20.0, self.cfg.tracking.process_fps) if fast else self.cfg.tracking.process_fps)),
            loop=bool(cam.get("loop", not replay)),
            # replay: like a live camera ("realtime") or every frame, on the
            # video's clock either way
            realtime=bool(cam.get("realtime", not replay)),
            speed=float(cam.get("speed", 1.0)),
            video_clock=replay,
            hw_decode=self.cfg.live.hw_decode,
        )
        worker.source_done = lambda: reader.health.state == "finished"
        lc = LiveCamera(cam, reader, worker, replay=replay)
        if cam.get("record") and url.startswith("rtsp"):
            lc.recorder = Recorder(
                cid, url, self.cfg.resolve(self.cfg.live.record_dir),
                self.cfg.live.segment_minutes, self.cfg.live.min_free_gb,
            )
            lc.recorder.start()
        worker.start()
        reader.start()
        self.cameras[cid] = lc
        log.info("camera %s started: %s", cid, redact(url))
        return lc

    def _read_pool(self) -> Any:
        """Shared process pool for stamp reading (None = read in the camera thread)."""
        n = int(self.cfg.live.read_workers)
        if n == 1:
            return None
        if self._pool is None:
            from behsard.live.readpool import ReadPool

            try:
                self._pool = ReadPool(self.cfg.recognition, n)
            except Exception:
                log.exception("parallel readers unavailable; reading in the camera thread")
                self.cfg.live.read_workers = 1
                return None
        return self._pool

    def stop_camera(self, camera_id: str) -> None:
        lc = self.cameras.pop(camera_id, None)
        if lc is None:
            return
        lc.reader.stop()
        lc.reader.join(timeout=10)
        # let the worker drain its queue before stopping
        deadline = time.time() + 5
        while not lc.worker.q.empty() and time.time() < deadline:
            time.sleep(0.02)
        lc.worker.stop()
        lc.worker.join(timeout=5)
        if lc.recorder:
            lc.recorder.stop()

    def set_recording(self, camera_id: str, on: bool) -> bool:
        lc = self.cameras.get(camera_id)
        if lc is None:
            return False
        url = camera_url(lc.cfg)
        if on and lc.recorder is None and url.startswith("rtsp"):
            lc.recorder = Recorder(
                camera_id, url, self.cfg.resolve(self.cfg.live.record_dir),
                self.cfg.live.segment_minutes, self.cfg.live.min_free_gb,
            )
            lc.recorder.start()
        elif not on and lc.recorder is not None:
            lc.recorder.stop()
            lc.recorder = None
        lc.cfg["record"] = on
        return True

    # ---- sightings -> cartons -----------------------------------------
    def _on_sighting(self, s: CartonSighting) -> None:
        conveyor = int(s.meta.get("conveyor_id", 1))
        side = s.meta.get("side")
        if s.result is not None:
            # stamps mode: a stamp is on one side only, nothing to pair
            self._rec_q.put((conveyor, s, None) if side != "R" else (conveyor, None, s))
            return
        window = self.cfg.tracking.pair_window_s
        with self._held_lock:
            held = self._held.setdefault(conveyor, [])
            partner = None
            for h in held:
                if h.sighting.meta.get("side") != side and abs(
                    (h.sighting.ts - s.ts).total_seconds()
                ) <= window:
                    if partner is None or abs((h.sighting.ts - s.ts).total_seconds()) < abs(
                        (partner.sighting.ts - s.ts).total_seconds()
                    ):
                        partner = h
            if partner is not None:
                held.remove(partner)
                pair = (partner.sighting, s) if side == "R" else (s, partner.sighting)
                self._rec_q.put((conveyor, pair[0], pair[1]))
                return
            # single-camera conveyor: no partner will ever come
            sides = {
                str(c.cfg.get("side", "L")).upper()
                for c in self.cameras.values()
                if int(c.cfg.get("conveyor_id", 1)) == conveyor
            }
            if len(sides) < 2:
                self._rec_q.put((conveyor, s, None) if side != "R" else (conveyor, None, s))
                return
            held.append(_Held(s, time.time()))

    def _flush_held(self, force: bool = False) -> None:
        window = self.cfg.tracking.pair_window_s
        now = time.time()
        with self._held_lock:
            for conveyor, held in self._held.items():
                for h in list(held):
                    # wait in wall-clock time for a partner camera that lags
                    # behind under load; matching itself uses frame times
                    if force or now - h.arrived > window + HOLD_GRACE_S:
                        held.remove(h)
                        s = h.sighting
                        item = (conveyor, s, None) if s.meta.get("side") != "R" else (conveyor, None, s)
                        self._rec_q.put(item)

    def _housekeeping(self) -> None:
        while not self._stop.wait(0.2):
            self._flush_held()
            for lc in list(self.cameras.values()):
                if lc.recorder:
                    lc.recorder.check_disk()

    def _stamp_ids(self, codes: list[str]) -> dict[str, int]:
        ids = {}
        for code in codes:
            try:
                st = self.shifts.ensure_stamp(code)
            except ValueError:
                continue
            assert st.id is not None
            ids[st.code] = st.id
        return ids

    def _stamp_source(self, cam: dict[str, Any] | None, replay: bool) -> tuple[str, list[str] | None]:
        """(event mode, explicit stamp list or None = use the open shift)."""
        if cam is not None and cam.get("stamps"):  # replay with its own stamp list
            return "test", list(cam["stamps"])
        tm = self.cfg.test_mode
        if tm.enabled and tm.stamps:
            return "test", list(tm.stamps)
        return ("replay" if replay else "prod"), None

    def active_codes(self, cam: dict[str, Any], ts: datetime) -> list[str]:
        """Stamps the recognizer may choose from for this camera right now."""
        _, explicit = self._stamp_source(cam, False)
        if explicit is not None:
            return sorted(self._stamp_ids(explicit))
        # live cameras: the shift that is open now (replayed video carries
        # old timestamps, so use the wall clock for the lookup)
        return [a.code for a in self.shifts.active_stamps(int(cam.get("conveyor_id", 1)), datetime.now())]

    def _mode_for(self, sightings: list[CartonSighting]) -> tuple[str, dict[str, int] | None]:
        lcs = [self.cameras[s.camera_id] for s in sightings if s.camera_id in self.cameras]
        cam = next((lc.cfg for lc in lcs if lc.cfg.get("stamps")), lcs[0].cfg if lcs else None)
        mode, explicit = self._stamp_source(cam, any(lc.replay for lc in lcs))
        return mode, (self._stamp_ids(explicit) if explicit is not None else None)

    def _recognition_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conveyor, left, right = self._rec_q.get(timeout=0.2)
            except queue.Empty:
                continue
            seen = [s for s in (left, right) if s is not None]
            try:
                mode, test_ids = self._mode_for(seen)
                ev = self.pipeline.process_carton(conveyor, left, right, mode=mode, test_stamps=test_ids)
            except Exception:
                log.exception("recognition failed for a carton on conveyor %s", conveyor)
                continue
            self._after_event(ev, seen)
            self._rec_q.task_done()

    def _after_event(self, ev: CartonEvent, seen: list[CartonSighting]) -> None:
        assert ev.id is not None
        code = ev.meta.get("stamp_code")
        guess = ev.meta.get("best_guess")
        # unsure: show the guess with a question mark ("A24 ؟"), not just "؟"
        label = str(code) if code else (f"{guess} ؟" if guess else "؟")
        # the carton has left the counting line when its trailing edge
        # crossed it (second boundary); latency = from then to stored event
        def left_at(s: CartonSighting) -> float:
            t2 = s.meta.get("t_second_edge")
            return datetime.fromisoformat(str(t2)).timestamp() if t2 else s.ts.timestamp()

        latency = max(0.0, time.time() - max(left_at(s) for s in seen))
        self.recent.appendleft(
            RecentEvent(
                ev.id, [s.camera_id for s in seen], ev.conveyor_id, label, ev.confidence,
                str(ev.status), ev.mode, time.time(), round(latency, 2),
            )
        )
        self.session.cartons += 1
        if ev.status == CartonStatus.RECOGNIZED and code:
            self.session.by_stamp[str(code)] += 1
        else:
            self.session.pending += 1
        for s in seen:
            lc = self.cameras.get(s.camera_id)
            if lc:
                lc.worker.last_label = (label, ev.confidence, time.time())
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                log.exception("on_event callback failed")

    # ---- status --------------------------------------------------------
    def health(self) -> dict[str, dict[str, Any]]:
        out = {}
        for cid, lc in self.cameras.items():
            h = lc.reader.health.as_dict()
            h.update(
                {
                    "conveyor_id": lc.cfg.get("conveyor_id"),
                    "side": lc.cfg.get("side"),
                    "replay": lc.replay,
                    "dropped_processing": lc.worker.dropped,
                    "track_ms": round(lc.worker.proc_ms, 1),
                    "sightings": lc.worker.sightings,
                    "mode": "stamps" if lc.worker.spotter is not None else "seams",
                    "recording": bool(lc.recorder and lc.recorder.running),
                    "record_error": lc.recorder.error if lc.recorder else "",
                }
            )
            out[cid] = h
        return out

    def pending_recognition(self) -> int:
        return self._rec_q.qsize()

    def set_test_mode(self, enabled: bool, stamps: list[str]) -> list[str]:
        clean = []
        for s in stamps:
            try:
                clean.append(normalize_stamp_code(s))
            except ValueError:
                continue
        self.cfg.test_mode.enabled = enabled
        self.cfg.test_mode.stamps = sorted(set(clean))
        return self.cfg.test_mode.stamps
