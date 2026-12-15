"""Single camera writer. Tracker IDs are meaningful only within this run."""
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import cv2

from database import get_connection


@dataclass(frozen=True)
class Detection:
    name: str
    track_id: int
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class Track:
    session: str
    object_id: int
    detection: Detection
    seen: float
    timestamp: str
    saved: float
    lost: bool = False


class Memory:
    def __init__(self, camera_id="webcam-0", location="Room Camera",
                 directory="snapshots", interval=5, timeout=5):
        self.camera = camera_id
        self.location = location
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=True, parents=True)
        self.interval = interval
        self.timeout = timeout
        self.active = {}
        self.recent = {}
        self.previous = None
        self.close()  # Invalidate stale visibility after an interrupted run.

    def close(self):
        with get_connection() as db:
            db.execute("""UPDATE tracks SET status='unknown'
                          WHERE camera_id=? AND status IN ('present','temporarily_lost')""",
                       (self.camera,))
            db.execute("""UPDATE objects SET status='unknown' WHERE location=?
                          AND status IN ('present','temporarily_lost')""", (self.location,))
        self.active.clear()
        self.recent.clear()
        self.previous = None

    def process(self, frame, detections, now, timestamp):
        """Use monotonic seconds for deadlines and capture time for evidence."""
        visible = {(d.name, d.track_id): d for d in detections}
        active = self.active.copy()
        recent = {k: expiry for k, expiry in self.recent.items() if expiry >= now}
        files = []
        frames = {}
        try:
            with get_connection() as db:
                db.execute("BEGIN IMMEDIATE")
                for key, track in self.active.items():
                    if key in visible:
                        continue
                    if not track.lost:
                        if track.saved != track.seen:
                            self._save(db, track, self.previous, "last_confirmed", frames, files)
                        self._event(db, track, timestamp, "temporarily_lost")
                        active[key] = replace(track, lost=True)
                    if now - track.seen >= self.timeout:
                        self._event(db, track, timestamp, "disappeared")
                        del active[key]
                        recent[key] = now + self.timeout

                for key, detection in visible.items():
                    old = active.get(key)
                    event = None
                    if old is None or old.lost:
                        if old:
                            expired = now - old.seen >= self.timeout
                            if expired:
                                self._event(db, old, timestamp, "disappeared")
                            else:
                                db.execute("UPDATE tracks SET status='closed' WHERE session_id=?", (old.session,))
                        event = "reappeared" if old or key in recent else "appeared"
                        recent.pop(key, None)
                        session = uuid4().hex
                        oid = self._start(db, detection, session, timestamp)
                    else:
                        session, oid = old.session, old.object_id
                        if now - old.saved >= self.interval:
                            event = "periodic"
                        db.execute("UPDATE tracks SET last_seen=? WHERE session_id=?", (timestamp, session))
                    track = Track(session, oid, detection, now, timestamp, now if event else old.saved)
                    active[key] = track
                    if event:
                        self._save(db, track, frame, event, frames, files)
                        self._event(db, track, timestamp, event)
                    db.execute("UPDATE objects SET last_seen=?, location=? WHERE object_id=?",
                               (timestamp, self.location, oid))

                # Keep legacy category queries meaningful when one of several tracks vanishes.
                statuses = {t.object_id: "missing" for t in self.active.values()}
                statuses.update({t.object_id: "temporarily_lost" for t in active.values() if t.lost})
                statuses.update({t.object_id: "present" for t in active.values() if not t.lost})
                db.executemany("UPDATE objects SET status=? WHERE object_id=?",
                               [(status, oid) for oid, status in statuses.items()])
        except Exception:
            for path in files:
                path.unlink(missing_ok=True)
            raise
        self.active, self.recent, self.previous = active, recent, frame

    def _start(self, db, detection, session, timestamp):
        row = db.execute("SELECT object_id FROM objects WHERE item_name=? COLLATE NOCASE",
                         (detection.name,)).fetchone()
        oid = row[0] if row else db.execute(
            "INSERT INTO objects(item_name, first_seen) VALUES (?,?)",
            (detection.name, timestamp)).lastrowid
        db.execute("""INSERT INTO tracks(session_id,object_id,camera_id,tracking_id,started_at,last_seen,status)
                      VALUES (?,?,?,?,?,?,'present')""",
                   (session, oid, self.camera, detection.track_id, timestamp, timestamp))
        return oid

    @staticmethod
    def _event(db, track, timestamp, event):
        if event in ("temporarily_lost", "disappeared"):
            db.execute("UPDATE tracks SET status=? WHERE session_id=?",
                       (event, track.session))
        db.execute("INSERT INTO events(session_id,timestamp,event_type,last_seen) VALUES (?,?,?,?)",
                   (track.session, timestamp, event, track.timestamp))

    def _save(self, db, track, frame, event, frames, files):
        def write(image):
            path = self.directory / f"{uuid4().hex}.jpg"
            files.append(path)
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Failed to write {path}")
            return path.as_posix()

        d = track.detection
        h, w = frame.shape[:2]
        x, y, right, bottom = d.xyxy
        x, y = max(0, x), max(0, y)
        right, bottom = min(w, right), min(h, bottom)
        if right <= x or bottom <= y:
            raise ValueError("Empty detection crop")
        if id(frame) not in frames:
            frames[id(frame)] = write(frame)
        crop = write(frame[y:bottom, x:right])
        db.execute("""INSERT INTO observations
            (object_id,timestamp,location,confidence,tracking_id,snapshot_path,
             session_id,camera_id,event_type,crop_path,bbox_x,bbox_y,bbox_width,bbox_height)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (track.object_id, track.timestamp, self.location, d.confidence, d.track_id,
             frames[id(frame)], track.session, self.camera, event, crop, x, y, right-x, bottom-y))
