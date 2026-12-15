import sqlite3
from pathlib import Path
from uuid import uuid4
from datetime import datetime

DB_PATH = "memory.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Upgrade legacy databases atomically, keeping a separate SQLite backup."""
    with get_connection() as conn:
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(observations)")}
        if columns and "session_id" not in columns:
            path = Path(f"{DB_PATH}.{uuid4().hex}.bak")
            path.touch(mode=0o600, exist_ok=False)
            backup = sqlite3.connect(path)
            try:
                conn.backup(backup)
                if backup.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("Backup integrity check failed")
            finally:
                backup.close()
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS objects (
                object_id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_name TEXT NOT NULL,
                location TEXT,
                first_seen TEXT,
                last_seen TEXT,
                status TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                location TEXT,
                confidence REAL,
                tracking_id INTEGER,
                snapshot_path TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tracks (
                session_id TEXT PRIMARY KEY, object_id INTEGER NOT NULL REFERENCES objects,
                camera_id TEXT NOT NULL, tracking_id INTEGER NOT NULL,
                started_at TEXT NOT NULL, last_seen TEXT NOT NULL, status TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES tracks,
                timestamp TEXT NOT NULL, event_type TEXT NOT NULL, last_seen TEXT NOT NULL
            )
        """)
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(observations)")}
        for name, kind in {
            "session_id": "TEXT REFERENCES tracks", "camera_id": "TEXT",
            "event_type": "TEXT", "crop_path": "TEXT", "bbox_x": "INTEGER",
            "bbox_y": "INTEGER", "bbox_width": "INTEGER", "bbox_height": "INTEGER",
        }.items():
            if name not in columns:
                conn.execute(f"ALTER TABLE observations ADD COLUMN {name} {kind}")
        conn.execute("CREATE INDEX IF NOT EXISTS history_idx ON observations(object_id, timestamp, observation_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS session_idx ON observations(session_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS active_idx ON tracks(camera_id, status)")



def record_detection(
    item_name: str,
    location: str,
    confidence: float = 1.0,
    tracking_id: int | None = None,
    snapshot_path: str | None = None,
    log_cooldown_seconds: int = 60,
):
    """
    Core MEMORA memory logic:
    - Updates current state in `objects`
    - Preserves movement/sighting history in `observations`
    """
    item_name = item_name.strip()
    location = location.strip()
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT object_id, location, last_seen, status FROM objects WHERE LOWER(item_name) = LOWER(?)",
            (item_name,),
        ).fetchone()

        if existing is None:
            # --- CASE 1: FIRST DETECTION ---
            cursor = conn.execute(
                """
                INSERT INTO objects (item_name, location, first_seen, last_seen, status)
                VALUES (?, ?, ?, ?, 'present')
                """,
                (item_name, location, now_str, now_str),
            )
            object_id = cursor.lastrowid
            should_log_observation = True
            action = "NEW_OBJECT"

        else:
            # --- CASE 2 & 3: KNOWN OBJECT ---
            object_id = existing["object_id"]
            old_location = existing["location"] or ""
            old_status = existing["status"] or ""

            location_changed = old_location.lower() != location.lower()
            returned_from_missing = old_status != "present"

            # Check how long since we last saw it
            seconds_since_last = log_cooldown_seconds + 1
            if existing["last_seen"]:
                last_dt = datetime.fromisoformat(existing["last_seen"])
                seconds_since_last = (now_dt - last_dt).total_seconds()

            # Always update current memory (`objects`)
            conn.execute(
                """
                UPDATE objects
                SET location = ?, last_seen = ?, status = 'present'
                WHERE object_id = ?
                """,
                (location, now_str, object_id),
            )

            should_log_observation = (
                location_changed
                or returned_from_missing
                or seconds_since_last >= log_cooldown_seconds
            )
            action = "MOVED" if location_changed else "UPDATED"

        if should_log_observation:
            conn.execute(
                """
                INSERT INTO observations (object_id, timestamp, location, confidence, tracking_id, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (object_id, now_str, location, confidence, tracking_id, snapshot_path),
            )

        conn.commit()
        return {"action": action, "object_id": object_id, "logged_observation": should_log_observation}


def mark_missing_objects(missing_after_seconds: int = 30):
    """
    Call this periodically in your camera loop:
    If an object hasn't been seen in X seconds, mark its status as 'missing'.
    """
    now_dt = datetime.now()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT object_id, last_seen FROM objects WHERE status = 'present'"
        ).fetchall()

        for row in rows:
            if row["last_seen"]:
                last_dt = datetime.fromisoformat(row["last_seen"])
                if (now_dt - last_dt).total_seconds() > missing_after_seconds:
                    conn.execute(
                        "UPDATE objects SET status = 'missing' WHERE object_id = ?",
                        (row["object_id"],),
                    )
        conn.commit()


def print_tables():
    """Helper to inspect both tables in the terminal."""
    with get_connection() as conn:
        print("\n=== OBJECTS (Current Memory) ===")
        for r in conn.execute("SELECT * FROM objects"):
            print(dict(r))

        print("\n=== OBSERVATIONS (Full History) ===")
        for r in conn.execute("SELECT * FROM observations"):
            print(dict(r))

def search_object(item_name: str) -> dict:
    """Find an object by name in the current objects memory table."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT object_id, item_name, location, first_seen, last_seen, status
            FROM objects
            WHERE LOWER(item_name) = LOWER(?)
            """,
            (item_name.strip(),),
        ).fetchone()

    if not row:
        return {"found": False, "item_name": item_name, "message": f"No record found for '{item_name}'."}

    return {"found": True, **dict(row)}


def get_last_seen(item_name: str) -> dict:
    """Retrieve an object's latest observation, timestamp, confidence, and snapshot_path."""
    with get_connection() as conn:
        obj = conn.execute(
            "SELECT object_id, item_name, location, last_seen, status FROM objects WHERE LOWER(item_name) = LOWER(?)",
            (item_name.strip(),),
        ).fetchone()

        if not obj:
            return {"found": False, "item_name": item_name, "message": f"'{item_name}' has never been seen."}

        latest_obs = conn.execute(
            """
            SELECT *
            FROM observations
            WHERE object_id = ?
            ORDER BY timestamp DESC, observation_id DESC
            LIMIT 1
            """,
            (obj["object_id"],),
        ).fetchone()

    ts = latest_obs["timestamp"] if latest_obs else obj["last_seen"]
    return {
        **(dict(latest_obs) if latest_obs else {}),
        "found": True,
        "observation_id": latest_obs["observation_id"] if latest_obs else None,
        "object_id": obj["object_id"],
        "item_name": obj["item_name"],
        "location": latest_obs["location"] if latest_obs else obj["location"],
        "timestamp": ts,
        "last_seen": obj["last_seen"],
        "status": obj["status"],
        "confidence": latest_obs["confidence"] if latest_obs else None,
        "snapshot_path": latest_obs["snapshot_path"] if latest_obs else None,
    }


def get_object_history(item_name: str) -> dict:
    """Retrieve all historical sightings (observations) of an object, newest first."""
    with get_connection() as conn:
        obj = conn.execute(
            "SELECT object_id, item_name FROM objects WHERE LOWER(item_name) = LOWER(?)",
            (item_name.strip(),),
        ).fetchone()

        if not obj:
            return {"found": False, "item_name": item_name, "history": []}

        rows = conn.execute(
            """
            SELECT *
            FROM observations
            WHERE object_id = ?
            ORDER BY timestamp DESC, observation_id DESC
            """,
            (obj["object_id"],),
        ).fetchall()

    return {
        "found": True,
        "object_id": obj["object_id"],
        "item_name": obj["item_name"],
        "total_sightings": len(rows),
        "history": [dict(r) for r in rows],
    }
