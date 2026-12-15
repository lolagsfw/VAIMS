import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import database
from perception import Detection, Memory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        db = patch.object(database, "DB_PATH", str(self.root / "memory.db"))
        db.start()
        self.addCleanup(db.stop)
        database.init_db()
        self.memory = Memory(directory=self.root)

    def feed(self, second, *ids):
        frame = np.full((20, 20, 3), second, np.uint8)
        detections = [Detection("bottle", i, .85, (-1, i, 10, 30)) for i in ids]
        self.memory.process(frame, detections, second, f"2026-01-01 12:00:{second:02}")

    def rows(self, table):
        with database.get_connection() as conn:
            return conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()

    def test_independent_tracks(self):
        self.feed(0, 1, 2)
        self.feed(4, 1, 2)
        self.feed(5, 1)
        self.feed(9, 1)
        a, b, last, periodic = self.rows("observations")
        self.assertEqual(a["snapshot_path"], b["snapshot_path"])
        self.assertNotEqual(a["session_id"], b["session_id"])
        self.assertNotEqual(a["crop_path"], b["crop_path"])
        self.assertEqual(cv2.imread(last["crop_path"]).shape, (18, 10, 3))
        self.assertEqual(cv2.imread(last["snapshot_path"])[0, 0, 0], 4)
        self.assertEqual(periodic["event_type"], "periodic")
        self.assertEqual(self.rows("events")[-1]["event_type"], "disappeared")
        self.assertEqual(database.search_object("bottle")["status"], "present")
        self.assertTrue(database.get_last_seen("bottle")["last_seen"].endswith("09"))

    def test_loss_return_and_restart(self):
        self.feed(0, 1)
        self.feed(1)
        self.feed(2)
        self.feed(3, 1)
        self.feed(4)
        self.feed(8)
        self.assertEqual(database.search_object("bottle")["status"], "missing")
        self.assertTrue(database.get_last_seen("bottle")["timestamp"].endswith("03"))
        self.feed(9, 1)
        self.memory.close()
        self.assertEqual(database.search_object("bottle")["status"], "unknown")
        self.feed(10, 1)
        self.assertEqual([r["event_type"] for r in self.rows("events")],
                         ["appeared", "temporarily_lost", "reappeared", "temporarily_lost",
                          "disappeared", "reappeared", "appeared"])
        self.assertEqual(len(self.rows("tracks")), 4)

    def test_failed_crop_rolls_back(self):
        original = cv2.imwrite
        with patch("cv2.imwrite", side_effect=lambda p, im: im.shape[1] == 20 and original(p, im)):
            with self.assertRaises(OSError):
                self.feed(0, 1)
        self.assertFalse(list(self.root.glob("*.jpg")))
        self.assertFalse(self.rows("tracks"))
        self.feed(1, 1)
        self.assertEqual(len(self.rows("observations")), 1)

    def test_legacy_migration(self):
        legacy = self.root / "legacy.db"
        with patch.object(database, "DB_PATH", str(legacy)):
            with database.get_connection() as db:
                db.executescript("""
                    CREATE TABLE objects(object_id INTEGER PRIMARY KEY, item_name TEXT,
                        location TEXT, first_seen TEXT, last_seen TEXT, status TEXT);
                    CREATE TABLE observations(observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        object_id INTEGER, timestamp TEXT, location TEXT, confidence REAL,
                        tracking_id INTEGER, snapshot_path TEXT);
                    INSERT INTO observations VALUES(42,1,'2026-01-01','desk',0.8,2,'old.jpg');
                """)
            database.init_db()
            database.init_db()
            row, = self.rows("observations")
            self.assertEqual(row["observation_id"], 42)
            self.assertEqual(row["snapshot_path"], "old.jpg")
            self.assertIsNone(row["session_id"])
            self.assertEqual(len(list(self.root.glob("*.bak"))), 1)
