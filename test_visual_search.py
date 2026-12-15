import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import database
import visual_search
from perception import Detection, Memory

QUERY = "have u seen a kid wearing red tshirt with black pants ? his missing"


class ClothingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        db = patch.object(database, "DB_PATH", str(root / "memory.db"))
        db.start()
        self.addCleanup(db.stop)
        database.init_db()
        self.memory = Memory(directory=root)

    def frame(self, matching=False):
        image = np.zeros((150, 160, 3), dtype=np.uint8)
        image[:80, :80] = (0, 0, 255)
        image[:80, 80:] = (255, 0, 0)
        if not matching:
            image[80:, :80] = 255
        self.memory.process(image, [Detection("human", i, .9, (80*i, 0, 80*i+80, 150))
                                    for i in range(2)], 5 if matching else 0,
                            "2026-12-15 09:00:05" if matching else "2026-12-15 09:00:00")

    def test_query(self):
        for shirt in ("tshirt", "T-shirt", "t shirt", "shirt"):
            self.assertEqual(visual_search.requested_colors(QUERY.replace("tshirt", shirt)),
                             {"upper": "red", "lower": "black"})

    def test_separate_people_and_missing_images(self):
        self.frame()
        with patch.object(visual_search, "embed", return_value=np.ones(2, dtype=np.float32)):
            self.assertEqual(visual_search.search(QUERY)["matches"], [])
            self.frame(True)
            row, = visual_search.search(QUERY)["matches"]
            self.assertEqual(row["tracking_id"], 0)
            Path(row["crop_path"]).unlink()
            result = visual_search.search(QUERY)
            self.assertEqual(result["matches"], [])
            self.assertEqual(result["unavailable"], 1)

    @unittest.skipUnless((visual_search.MODEL / "pytorch_model.bin").exists(), "CLIP not installed")
    def test_local_clip_and_cache(self):
        self.frame(True)
        row, = visual_search.search(QUERY)["matches"]
        self.assertTrue(np.isfinite(row["similarity"]))
        with patch.object(visual_search, "embed", wraps=visual_search.embed) as embed:
            self.assertEqual(visual_search.search(QUERY)["matches"], [row])
            embed.assert_called_once()

    def test_chat_text_only_and_offline(self):
        import main
        self.frame(True)
        req = main.ChatRequest(message=QUERY)
        with patch.object(visual_search, "embed", return_value=np.ones(2, dtype=np.float32)):
            with patch.object(main, "client", None):
                result = main.chat_with_vaims(req)
                self.assertEqual(len(result["evidence"]), 1)
                self.assertIn("09:00:05", result["reply"])
            with patch.object(main, "client") as client:
                client.models.generate_content.return_value.text = "Possible match."
                main.chat_with_vaims(req)
                contents = client.models.generate_content.call_args.kwargs["contents"]
                self.assertIsInstance(contents, str)
                self.assertNotIn(".jpg", contents)
                self.assertIn("09:00:05", contents)
