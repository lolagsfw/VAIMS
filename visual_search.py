"""Local CLIP retrieval. The cache is disposable and separate from visual history."""
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

import database

MODEL = Path(__file__).resolve().parent / "models/clip"
LOCK = Lock()
COLORS = "red orange yellow green blue purple pink black white gray brown".split()
TOP = r"t[ -]?shirts?|shirts?|tops?|hoodies?|jackets?|sweaters?|coats?|tees?"
BOTTOM = r"pants|trousers|jeans|shorts|skirts?"
CLOTHING = re.compile(rf"\b(?:{TOP}|{BOTTOM}|wearing|clothes|dressed)\b", re.I)


def requested_colors(query):
    query = query.lower().replace("grey", "gray")
    result = {}
    for zone, garment in [("upper", TOP), ("lower", BOTTOM)]:
        match = re.search(rf"\b({'|'.join(COLORS)})[ -]+(?:{garment})\b", query)
        if match:
            result[zone] = match[1]
    return result


def clothing_colors(image):
    """Estimate color coverage in central torso and leg regions of a person box."""
    height, width = image.shape[:2]
    result = {}
    for zone, start, end in [("upper", .22, .48), ("lower", .57, .86)]:
        roi = image[int(height*start):int(height*end), int(width*.25):int(width*.75)]
        if not roi.size or height < 40 or width < 12:
            continue
        h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
        labels = np.select(
            [v < 48, (s < 45) & (v > 185), s < 45,
             (h < 10) | (h >= 170), (h < 25) & (v < 155), h < 22,
             h < 36, h < 86, h < 130, h < 153],
            ["black", "white", "gray", "red", "brown", "orange",
             "yellow", "green", "blue", "purple"], default="pink")
        result[zone] = {color: round(float(np.mean(labels == color)), 3) for color in COLORS}
    return result


@lru_cache(maxsize=1)
def load_clip():
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)
    return model, processor


def embed(value):
    import torch
    from PIL import Image

    model, processor = load_clip()
    with torch.inference_mode():
        if isinstance(value, str):
            inputs = processor(text=[value], return_tensors="pt", truncation=True, max_length=77)
            output = model.get_text_features(**inputs)
        else:
            image = Image.fromarray(cv2.cvtColor(value, cv2.COLOR_BGR2RGB))
            # Preserve the whole outfit through CLIP's square center crop.
            side = max(image.size)
            square = Image.new("RGB", (side, side), (128, 128, 128))
            square.paste(image, ((side-image.width)//2, (side-image.height)//2))
            output = model.get_image_features(**processor(images=square, return_tensors="pt"))
        vector = getattr(output, "pooler_output", output)
        return torch.nn.functional.normalize(vector.float(), dim=-1)[0].numpy()


def features(cache, path):
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = cache.execute("SELECT colors, vector FROM features WHERE path=? AND modified=? AND size=?",
                           key).fetchone()
    if cached:
        return json.loads(cached[0]), np.frombuffer(cached[1], dtype=np.float32)
    image = cv2.imread(str(path))
    if image is None:
        return None
    colors, vector = clothing_colors(image), embed(image)
    cache.execute("INSERT OR REPLACE INTO features VALUES (?,?,?,?,?)",
                  (*key, json.dumps(colors), vector.tobytes()))
    cache.commit()
    return colors, vector


def search(query, clothing=True, item_name=""):
    with database.get_connection() as db:
        rows = db.execute("""
            SELECT obs.*, o.item_name FROM observations obs JOIN objects o USING(object_id)
            WHERE (?='' OR o.item_name=? COLLATE NOCASE)
            ORDER BY obs.timestamp DESC, obs.observation_id DESC
        """, ("human", "human") if clothing else (item_name, item_name)).fetchall()
    wanted = requested_colors(query) if clothing else {}
    prompt = "a photo of " + query
    if wanted:
        garments = re.findall(rf"\b(?:{'|'.join(COLORS)})[ -]+(?:{TOP}|{BOTTOM})\b",
                              query.lower().replace("grey", "gray"))
        prompt = "a person wearing " + " and ".join(garments)
    matches = []
    unavailable = 0
    vector = None
    with LOCK, sqlite3.connect(str(database.DB_PATH) + ".clip-v1.sqlite") as cache:
        cache.execute("""CREATE TABLE IF NOT EXISTS features(
            path TEXT PRIMARY KEY, modified INTEGER, size INTEGER, colors TEXT, vector BLOB)""")
        for row in rows:
            source = row["crop_path"] if clothing else row["snapshot_path"]
            if not source or not Path(source).is_file():
                unavailable += 1
                continue
            data = features(cache, Path(source))
            if data is None:
                unavailable += 1
                continue
            colors, image_vector = data
            if any(colors.get(zone, {}).get(color, 0) < .30 for zone, color in wanted.items()):
                continue
            if vector is None:
                vector = embed(prompt)
            score = float(vector @ image_vector)
            if not wanted and score < .22:
                continue
            matches.append({**dict(row), "similarity": round(score, 4),
                            "color_coverage": {z: colors[z][c] for z, c in wanted.items()}})
    # Prefer recent color matches. Use semantic similarity to rank distinct sessions.
    ranked = sorted(matches, key=lambda m: m["similarity"], reverse=True)
    if wanted and matches:
        ranked.insert(0, matches[0])
    unique = {}
    for match in ranked:
        unique.setdefault(match["session_id"] or match["snapshot_path"], match)
    ranked = list(unique.values())
    return {"matches": ranked[:3], "searched": len(rows)-unavailable,
            "unavailable": unavailable, "requested_colors": wanted}
