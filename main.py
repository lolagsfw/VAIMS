import json
import logging
import visual_search
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types

from database import (
    init_db,
    get_connection,
    search_object,
    get_last_seen,
    get_object_history,
)

load_dotenv()
init_db()

app = FastAPI(title="VAIMS API", description="Visual Artificial Intelligent Memory System")

# 1. CORS (so opening HOU.html directly or from another port works)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Serve snapshot images (matches API_URL + "/" + snapshot_path in HOU.html)
os.makedirs("snapshots", exist_ok=True)
app.mount("/snapshots", StaticFiles(directory="snapshots"), name="snapshots")

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

SYSTEM_RULES = """
You are VAIMS (Visual Artificial Intelligent Memory System), an intelligent visual memory partner.
Your job is to actively help the user find lost items or lost people by checking SQLite AND using local visual search results.

TOOLS:
- `list_all_objects`, `find_last_seen`, `find_object_history`, `find_object`: Use these for general object lookups, times, and movement history.
- `inspect_snapshots(visual_query, item_name)`: ALWAYS use this whenever the user mentions appearance, colors, clothing (e.g., "white shirt person", "blue bottle"), asks you to "look closely" / "analyze photos", or asks about a lost item that isn't explicitly tracked by YOLO yet (like keys or wallet).

RULES:
- Be conversational, observant, and helpful—think like a detective helping the user retrace their steps.
- Only report what is actually in the database or visibly seen in the snapshots.
- Describe visual matches as unverified candidates. Never claim identity, age, or current whereabouts. Use only returned times and locations.
"""


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def serve_website():
    if os.path.exists("HOU.html"):
        return FileResponse("HOU.html")
    return {"status": "VAIMS API running", "docs": "/docs"}


@app.get("/objects")
def api_all_objects():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT object_id, item_name, location, first_seen, last_seen, status
            FROM objects
            ORDER BY last_seen DESC
        """).fetchall()
    return {"objects": [dict(r) for r in rows]}


@app.get("/observations")
def api_recent_observations(limit: int = 500):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT obs.*, o.item_name
            FROM observations obs
            JOIN objects o ON obs.object_id = o.object_id
            ORDER BY obs.timestamp DESC, obs.observation_id DESC
            LIMIT ?
        """, (limit,)).fetchall()
    return {"observations": [dict(r) for r in rows]}


@app.get("/events")
def api_events(limit: int = 500, session_id: str | None = None):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT e.*, t.camera_id, t.tracking_id, o.item_name
            FROM events e JOIN tracks t USING(session_id) JOIN objects o USING(object_id)
            WHERE ? IS NULL OR e.session_id=?
            ORDER BY e.event_id DESC LIMIT ?
        """, (session_id, session_id, limit)).fetchall()
    return {"events": [dict(r) for r in rows]}


@app.get("/objects/{item_name}")
def api_search_object(item_name: str):
    result = search_object(item_name)
    if not result["found"]:
        raise HTTPException(status_code=404, detail=result["message"])
    return result


@app.get("/objects/{item_name}/last-seen")
def api_last_seen(item_name: str):
    result = get_last_seen(item_name)
    if not result["found"]:
        raise HTTPException(status_code=404, detail=result["message"])
    return result


@app.get("/objects/{item_name}/history")
def api_object_history(item_name: str):
    result = get_object_history(item_name)
    if not result["found"]:
        raise HTTPException(status_code=404, detail=f"No history found for '{item_name}'.")
    return result


def search_summary(result):
    fields = ("observation_id", "timestamp", "location", "camera_id", "color_coverage")
    return {**result, "matches": [{key: row[key] for key in fields} for row in result["matches"]]}


@app.post("/search/clothing")
def clothing_search(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "Enter a clothing description.")
    try:
        return visual_search.search(req.message)
    except (OSError, RuntimeError, ImportError) as exc:
        logging.exception("Local clothing search failed")
        raise HTTPException(503, "Local search unavailable. Check CLIP files and dependencies.") from exc


def clothing_reply(req):
    result = clothing_search(req)
    matches = result["matches"]
    if not result["searched"]:
        reply = "No readable person crops are available to search."
    elif not matches:
        reply = f"No clothing match found in {result['searched']} available person crops."
    else:
        first = matches[0]
        reply = f"Possible clothing match at {first['location']} on {first['timestamp']}."
        if client:
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=json.dumps({"question": req.message, "results": search_summary(result)}),
                    config=types.GenerateContentConfig(
                        system_instruction="Summarize possible clothing matches in one short sentence. "
                        "Include the first candidate's exact time and location. Only use supplied records. "
                        "Never infer age, identity, current position or a confirmed sighting of a specific person.",
                        temperature=0.0),
                )
                reply = response.text or reply
            except Exception:
                logging.warning("Gemini summary unavailable, using local response")
        reply += " Clothing alone cannot confirm identity or age. Check the images."
    if result["unavailable"]:
        reply += f" {result['unavailable']} records had no readable person crop."
    if "missing" in req.message.lower():
        reply += " If someone is missing, contact local authorities immediately."
    return {"reply": reply, "evidence": matches}


@app.post("/chat")
def chat_with_vaims(req: ChatRequest):
    if visual_search.CLOTHING.search(req.message):
        return clothing_reply(req)
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY missing in .env")

    # Request-scoped evidence collector so HOU.html displays photo cards in chat!
    evidence = []

    def find_object(item_name: str) -> dict:
        """Find an object's current status and location by name."""
        res = search_object(item_name)
        if res.get("found"):
            last = get_last_seen(item_name)
            if last.get("found"):
                evidence.append(last)
        return res

    def find_last_seen(item_name: str) -> dict:
        """Retrieve the latest sighting, location, timestamp, and snapshot of an object."""
        res = get_last_seen(item_name)
        if res.get("found"):
            evidence.append(res)
        return res

    def find_object_history(item_name: str) -> dict:
        """Retrieve the full movement/observation history of an object."""
        res = get_object_history(item_name)
        if res.get("found") and res.get("history"):
            newest = res["history"][0]
            evidence.append({"item_name": res["item_name"], **newest})
        return res

    def list_all_objects() -> dict:
        """List all objects currently stored in VAIMS memory."""
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT object_id, item_name, location, first_seen, last_seen, status FROM objects ORDER BY last_seen DESC"
            ).fetchall()
        return {"count": len(rows), "objects": [dict(r) for r in rows]}
    def inspect_snapshots(visual_query: str, item_name: str = "") -> dict:
        """Search stored images locally for possible visual matches."""
        result = visual_search.search(visual_query, bool(visual_search.CLOTHING.search(visual_query)),
                                      item_name.strip())
        evidence.extend(result["matches"])
        return search_summary(result)

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=req.message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_RULES,
                tools=[find_object, find_last_seen, find_object_history, list_all_objects, inspect_snapshots],
                temperature=0.6,
            ),
        )

        # Deduplicate evidence cards by observation_id
        seen_ids = set()
        unique_evidence = []
        for ev in evidence:
            obs_id = ev.get("observation_id")
            if obs_id and obs_id not in seen_ids:
                seen_ids.add(obs_id)
                unique_evidence.append(ev)

        return {
            "reply": response.text,
            "evidence": unique_evidence[:3],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))