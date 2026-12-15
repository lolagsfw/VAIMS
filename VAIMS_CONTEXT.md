# VAIMS — PROJECT MASTER CONTEXT
### Visual AI Memory System
**Project type:** University final-semester Machine Learning / AI project  
**Current development stage:** Early prototype → Architecture improvement and perception-system rebuild  
**Primary objective:** Build an AI-powered visual memory system that observes an environment, remembers what happens, and answers natural-language questions using visual evidence.

---

# 1. PROJECT OVERVIEW

VAIMS stands for Visual AI Memory System.

It is an AI-powered visual memory assistant designed to continuously observe an environment through cameras, recognize objects and people, record their appearances and movements, and retrieve historical visual information when a user asks questions.

The central idea is:

**An AI system that doesn't just see the world but remembers what it has seen.**

Traditional object detection systems identify objects in individual frames. VAIMS should go further by maintaining a searchable history of observations.

For example:

A user asks:

- Where did I leave my phone?
- When was my notebook last seen?
- Have you seen my keys today?
- Can you see the person wearing a white shirt?
- Where was that person last seen?
- Show me the last image of that person.
- Which camera last detected this person?

VAIMS should retrieve actual visual evidence, including images, timestamps, camera locations, and historical observations.

The long-term vision is to develop a system capable of working with multiple CCTV cameras and centralized video surveillance infrastructure.

# 2. ORIGINAL PROJECT OBJECTIVES

The initial project focused on remembering everyday belongings.

Planned object categories include:

- Phones
- Notebooks
- Keys
- Bags
- Watches
- Humans
- Dogs
- Cats
- Potentially dangerous animals

The system uses a webcam to observe an environment and record object sightings.

However, the project has evolved beyond simple object detection.

The new direction includes:
- Person search using visual descriptions.
- Clothing-based visual retrieval.
- Historical image retrieval.
- Continuous observation.
- Appearance and disappearance detection.
- Multiple camera support.
- Searchable visual history.

# 3. CURRENT TECHNOLOGY STACK

### Computer Vision
- Laptop webcam (current camera source).
- OpenCV for camera processing.
- YOLO for object detection (planned as the main detection pipeline).
- ByteTrack for multi-object tracking (planned).
- CLIP or SigLIP for text-to-image similarity search (planned).

### Backend
- Python.
- FastAPI.
- REST API.
- Potential WebSocket integration for live updates.

### Artificial Intelligence
- Google Gemini API.
- Gemini chatbot already implemented.
- Future integration with structured search tools.

Gemini's responsibility should be understanding user questions, generating search parameters, interpreting retrieved evidence, and communicating results.

Gemini should NOT be responsible for continuously watching the camera or acting as the primary memory database.

### Database
- SQLite (initial implementation).
- `current` table.
- `observations` table.

### Image Storage
- Local snapshot storage.
- `snapshots/` directory.
- Individual historical image records.

### Frontend
Planned technology:
- React.
- Vite.
- TypeScript.
- Tailwind CSS.
- Lucide icons.
- Recharts for analytics.

The frontend should eventually provide a live camera monitor, visual memory timeline, AI assistant, and observation history.

### Development Environment
- Windows and Ubuntu.
- Laptop webcam.
- Existing FastAPI and Gemini implementation.

# 4. WHAT HAS ALREADY BEEN IMPLEMENTED

The following are confirmed parts of the project:

1. VAIMS project concept and name established.
2. Gemini API chatbot implemented.
3. FastAPI backend created.
4. Initial database structure designed.
5. `current` table concept established for latest object state.
6. `observations` table concept established for historical sightings.
7. Snapshot image storage implemented.
8. Webcam-based object observation prototype developed.
9. Initial frontend development was about to begin.

The project is functional as an early prototype, but the perception and memory architecture are not yet reliable enough.

# 5. CURRENT PROBLEMS

The existing implementation has several fundamental limitations.

### Problem 1: Event-triggered screenshots

Currently, the system mainly captures screenshots when a new object appears.

It does not continuously record meaningful observations.

### Problem 2: Disappearance is not recorded

When an object disappears from the camera, the system does not properly record the event.

It therefore cannot reliably answer questions about when an object was last seen.

### Problem 3: Multiple objects are poorly handled

When many objects appear simultaneously, the system may capture only one screenshot.

It does not maintain sufficiently independent observation histories for individual objects.

### Problem 4: Insufficient visual evidence

A test involving approximately 10 minutes of footage produced only TWO snapshots.

This is insufficient for meaningful historical retrieval.

### Problem 5: Gemini produces poor answers

Gemini currently receives very limited visual evidence.

It tries to answer questions without having enough historical information.

The problem is not primarily Gemini's intelligence or prompt quality.

**The underlying problem is insufficient data collection and poor visual memory architecture.**

### Problem 6: No reliable continuous tracking

The current implementation does not have a complete multi-object tracking lifecycle.

It cannot reliably distinguish:
- New appearances.
- Continuous presence.
- Temporary occlusion.
- Disappearance.
- Reappearance.
- Movement between observation zones.

These limitations must be addressed before expanding the AI chatbot.

# 6. CURRENT DEVELOPMENT PHASE

## Phase 1 — Initial prototype (PARTIALLY COMPLETED)

Objective: Establish the basic VAIMS architecture.

Completed:
- Gemini chatbot.
- FastAPI backend.
- Initial database.
- Snapshot storage.
- Basic webcam observation.

Result: Working proof of concept, but unreliable visual memory.

## Phase 2 — Perception and memory engine rebuild (CURRENT PHASE)

This is the immediate development priority.

The goal is to replace the screenshot-triggered system with a continuous observation and tracking pipeline.

The new system should independently observe every tracked object.

### Planned pipeline

Camera input
↓
Continuous video processing
↓
YOLO object detection
↓
ByteTrack multi-object tracking
↓
Individual object observation management
↓
Event detection
↓
Snapshot and crop storage
↓
Database updates
↓
Searchable visual memory

### Required events

`appeared`
- Object enters the camera view.
- Save initial observation.

`periodic`
- Object remains visible.
- Save periodic observations.

`temporarily_lost`
- Object cannot currently be tracked.
- Continue waiting for possible reappearance.

`disappeared`
- Object remains missing beyond a configured timeout.
- Record the last confirmed observation and disappearance event.

`reappeared`
- A previously missing object is detected again.
- Create a new observation session.

Important: Tracking IDs are temporary. ByteTrack IDs must not be treated as permanent real-world identities.

The system must also distinguish tracking loss, occlusion, and leaving the camera's field of view.

# 7. PROPOSED DATABASE IMPROVEMENTS

The existing `current` and `observations` tables should be retained or migrated rather than discarded without inspecting the existing implementation.

Proposed expanded structure:

### `objects`

Stores registered object categories and identities.

Possible fields:
- object_id
- object_name
- category
- created_at

### `observations`

Stores individual visual observations.

Possible fields:
- observation_id
- object_id
- track_id
- camera_id
- timestamp
- event_type
- bbox_x
- bbox_y
- bbox_width
- bbox_height
- confidence
- snapshot_path
- crop_path

### `events`

Stores meaningful changes in the environment.

Examples:
- Appearance
- Disappearance
- Reappearance
- Movement between zones

### `locations`

Stores known locations or camera zones.

### `tracks`

Stores temporary tracking sessions and their lifecycle.

These are proposed improvements, not confirmed existing tables.

# 8. IMAGE AND VIDEO PROCESSING STRATEGY

The new system should not save just one screenshot for an entire camera.

Every detected object should have its own observation record.

Example:

A camera sees:
- Person 001
- Person 002
- Backpack 003
- Phone 004
- Notebook 005

The system should maintain five separate tracking records.

A single full-frame image can be shared by multiple detection records. Individual object crops should also be saved when useful.

Proposed initial processing configuration:

| Parameter | Starting value |
|---|---|
| Video processing | 5 FPS |
| YOLO inference | 5 FPS |
| Tracking | Every processed frame |
| Periodic observation | Every 5 seconds per track |
| Disappearance timeout | 5 seconds |
| Appearance snapshot | Immediately |
| Image format | JPEG |
| Metadata storage | Every observation |

These are experimental starting values, not measured performance results.

# 9. FUTURE FEATURE: NATURAL-LANGUAGE PERSON SEARCH

One of VAIMS's most important planned capabilities is searching for people through visual descriptions.

Example user query:

"Can you see the kid wearing a white shirt? He's missing."

Expected VAIMS behavior:

1. Gemini understands the request.
2. Extracts the visual attributes: person, white shirt.
3. Backend searches the live camera feed.
4. Backend searches historical observations.
5. Relevant images are retrieved.
6. VAIMS displays matching images with timestamps and camera information.
7. Gemini explains the results.

Possible technologies:

**YOLO**
Detect people.

**ByteTrack**
Track people across consecutive frames.

**CLIP / SigLIP**
Compare text descriptions with historical person images.

**Vector search**
Retrieve visually relevant observations.

Important limitation:

A white shirt is not a unique identity. Similar clothing can belong to different people.

VAIMS must describe results as possible visual matches rather than claiming identity confirmation.

# 10. FUTURE FEATURE: REAL CCTV INTEGRATION

The long-term goal is to connect VAIMS to real IP CCTV cameras.

Typical architecture:

IP CCTV cameras
↓
RTSP streams
↓
VAIMS processing server
↓
YOLO + tracking + visual embeddings
↓
Observation database
↓
Image storage
↓
Gemini assistant

Potential capabilities:

- Monitor multiple cameras.
- Search historical observations across cameras.
- Identify the last camera where a described person was observed.
- Retrieve historical images.
- Search by clothing and object descriptions.
- Display timestamps and camera locations.

Historical CCTV recording search may also be implemented through authorized NVR playback APIs, recording exports, or supported playback streams.

VAIMS should not need to repeatedly analyze all historical footage whenever a user asks a question.

It should continuously build its own indexed visual memory.

# 11. GEMINI INTEGRATION — NEW RESPONSIBILITY

Gemini should become the natural-language interface to the memory engine.

Proposed architecture:

User question
↓
Gemini interprets intent
↓
Structured search request
↓
FastAPI search service
↓
Database and visual retrieval
↓
Relevant observations and images
↓
Gemini generates an evidence-based response
↓
Frontend displays results

Example:

User:
"Where was the person wearing a white shirt last seen?"

Gemini generates a structured request:

{
  "action": "search_person",
  "attributes": {
    "clothing": "white shirt",
    "category": "person"
  },
  "search_sources": [
    "live_camera",
    "historical_memory"
  ]
}

FastAPI executes the request and returns actual observations.

Gemini should never invent missing timestamps, locations, or sightings.

# 12. PLANNED FRONTEND

The future VAIMS website should have these main sections:

### Overview
- Connected cameras.
- Total detected objects.
- Recent events.
- System performance.
- Latest observations.

### AI Assistant
- Natural-language questions.
- Search results.
- Historical image display.
- Last-seen information.

### Live Monitor
- Live camera feed.
- Bounding boxes.
- Tracking IDs.
- Object labels.
- Detection confidence.

### Visual Memory
- Object history.
- Person observation history.
- Historical snapshots.
- Last-seen locations.

### Timeline
- Appearance events.
- Disappearance events.
- Reappearance events.
- Movement history.

### Analytics
- Detection statistics.
- Processing FPS.
- Memory retrieval performance.
- Camera activity.

# 13. DEVELOPMENT ROADMAP

## Phase 2 — Rebuild the observation engine (NOW)

Priority tasks:

1. Inspect existing Python camera/detection code.
2. Inspect FastAPI backend.
3. Inspect SQLite schema.
4. Inspect Gemini integration.
5. Implement continuous video processing.
6. Integrate YOLO and ByteTrack.
7. Implement independent multi-object tracking.
8. Implement appearance and disappearance events.
9. Implement periodic observations.
10. Save individual object crops.
11. Build reliable historical observation storage.

## Phase 3 — Visual memory intelligence

1. Improve object history.
2. Implement location and zone tracking.
3. Add visual embeddings.
4. Implement CLIP/SigLIP retrieval.
5. Search objects using natural-language descriptions.
6. Retrieve historical images.
7. Connect Gemini to the retrieval system.

## Phase 4 — Frontend integration

1. Build live camera monitoring.
2. Build visual memory timeline.
3. Display individual object histories.
4. Display historical images.
5. Implement conversational search.
6. Display last-seen information.

## Phase 5 — Multi-camera CCTV integration

1. Implement RTSP camera connections.
2. Support multiple camera streams.
3. Assign camera IDs and locations.
4. Centralize observation storage.
5. Implement cross-camera visual retrieval.
6. Explore NVR historical recording integration.

## Phase 6 — Research and performance evaluation

Measure:
- Object detection precision.
- Object detection recall.
- Tracking performance.
- Processing FPS.
- Observation frequency.
- Event detection accuracy.
- Memory retrieval accuracy.
- Search response time.
- False matches.

Test:
- Multiple simultaneous objects.
- Different lighting conditions.
- Occlusion.
- Objects leaving and re-entering.
- Similar-looking objects.
- Long-duration camera monitoring.

The final project should demonstrate measurable performance rather than relying on a successful visual demonstration alone.

# 14. IMMEDIATE NEXT ACTION

Before writing replacement code, inspect the existing VAIMS project.

Required files:

1. YOLO/camera detection Python file.
2. FastAPI backend (`main.py` or equivalent).
3. Database models or SQLite schema.
4. Gemini integration code.
5. Frontend files, if already created.

Alternatively, provide the complete project as a ZIP archive.

The existing implementation must be inspected before deciding which components to retain, modify, or replace.

The goal is to preserve working components while rebuilding the unreliable perception and memory pipeline.

# 15. PROJECT DEVELOPMENT PRINCIPLES

These principles should guide future development:

1. The observation engine must work independently of Gemini.
2. Never rely on a single screenshot to represent an entire observation period.
3. Every tracked object must have an independent observation history.
4. Preserve historical observations instead of overwriting them.
5. Store timestamps and camera IDs with visual evidence.
6. Distinguish current visibility from last-seen information.
7. Handle missing detections and occlusion intelligently.
8. Gemini must answer using retrieved evidence.
9. Never fabricate observations or locations.
10. Optimize measurable performance before adding unnecessary AI complexity.
11. Preserve the existing working project where possible.
12. Build the system incrementally and test every major component.

---

# FINAL PROJECT VISION

VAIMS is intended to become a searchable visual memory platform.

It continuously observes an environment, records meaningful visual events, builds historical memory, and allows users to retrieve information through natural-language questions.

The immediate objective is to transform the current screenshot-based prototype into a reliable continuous multi-object observation and tracking system.

**Current priority: Fix perception and memory first. Improve AI interaction second. Expand to CCTV infrastructure afterward.**

The most important principle:

**VAIMS should remember what happens, not just take pictures when something appears.**
