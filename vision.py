import time
from datetime import datetime

import cv2

from database import init_db
from perception import Detection, Memory

FPS = 5
TARGET_CLASSES = {
    "person": "human",
    "cell phone": "phone",
    "laptop": "laptop",
    "bottle": "bottle",
    "backpack": "bag",
    "handbag": "bag",
    "book": "notebook",
}

def detections(result):
    if result.boxes is None:
        return
    for box in result.boxes:
        name = TARGET_CLASSES.get(result.names[int(box.cls[0])])
        if name and box.id is not None:
            yield Detection(name, int(box.id[0]), float(box.conf[0]),
                            tuple(map(int, box.xyxy[0].tolist())))


def run():
    from ultralytics import YOLO

    init_db()
    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(0)
    memory = None
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam 0")
        memory = Memory()
        next_frame = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Webcam stopped delivering frames")
            now = time.monotonic()
            if now < next_frame:
                continue  # Drain the camera buffer between inference frames.
            next_frame = now + 1 / FPS
            timestamp = datetime.now().isoformat(" ", timespec="milliseconds")
            result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                 conf=0.50, verbose=False)[0]
            memory.process(frame, detections(result), now, timestamp)
            cv2.imshow("Live", result.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if memory:
            memory.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
