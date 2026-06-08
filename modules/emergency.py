import cv2
import numpy as np
import time

# COCO classes that hint at emergency vehicle (YOLOv8n COCO has no 'ambulance' class)
# We detect: car(2), truck(7), bus(5) — and use color/context heuristics
# For hackathon: car + truck + bus trigger alert; label them as potential emergency
VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}

# We also keep a simple "emergency state" tracker
_emergency_state = {
    "active": False,
    "triggered_at": 0,
    "duration": 8,  # seconds green corridor stays active
}


def detect_emergency(frame, results):
    """
    Detect emergency vehicles (ambulance heuristic: any large vehicle).
    In real deployment, use a fine-tuned model with ambulance class.
    Returns: (annotated_frame, emergency_bool)
    """
    emergency_detected = False
    h, w = frame.shape[:2]

    for r in results:
        if r.boxes is None:
            continue
        boxes  = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(boxes, classes, confs):
            if int(cls) not in VEHICLE_CLASSES or conf < 0.4:
                continue

            x1, y1, x2, y2 = map(int, box)
            label = VEHICLE_CLASSES[int(cls)]

            # Heuristic: large vehicles (bus/truck) or any vehicle in center lane
            # In hackathon context — treat bus/truck as possible emergency
            is_emergency = int(cls) in [5, 7]  # bus or truck

            if is_emergency:
                emergency_detected = True
                color = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, "EMERGENCY VEHICLE", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Draw flashing border around entire frame
                _draw_emergency_border(frame)

            else:
                # Regular vehicle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 180, 0), 1)
                cv2.putText(frame, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 180, 0), 1)

    # Update state
    if emergency_detected:
        _emergency_state["active"] = True
        _emergency_state["triggered_at"] = time.time()
    elif _emergency_state["active"]:
        if time.time() - _emergency_state["triggered_at"] > _emergency_state["duration"]:
            _emergency_state["active"] = False

    # If corridor is active (residual), show green overlay
    if _emergency_state["active"] and not emergency_detected:
        _draw_green_corridor(frame)

    return frame, _emergency_state["active"]


def _draw_emergency_border(frame):
    h, w = frame.shape[:2]
    thickness = 8
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), thickness)
    cv2.putText(frame, "!! GREEN CORRIDOR ACTIVE !!",
                (w // 2 - 200, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 80), 2)


def _draw_green_corridor(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 200, 0), 4)
    cv2.putText(frame, "GREEN CORRIDOR ACTIVE",
                (w // 2 - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 60), 2)


def is_corridor_active():
    return _emergency_state["active"]
