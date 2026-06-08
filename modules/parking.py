import cv2
import time

# COCO vehicle classes
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Virtual gate line (as fraction of frame width/height)
# Gate line at x=0.5 (center vertical line)
GATE_X_FRAC = 0.5
MIN_MOVEMENT_PX = 20  # pixels to confirm entry vs exit

_tracker = {}  # box_key -> {"last_x": ..., "side": "left"/"right", "counted": bool}
_slot_state = {"total": 40, "occupied": 0}


def get_slots():
    return _slot_state["total"] - _slot_state["occupied"]


def manual_enter():
    if _slot_state["occupied"] < _slot_state["total"]:
        _slot_state["occupied"] += 1


def manual_exit():
    if _slot_state["occupied"] > 0:
        _slot_state["occupied"] -= 1


def detect_parking_entry(frame, results):
    """
    Detect vehicles crossing the virtual gate line.
    Left-to-right = entry (decrement slots)
    Right-to-left = exit (increment slots)
    Returns: (annotated_frame, slots_free, event_str_or_None)
    """
    h, w = frame.shape[:2]
    gate_x = int(w * GATE_X_FRAC)

    # Draw gate line
    cv2.line(frame, (gate_x, 0), (gate_x, h), (255, 200, 0), 2)
    cv2.putText(frame, "VIRTUAL GATE", (gate_x + 6, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1)

    event = None
    active_keys = set()

    for r in results:
        if r.boxes is None:
            continue
        boxes   = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(boxes, classes, confs):
            if int(cls) not in VEHICLE_CLASSES or conf < 0.35:
                continue
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            bk = f"{cy // 40}"

            active_keys.add(bk)

            if bk not in _tracker:
                _tracker[bk] = {"last_x": cx, "side": "left" if cx < gate_x else "right", "counted": False}
            else:
                prev_x = _tracker[bk]["last_x"]
                prev_side = _tracker[bk]["side"]
                curr_side = "left" if cx < gate_x else "right"

                if not _tracker[bk]["counted"] and curr_side != prev_side:
                    if prev_side == "left" and curr_side == "right":
                        # Entry
                        manual_enter()
                        event = "ENTRY"
                        _tracker[bk]["counted"] = True
                    elif prev_side == "right" and curr_side == "left":
                        # Exit
                        manual_exit()
                        event = "EXIT"
                        _tracker[bk]["counted"] = True

                _tracker[bk]["last_x"] = cx
                _tracker[bk]["side"] = curr_side

            # Draw vehicle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 1)

    # Clean stale
    for k in list(_tracker.keys()):
        if k not in active_keys:
            del _tracker[k]

    # Overlay slot info
    free = get_slots()
    pct_full = _slot_state["occupied"] / _slot_state["total"]
    bar_w = int(w * 0.4)
    bar_h = 14
    bar_x, bar_y = 10, h - 30
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_color = (0, 220, 80) if pct_full < 0.7 else (0, 160, 255) if pct_full < 0.9 else (0, 0, 255)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * pct_full), bar_y + bar_h), fill_color, -1)
    cv2.putText(frame, f"Parking: {free}/{_slot_state['total']} free", (bar_x, bar_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, fill_color, 1)

    return frame, free, event
