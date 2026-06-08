import cv2
import time
import random
import string

# COCO vehicle classes
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Violation types and fines (INR)
VIOLATION_TYPES = {
    "No Parking":    500,
    "Wrong Way":     1000,
    "Obstruction":   750,
    "Expired Permit":500,
}

_fine_counter = [0]


def _generate_fine_id():
    _fine_counter[0] += 1
    suffix = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"KVH-{time.strftime('%Y%m%d')}-{_fine_counter[0]:03d}-{suffix}"


def _mock_plate():
    """Generate a mock KA vehicle plate."""
    dist = random.randint(1, 9)
    series = ''.join(random.choices(string.ascii_uppercase, k=2))
    num = random.randint(1000, 9999)
    return f"KA {dist:02d} {series} {num}"


def detect_violations(frame, results, red_zone, timers, violations):
    """
    Detect vehicles parked in red zone for > HOLD_SECONDS seconds.
    Returns: (annotated_frame, updated_violations_list)
    
    red_zone: (x1, y1, x2, y2)
    timers:   dict { box_key: first_seen_time }
    violations: list of violation dicts
    """
    HOLD_SECONDS = 10  # seconds before issuing fine
    rx1, ry1, rx2, ry2 = red_zone
    h, w = frame.shape[:2]

    # Scale red zone to frame
    scale_x = w / 640
    scale_y = h / 480
    rx1s = int(rx1 * scale_x)
    ry1s = int(ry1 * scale_y)
    rx2s = int(rx2 * scale_x)
    ry2s = int(ry2 * scale_y)

    # Draw red zone
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1s, ry1s), (rx2s, ry2s), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.rectangle(frame, (rx1s, ry1s), (rx2s, ry2s), (0, 0, 255), 2)
    cv2.putText(frame, "RED ZONE — No Parking", (rx1s + 4, ry1s + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 2)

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

            # Check if vehicle is in red zone
            if rx1s < cx < rx2s and ry1s < cy < ry2s:
                box_key = f"{cx//20}_{cy//20}"  # bucket key (stable across frames)
                active_keys.add(box_key)

                now = time.time()
                if box_key not in timers:
                    timers[box_key] = now

                elapsed = now - timers[box_key]
                remaining = max(0, HOLD_SECONDS - elapsed)

                # Draw violation box
                color = (0, 140, 255) if remaining > 0 else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                if remaining > 0:
                    cv2.putText(frame, f"MONITORING {remaining:.1f}s", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 2)
                else:
                    cv2.putText(frame, "VIOLATION! TICKETED", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

                    # Issue fine if not already issued for this box
                    already = any(v.get("_box_key") == box_key for v in violations)
                    if not already:
                        vtype = random.choice(list(VIOLATION_TYPES.keys()))
                        fine_amt = VIOLATION_TYPES[vtype]
                        violations.append({
                            "fine_id":   _generate_fine_id(),
                            "plate":     _mock_plate(),
                            "type":      vtype,
                            "zone":      "Red Zone",
                            "fine_inr":  fine_amt,
                            "status":    "UNPAID",
                            "time":      time.strftime("%H:%M:%S"),
                            "_box_key":  box_key,
                        })

    # Clean stale timers for vehicles that left
    stale = [k for k in timers if k not in active_keys]
    for k in stale:
        del timers[k]

    return frame, violations
