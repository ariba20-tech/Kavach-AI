import cv2
import numpy as np

# COCO class index for person
PERSON_CLASS = 0

def detect_crowd(frame, results, zones):
    """
    Detect people in polygon zones and draw overlays.
    Returns annotated frame and zone counts dict.
    zones: dict { name: (x1,y1,x2,y2) }
    """
    counts = {z: 0 for z in zones}
    h, w = frame.shape[:2]

    # Scale zones to actual frame size (zones defined for 640x480, scale if needed)
    scale_x = w / 640
    scale_y = h / 480

    scaled_zones = {}
    for name, (zx1, zy1, zx2, zy2) in zones.items():
        scaled_zones[name] = (
            int(zx1 * scale_x), int(zy1 * scale_y),
            int(zx2 * scale_x), int(zy2 * scale_y)
        )

    person_centers = []

    for r in results:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(boxes, classes, confs):
            if int(cls) != PERSON_CLASS or conf < 0.35:
                continue

            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            person_centers.append((cx, cy))

            # Draw person bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 80), 2)
            cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 80), 1)

            # Check zone
            for zone_name, (zx1, zy1, zx2, zy2) in scaled_zones.items():
                if zx1 < cx < zx2 and zy1 < cy < zy2:
                    counts[zone_name] += 1

    # Draw zones with fill overlay
    zone_colors = {
        "Entry":   (0, 200, 80),
        "Sanctum": (0, 80, 255),
        "Exit":    (255, 140, 0),
    }
    overlay = frame.copy()
    for zone_name, (zx1, zy1, zx2, zy2) in scaled_zones.items():
        color = zone_colors.get(zone_name, (200, 200, 200))
        count = counts[zone_name]

        # Fill color changes red if overcrowded
        if zone_name == "Sanctum" and count > 10:
            fill_color = (0, 0, 220)
        else:
            fill_color = tuple(c // 5 for c in color)

        cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), fill_color, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), color, 2)

        label = f"{zone_name}: {count}"
        cv2.putText(frame, label, (zx1 + 4, zy1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        # Overcrowded warning
        if zone_name == "Sanctum" and count > 10:
            cv2.putText(frame, "!! OVERCROWDED !!", (zx1 + 4, zy2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    return frame, counts


def build_heatmap(frame, results, alpha=0.55):
    """
    Overlay a density heatmap of detected persons on the frame.
    """
    h, w = frame.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for r in results:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(boxes, classes, confs):
            if int(cls) != PERSON_CLASS or conf < 0.3:
                continue
            x1, y1, x2, y2 = map(int, box)
            cx = np.clip((x1 + x2) // 2, 0, w - 1)
            cy = np.clip((y1 + y2) // 2, 0, h - 1)

            # Gaussian blob around person center
            bw, bh = max(40, (x2 - x1)), max(60, (y2 - y1))
            x_start = max(0, cx - bw)
            x_end   = min(w, cx + bw)
            y_start = max(0, cy - bh)
            y_end   = min(h, cy + bh)

            for iy in range(y_start, y_end):
                for ix in range(x_start, x_end):
                    dist = ((ix - cx) / bw) ** 2 + ((iy - cy) / bh) ** 2
                    heat[iy, ix] += max(0, 1.0 - dist)

    if heat.max() > 0:
        heat = (heat / heat.max() * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        mask = heat > 10
        frame[mask] = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)[mask]

    return frame
