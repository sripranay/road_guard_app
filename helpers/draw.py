# helpers/draw.py
import cv2

def draw_boxes(img_bgr, detections, class_names):
    """
    detections: list of (x1, y1, x2, y2, cls_id)
    Draws *label only* (no confidence), using rectangles.
    """
    for (x1, y1, x2, y2, cid) in detections:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        label = class_names.get(cid, f"id:{cid}")
        # box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 200, 0), 2)
        # text bg
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_bgr, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 200, 0), -1)
        # text (label only, no prob)
        cv2.putText(img_bgr, label, (x1 + 3, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return img_bgr
