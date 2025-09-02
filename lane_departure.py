#!/usr/bin/env python3
import argparse
import cv2
import numpy as np
import os
import sys

# ----------------------------
# Helper functions
# ----------------------------
def region_of_interest(img):
    """Apply trapezoid mask where lanes are expected."""
    h, w = img.shape[:2]
    mask = np.zeros_like(img)

    bottom_left = (int(w*0.1), h-1)
    bottom_right = (int(w*0.9), h-1)
    top_left = (int(w*0.4), int(h*0.6))
    top_right = (int(w*0.6), int(h*0.6))

    pts = np.array([[bottom_left, top_left, top_right, bottom_right]], np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(img, mask)

def average_slope_intercept(lines, h, slope_threshold=(0.5, 2.0)):
    """Average left and right lane lines separately, then extrapolate."""
    left, right = [], []
    if lines is None:
        return None, None

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x2 == x1:
            continue  # skip verticals
        slope = (y2-y1) / (x2-x1)
        intercept = y1 - slope * x1

        if abs(slope) < slope_threshold[0] or abs(slope) > slope_threshold[1]:
            continue

        if slope < 0:
            left.append((slope, intercept))
        else:
            right.append((slope, intercept))

    def make_line(params):
        if len(params) == 0:
            return None
        slope, intercept = np.mean(params, axis=0)
        if slope == 0:
            return None
        y1, y2 = h, int(h*0.6)
        try:
            x1 = int((y1 - intercept)/slope)
            x2 = int((y2 - intercept)/slope)
        except (OverflowError, ZeroDivisionError):
            return None
        return (x1, y1, x2, y2)

    return make_line(left), make_line(right)

def lane_center(left, right, h):
    """Return x-coordinate of lane center."""
    if left is None or right is None:
        return None
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    return (lx1 + rx1) // 2

# ----------------------------
# Preprocessing
# ----------------------------
def preprocess(frame):
    """Enhance lanes for foggy/night/crowded roads."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    mask_white = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 40, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([15, 80, 100]), np.array([40, 255, 255]))
    mask = cv2.bitwise_or(mask_white, mask_yellow)
    filtered = cv2.bitwise_and(enhanced, enhanced, mask=mask)

    return filtered

# ----------------------------
# Lane detection pipeline
# ----------------------------
def detect_lanes(frame, prev_left=None, prev_right=None, debug=False):
    h, w = frame.shape[:2]

    # Step 1: preprocess
    filtered = preprocess(frame)

    # Step 2: grayscale + blur
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Step 3: adaptive Canny edge detection
    v = np.median(blur)
    lower = int(max(50, 0.66 * v))
    upper = int(min(150, 1.33 * v))
    edges = cv2.Canny(blur, lower, upper)

    # Step 4: morphological closing
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Step 5: apply ROI
    roi_edges = region_of_interest(edges)
    if debug:
        cv2.imshow("Canny + ROI", roi_edges)

    # Step 6: Hough transform
    lines = cv2.HoughLinesP(
        roi_edges, 1, np.pi/180, 50,
        minLineLength=50, maxLineGap=250
    )
    left, right = average_slope_intercept(lines, h)

    # Step 7: fallback to previous frame
    if left is None and prev_left is not None:
        left = prev_left
    if right is None and prev_right is not None:
        right = prev_right

    # Step 8: draw results
    overlay = frame.copy()
    if left is not None:
        cv2.line(overlay, (left[0], left[1]), (left[2], left[3]), (255, 0, 0), 8)  # blue
    if right is not None:
        cv2.line(overlay, (right[0], right[1]), (right[2], right[3]), (0, 0, 255), 8)  # red

    # Step 9: lane center & warning
    lane_x = lane_center(left, right, h)
    center_x = w // 2
    if lane_x is not None:
        offset = lane_x - center_x
        cv2.circle(overlay, (lane_x, h-1), 8, (255, 255, 255), -1)
        cv2.line(overlay, (center_x, h-30), (center_x, h), (255, 255, 255), 2)
        cv2.putText(overlay, f"Offset: {offset:+d}px", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if abs(offset) > 0.08 * w:
            cv2.putText(overlay, "LANE DEPARTURE!", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    return overlay, left, right

# ----------------------------
# Processors
# ----------------------------
def process_image(in_path, out_path=None):
    img = cv2.imread(in_path)
    if img is None:
        print("❌ Error: image not found:", in_path)
        return
    result, _, _ = detect_lanes(img, debug=True)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, result)
        print("✅ Saved:", out_path)
    else:
        cv2.imshow("Lane Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def process_video(in_path, out_path=None):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("❌ Error: video not found:", in_path)
        return

    out = None
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    prev_left, prev_right = None, None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result, prev_left, prev_right = detect_lanes(frame, prev_left, prev_right)
        if out:
            out.write(result)
        else:
            cv2.imshow("Lane Detection", result)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if out:
        out.release()
        print("✅ Saved:", out_path)
    cv2.destroyAllWindows()

def process_camera(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("❌ Error: Cannot access camera")
        return

    prev_left, prev_right = None, None
    print("🎥 Press 'q' to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result, prev_left, prev_right = detect_lanes(frame, prev_left, prev_right)
        cv2.imshow("Lane Detection (Live)", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Path to input image")
    ap.add_argument("--video", help="Path to input video")
    ap.add_argument("--cam", action="store_true", help="Use webcam live feed")
    ap.add_argument("--out", help="Output path (optional)")
    args = ap.parse_args()

    if args.image:
        process_image(args.image, args.out)
    elif args.video:
        process_video(args.video, args.out)
    elif args.cam:
        process_camera()
    else:
        print("⚠️ Use --image, --video, or --cam", file=sys.stderr)
