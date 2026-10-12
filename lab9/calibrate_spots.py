#!/usr/bin/env python3
"""Interactive one-time calibration of parking-spot boundaries (the painted solid lines)
for a fixed camera video. Run this LOCALLY (needs a display / X11) once per video.

For each parking spot, click its 4 corners (in order) on the reference frame, then
press SPACE to confirm the spot and start the next one. Controls:

    left click   add a corner to the current spot
    SPACE        finish current spot (needs 4 points), start a new one
    u            undo last point (or remove last finished spot if none pending)
    r            reset current in-progress spot
    s            save and quit
    q / ESC      quit without saving

Usage:
    python3 calibrate_spots.py data/data1.mp4 [--time 5.0] [--out spots/data1.json]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WINDOW = "calibrate (click 4 corners per spot, SPACE=next spot, s=save, u=undo, q=quit)"


def grab_frame(video_path: Path, t: float):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read frame at t={t}s from {video_path}")
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--time", type=float, default=5.0, help="timestamp (s) of the reference frame to calibrate on")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out_path = args.out or Path("spots") / f"{args.video.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frame = grab_frame(args.video, args.time)
    base = frame.copy()

    spots: list[list[list[int]]] = []
    current: list[list[int]] = []

    def redraw():
        vis = base.copy()
        for i, poly in enumerate(spots):
            pts = poly
            cv2.polylines(vis, [np.array(pts)], True, (0, 255, 255), 2)
            cx = int(sum(p[0] for p in pts) / len(pts))
            cy = int(sum(p[1] for p in pts) / len(pts))
            cv2.putText(vis, str(i + 1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        for p in current:
            cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
        if len(current) > 1:
            cv2.polylines(vis, [np.array(current)], False, (0, 0, 255), 2)
        cv2.putText(vis, f"spots saved: {len(spots)}  current pts: {len(current)}/4",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(WINDOW, vis)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(current) < 4:
                current.append([x, y])
                redraw()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord(" "):
            if len(current) == 4:
                spots.append(current.copy())
                current.clear()
                redraw()
        elif key == ord("u"):
            if current:
                current.pop()
            elif spots:
                spots.pop()
            redraw()
        elif key == ord("r"):
            current.clear()
            redraw()
        elif key == ord("s"):
            break
        elif key in (ord("q"), 27):
            print("quit without saving")
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    out_path.write_text(json.dumps({
        "video": str(args.video),
        "calibration_time_s": args.time,
        "frame_size": [base.shape[1], base.shape[0]],
        "spots": [{"id": i + 1, "polygon": poly} for i, poly in enumerate(spots)],
    }, indent=2, ensure_ascii=False))
    print(f"saved {len(spots)} spots -> {out_path}")


if __name__ == "__main__":
    main()
