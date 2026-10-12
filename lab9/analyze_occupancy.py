#!/usr/bin/env python3
"""Classify each calibrated parking spot as occupied/empty using YOLO vehicle detection.

Requires a spots JSON produced by calibrate_spots.py (parking-bay polygons drawn on the
painted lines of a fixed-camera video). For each sampled frame, detects vehicles and
checks how much of each spot polygon a vehicle box covers; a spot's final state is a
majority vote across all sampled frames.

Usage:
    python3 analyze_occupancy.py data/data1.mp4 --spots spots/data1.json \
        --annotate results/data1_annotated.mp4
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

VEHICLE_CLASSES = {2, 3, 5, 7}  # coco: car, motorcycle, bus, truck
CONF_THRESH = 0.35
OVERLAP_THRESH = 0.60  # fraction of a spot's polygon area a vehicle box must cover to count as occupying it
MODEL_PATH = Path(__file__).parent / "models" / "yolov8n.pt"


def load_spots(spots_path: Path, frame_shape):
    data = json.loads(spots_path.read_text())
    h, w = frame_shape[:2]
    calib_w, calib_h = data["frame_size"]
    sx, sy = w / calib_w, h / calib_h
    spots = []
    for s in data["spots"]:
        poly = np.array([[round(x * sx), round(y * sy)] for x, y in s["polygon"]], dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        area = cv2.countNonZero(mask)
        spots.append({"id": s["id"], "polygon": poly, "mask": mask, "area": area, "occupied_hits": 0, "checked": 0})
    return spots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--spots", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--annotate", type=Path, default=None, help="write an annotated debug video")
    ap.add_argument("--target-fps", type=float, default=2.0, help="sampling rate; occupancy barely changes within a short clip")
    ap.add_argument("--overlap-thresh", type=float, default=OVERLAP_THRESH,
                    help="fraction of a spot a vehicle box must cover to occupy it (default: %(default)s)")
    ap.add_argument("--enter-sec", type=float, default=1.0,
                    help="seconds a spot must stay detected before the display marks it occupied (default: %(default)s)")
    args = ap.parse_args()

    out_path = args.out or Path("results") / f"{args.video.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / args.target_fps))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ok, first = cap.read()
    if not ok:
        raise SystemExit("empty video")
    spots = load_spots(args.spots, first.shape)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(MODEL_PATH))

    writer = None
    if args.annotate:
        args.annotate.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # 원본 fps 그대로 매 프레임을 기록한다 — 판정(YOLO)은 stride 간격으로만
        # 돌리고 건너뛴 프레임은 마지막 판정 결과를 그대로 그려 넣는다. 예전처럼
        # 판정한 프레임만 기록하면 출력 영상 fps 가 src_fps/stride(예: 2fps)로
        # 떨어져 화면이 프레임 단위로 뚝뚝 끊겨 보였다.
        writer = cv2.VideoWriter(str(args.annotate), fourcc, src_fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    processed = 0
    # 어두운/각도가 나쁜 프레임에서는 YOLO가 이미 주차된 차량을 간헐적으로 놓친다
    # (검출 시 겹침률은 거의 100%인데 검출 자체가 빠지는 패턴) — 화면 표시가 매
    # 프레임 깜빡이지 않도록, 한 번 점유가 잡히면 일정 시간 검출이 끊겨도 점유
    # 상태를 유지한다. 최종 결과(occupied_hits 기반 다수결)는 원본 frame_occupied
    # 를 그대로 쓰므로 이 완충은 화면 표시에만 영향을 준다.
    display_occupied = [False] * len(spots)
    miss_streak = [0] * len(spots)
    sustain_samples = max(1, round(3.5 * args.target_fps))
    # 반대로 주차 도중 차가 옆 칸에 잠깐 걸치는 것만으로 점유 표시가 켜지지 않도록,
    # enter_samples 번 연속으로 잡혀야 점유로 표시한다.
    hit_streak = [0] * len(spots)
    enter_samples = max(1, round(args.enter_sec * args.target_fps))
    boxes = np.empty((0, 4))  # 건너뛴 프레임에도 그릴 수 있도록 최근 판정 결과를 들고 있는다

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride == 0:
            result = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=CONF_THRESH,
                                    device=device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) else np.empty((0, 4))

            frame_occupied = np.zeros(len(spots), dtype=bool)
            for x1, y1, x2, y2 in boxes.astype(int):
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                # 차 한 대는 한 칸만 차지한다 — 비스듬히 들어오는 차의 박스는 옆 칸까지
                # 80~90% 덮을 수 있어서, 임계값만으로는 옆 칸 오탐을 막을 수 없다.
                # 가장 많이 덮는 칸 하나에만 점유를 준다.
                ratios = [cv2.countNonZero(s["mask"][y1:y2, x1:x2]) / s["area"] if s["area"] > 0 else 0.0
                          for s in spots]
                best = int(np.argmax(ratios)) if ratios else -1
                if best >= 0 and ratios[best] >= args.overlap_thresh:
                    frame_occupied[best] = True

            for i, s in enumerate(spots):
                s["checked"] += 1
                if frame_occupied[i]:
                    s["occupied_hits"] += 1

            for i in range(len(spots)):
                if frame_occupied[i]:
                    hit_streak[i] += 1
                    miss_streak[i] = 0
                    if hit_streak[i] >= enter_samples:
                        display_occupied[i] = True
                else:
                    hit_streak[i] = 0
                    miss_streak[i] += 1
                    if miss_streak[i] > sustain_samples:
                        display_occupied[i] = False

            processed += 1

        if writer is not None:
            vis = frame.copy()
            for x1, y1, x2, y2 in boxes.astype(int):
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 2)
            for i, s in enumerate(spots):
                color = (0, 0, 255) if display_occupied[i] else (0, 255, 0)
                cv2.polylines(vis, [s["polygon"]], True, color, 3)
                cx, cy = s["polygon"].mean(axis=0).astype(int)
                # putText 는 좌하단 기준이라 글자 크기만큼 보정해서 폴리곤 중앙에 오게 한다
                (id_w, id_h), _ = cv2.getTextSize(str(s["id"]), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
                cv2.putText(vis, str(s["id"]), (cx - id_w // 2, cy + id_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4)

            live_available = 12 - sum(display_occupied)  # 기준 12대에서 점유된 칸 수만큼 차감
            banner_text = f"B4  주차가능대수  {live_available}대"
            font, font_scale, font_thickness = cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5
            pad_x, pad_y = 24, 24
            (text_w, text_h), baseline = cv2.getTextSize(banner_text, font, font_scale, font_thickness)
            banner_w, banner_h = text_w + pad_x * 2, text_h + baseline + pad_y * 2
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (banner_w, banner_h), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, dst=vis)
            cv2.putText(vis, banner_text, (pad_x, pad_y + text_h), font, font_scale, (255, 255, 255), font_thickness)
            writer.write(vis)

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    for s in spots:
        s["occupied_fraction"] = s["occupied_hits"] / s["checked"] if s["checked"] else 0.0
        s["occupied"] = s["occupied_fraction"] >= 0.5

    occupied_count = sum(1 for s in spots if s["occupied"])
    available_count = len(spots) - occupied_count

    summary = {
        "video": str(args.video),
        "spots_file": str(args.spots),
        "frames_processed": processed,
        "total_spots": len(spots),
        "occupied": occupied_count,
        "available": available_count,
        "spots": [
            {"id": s["id"], "occupied": s["occupied"], "occupied_fraction": round(s["occupied_fraction"], 2)}
            for s in spots
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"{args.video.name}: total={len(spots)} occupied={occupied_count} available={available_count} "
          f"[{processed} frames sampled]")
    print(f"-> {out_path}")
    if args.annotate:
        print(f"-> {args.annotate}")


if __name__ == "__main__":
    main()
