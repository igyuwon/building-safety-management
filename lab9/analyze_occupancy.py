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

from calibrate_spots import grab_frame

VEHICLE_CLASSES = {2, 3, 5, 7}  # coco: car, motorcycle, bus, truck
CONF_THRESH = 0.35
OVERLAP_THRESH = 0.60  # fraction of a spot's polygon area a vehicle box must cover to count as occupying it
MODEL_PATH = Path(__file__).parent / "models" / "yolov8n.pt"


def place_spot(spot, frame_shape, H=None):
    """Set the spot's polygon/mask/area in current-frame coordinates.

    H maps labeling-frame coordinates to the current frame (None = camera did not move).
    """
    h, w = frame_shape[:2]
    poly = spot["ref_polygon"]
    if H is not None:
        poly = cv2.perspectiveTransform(poly.reshape(-1, 1, 2), H).reshape(-1, 2)
    spot["polygon"] = np.round(poly).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [spot["polygon"]], 255)
    spot["mask"] = mask
    spot["area"] = cv2.countNonZero(mask)


def load_spots(spots_path: Path, frame_shape):
    data = json.loads(spots_path.read_text())
    h, w = frame_shape[:2]
    calib_w, calib_h = data["frame_size"]
    sx, sy = w / calib_w, h / calib_h
    spots = []
    for s in data["spots"]:
        ref = np.array([[round(x * sx), round(y * sy)] for x, y in s["polygon"]], dtype=np.float32)
        spot = {"id": s["id"], "ref_polygon": ref, "occupied_hits": 0, "checked": 0, "changes": []}
        place_spot(spot, frame_shape)
        spots.append(spot)
    return spots, float(data.get("calibration_time_s", 0.0))


class Stabilizer:
    """Tracks how the camera has moved relative to the frame the spots were labeled on.

    폴리곤은 라벨링 프레임 한 장 위에 그려지므로, 촬영 중 카메라가 움직이면(손으로 든
    영상 등) 그대로 쓸 수 없다. 샘플 프레임마다 라벨링 프레임과 ORB 특징점을 매칭해
    호모그래피(라벨링 프레임 → 현재 프레임)를 구하고, 그걸로 폴리곤을 옮긴다. 지나가는
    차 위의 특징점은 RANSAC 이 outlier 로 버린다. 추정이 불안정한 프레임(큰 차가 화면을
    가리는 등)은 직전의 정상 추정값을 그대로 쓴다.
    """

    MIN_INLIERS = 40

    def __init__(self, ref_frame):
        self.orb = cv2.ORB_create(4000)
        self.clahe = cv2.createCLAHE(3.0, (8, 8))  # 어두운 지하주차장에서 특징점을 더 얻기 위함
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp, self.ref_des = self._features(ref_frame)
        h, w = ref_frame.shape[:2]
        self.corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        self.max_shift = 0.25 * float(np.hypot(w, h))
        self.H = np.eye(3)
        self.failures = 0

    def _features(self, frame):
        gray = self.clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        return self.orb.detectAndCompute(gray, None)

    def update(self, frame):
        H = self._estimate(frame)
        if H is None:
            self.failures += 1
        else:
            self.H = H
        return self.H

    def _estimate(self, frame):
        kp, des = self._features(frame)
        if des is None or self.ref_des is None:
            return None
        matches = self.matcher.match(self.ref_des, des)
        if len(matches) < self.MIN_INLIERS:
            return None
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None or int(inliers.sum()) < self.MIN_INLIERS:
            return None
        # 말이 안 되는 추정(화면이 뒤집히거나 크게 날아가는 경우)은 버린다
        moved = cv2.perspectiveTransform(self.corners, H)
        if not cv2.isContourConvex(moved.astype(np.float32)):
            return None
        if float(np.linalg.norm(moved - self.corners, axis=2).max()) > self.max_shift:
            return None
        return H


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
    ap.add_argument("--model", type=Path, default=MODEL_PATH,
                    help="YOLO weights for vehicle detection (default: %(default)s)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (default: %(default)s)")
    ap.add_argument("--stabilize", action="store_true",
                    help="follow camera motion: re-align the spot polygons to every sampled frame "
                         "(for videos where the camera is not perfectly fixed)")
    ap.add_argument("--zone", default="B4", help="zone name shown in the annotated banner (default: %(default)s)")
    ap.add_argument("--capacity", type=int, default=12,
                    help="count the banner starts from before subtracting occupied spots (default: %(default)s)")
    ap.add_argument("--no-banner", action="store_true",
                    help="leave the available-count banner out of the annotated video")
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
    spots, calib_time = load_spots(args.spots, first.shape)

    stabilizer = None
    if args.stabilize:
        # 라벨링에 쓴 프레임을 같은 방식(calibrate_spots.grab_frame)으로 다시 꺼내 기준으로 삼는다
        stabilizer = Stabilizer(grab_frame(args.video, calib_time))

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))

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
            if stabilizer is not None:
                H = stabilizer.update(frame)
                for s in spots:
                    place_spot(s, frame.shape, H)

            result = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=CONF_THRESH,
                                    imgsz=args.imgsz, device=device, verbose=False)[0]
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
                was_occupied = display_occupied[i]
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
                if display_occupied[i] != was_occupied:
                    # 화면 표시가 바뀐 시각 (위 완충 때문에 실제보다 enter-sec / 3.5초쯤 늦다)
                    spots[i]["changes"].append({"t": round(frame_idx / src_fps, 1), "occupied": display_occupied[i]})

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

            if not args.no_banner:
                live_available = args.capacity - sum(display_occupied)  # 기준 대수에서 점유된 칸 수만큼 차감
                banner_text = f"{args.zone}  주차가능대수  {live_available}대"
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

    for i, s in enumerate(spots):
        s["occupied_fraction"] = s["occupied_hits"] / s["checked"] if s["checked"] else 0.0
        s["occupied"] = s["occupied_fraction"] >= 0.5
        # 클립 도중 차가 들어오거나 나가면, 다수결(occupied)과 클립이 끝날 때의 상태가 다르다
        s["occupied_at_end"] = bool(display_occupied[i])

    occupied_count = sum(1 for s in spots if s["occupied"])
    available_count = len(spots) - occupied_count

    summary = {
        "video": str(args.video),
        "spots_file": str(args.spots),
        "model": args.model.name,
        "imgsz": args.imgsz,
        "stabilize": args.stabilize,
        # 카메라 추정에 실패해 직전 값을 재사용한 샘플 수 — 많으면 폴리곤 위치를 믿기 어렵다
        "stabilize_failed_samples": stabilizer.failures if stabilizer else None,
        "frames_processed": processed,
        "total_spots": len(spots),
        "occupied": occupied_count,
        "available": available_count,
        "spots": [
            {"id": s["id"], "occupied": s["occupied"], "occupied_fraction": round(s["occupied_fraction"], 2),
             "occupied_at_end": s["occupied_at_end"], "changes": s["changes"]}
            for s in spots
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"{args.video.name}: total={len(spots)} occupied={occupied_count} available={available_count} "
          f"[{processed} frames sampled]")
    changed = [s for s in spots if s["occupied"] != s["occupied_at_end"]]
    if changed:
        print("   state at end of clip differs from the majority vote: "
              + ", ".join(f"{s['id']} ({'occupied' if s['occupied_at_end'] else 'empty'} at end)" for s in changed))
    if stabilizer and stabilizer.failures:
        print(f"   camera alignment failed on {stabilizer.failures}/{processed} sampled frames (previous alignment reused)")
    print(f"-> {out_path}")
    if args.annotate:
        print(f"-> {args.annotate}")


if __name__ == "__main__":
    main()
