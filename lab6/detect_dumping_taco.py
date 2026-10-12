"""
detect_dumping_taco.py — SAHI(타일 분할 추론) + TACO/COCO YOLO 앙상블 기반 무단투기 탐지.

detect_dumping.py(SAM3 버전)와의 성능 비교를 위해 SAM3 도입 이전의 "기존 방식"을
그대로 보존해둔 파일. 로직(추적/방치 판정/슬랙/H.264 재인코딩)은 SAM3 버전과 동일하고,
"후보 물건을 찾는 방식"만 다르다:
  - TACO(60종 쓰레기 클래스)로 학습된 YOLOv8m + COCO 학습 YOLO(병/컵/그릇 클래스)를
    SAHI로 원본 해상도 그대로 병행 추론해서 후보를 모은다.

사용법:
  python detect_dumping_taco.py video1.mp4 video2.mp4 video3.mp4 --out results_taco

슬랙 알림을 받으려면 웹훅 URL을 환경변수로 넣고 실행:
  export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
  python detect_dumping_taco.py video1.mp4 video2.mp4 video3.mp4 --out results_taco
"""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# 영상 파일명(stem) -> 촬영 장소. 슬랙 알림에 "어느 위치"인지 표시하기 위함.
LOCATION_NAMES = {
    "IMG_1320": "짧은복도",
    "IMG_1321": "긴복도",
    "IMG_1324": "엘리베이터 옆",
    "0903_test1": "엘리베이터 옆 대기공간",
    "0903_test2": "회의실",
    "0903_test3": "긴 복도",
}

SAMPLE_INTERVAL_SEC = 0.5   # 이 간격으로 프레임을 뽑아 SAHI 추론 (매 프레임 할 필요 없음)
SLICE_SIZE = 640
OVERLAP_RATIO = 0.2
SAHI_CONF = 0.12  # TACO 모델은 COCO보다 전반적으로 신뢰도가 낮게 나오는 경향이 있어 완화
COCO_SAHI_CONF = 0.25  # COCO 모델은 TACO보다 신뢰도가 높게 나오므로 문턱을 높여 오탐(문고리 등) 억제
PERSON_CONF = 0.25
PERSON_WORK_W = 960          # 사람 탐지는 크지 않아도 되므로 가벼운 해상도로 전체 프레임 1회 추론

MATCH_DIST_FRAC = 0.05       # 프레임 대각선 대비 이 비율 이내면 같은 물체로 간주(샘플 간 매칭)
PERSON_FAR_FRAC = 0.10       # 프레임 대각선 대비 이 비율보다 멀면 "사람과 떨어짐"으로 간주
MIN_TRACK_SEC = 1.2          # 최소 이만큼 관찰된 물체만 후보
MIN_UNATTENDED_SEC = 1.2     # 최근 이만큼 계속 사람 없이 방치돼야 알림
MISS_DROP_SAMPLES = 3        # 이 샘플 수만큼 연속으로 안 보이면 트랙 종료
GENESIS_SAMPLES = 3          # 영상 시작 이 샘플 수(=1.5초) 안에 처음 보인 물건은 원래 있던 것으로 간주
ALERTED_COOLDOWN_FRAC = 0.06 # 같은 자리 중복 알림 억제 거리(대각선 대비)

# TACO(Trash Annotations in Context) 데이터셋의 60개 클래스 - 전부 쓰레기 카테고리라
# 가구/구조물 오탐이 애초에 섞일 수 없다(COCO처럼 chair/tv 등을 걸러낼 필요가 없음).
LITTER_CLASSES = {
    "Aluminium foil", "Battery", "Aluminium blister pack", "Carded blister pack",
    "Other plastic bottle", "Clear plastic bottle", "Glass bottle", "Plastic bottle cap",
    "Metal bottle cap", "Broken glass", "Food Can", "Aerosol", "Drink can", "Toilet tube",
    "Other carton", "Egg carton", "Drink carton", "Corrugated carton", "Meal carton",
    "Pizza box", "Paper cup", "Disposable plastic cup", "Foam cup", "Glass cup",
    "Other plastic cup", "Food waste", "Glass jar", "Plastic lid", "Metal lid",
    "Other plastic", "Magazine paper", "Tissues", "Wrapping paper", "Normal paper",
    "Paper bag", "Plastified paper bag", "Plastic film", "Six pack rings", "Garbage bag",
    "Other plastic wrapper", "Single-use carrier bag", "Polypropylene bag", "Crisp packet",
    "Spread tub", "Tupperware", "Disposable food container", "Foam food container",
    "Other plastic container", "Plastic glooves", "Plastic utensils", "Pop tab",
    "Rope & strings", "Scrap metal", "Shoe", "Squeezable tube", "Plastic straw",
    "Paper straw", "Styrofoam piece", "Unlabeled litter", "Cigarette",
}

# TACO 모델은 세워지지 않은/각도가 특이한 컵·병을 잘 놓친다.
# 반대로 COCO 모델은 이런 흔한 형태의 물건은 신뢰도 높게 잘 잡으므로 보조 후보로 병행 사용.
# (의자/모니터 등 가구 클래스는 넣지 않아 COCO 특유의 오탐을 배제)
COCO_LITTER_CLASSES = {"bottle", "cup", "bowl"}


def frame_diagonal(w, h):
    return float(np.hypot(w, h))


SLACK_WEBHOOK_FILE = Path(__file__).parent / "slack_webhook.txt"


def default_slack_webhook():
    """SLACK_WEBHOOK_URL 환경변수 우선, 없으면 로컬 slack_webhook.txt를 읽는다.
    (매번 export를 잊어버려도 알림이 누락되지 않도록 하기 위함. 웹훅 값 자체는
    소스 코드에 직접 넣지 않고 별도 파일로 분리해 코드 공유 시 노출을 줄인다.)"""
    env_val = os.environ.get("SLACK_WEBHOOK_URL")
    if env_val:
        return env_val
    if SLACK_WEBHOOK_FILE.exists():
        return SLACK_WEBHOOK_FILE.read_text().strip() or None
    return None


def send_slack_alert(webhook_url, video_name, location, time_sec, label):
    text = f":warning: *쓰레기 방치 의심* — {location} ({video_name}) @ {time_sec:.1f}s\n추정 물체: {label}"
    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=5)
        if resp.status_code != 200:
            print(f"  [경고] 슬랙 알림 전송 실패: HTTP {resp.status_code}")
    except requests.RequestException as e:
        print(f"  [경고] 슬랙 알림 전송 실패: {e}")


def process_video(video_path: Path, sahi_model, coco_litter_model, person_model: YOLO, out_dir: Path,
                   slack_webhook=None):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    diag = frame_diagonal(w0, h0)
    match_dist = MATCH_DIST_FRAC * diag
    person_far_dist = PERSON_FAR_FRAC * diag
    alerted_cooldown_dist = ALERTED_COOLDOWN_FRAC * diag
    person_scale = PERSON_WORK_W / w0
    person_work_h = int(round(h0 * person_scale))

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    out_video_path = out_dir / f"annotated_{video_path.stem}.mp4"
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), max(fps / round(fps * SAMPLE_INTERVAL_SEC), 1.0),
                              (w0, h0))

    frame_step = max(1, round(fps * SAMPLE_INTERVAL_SEC))

    tracked = {}
    next_id = 0
    events = []
    alerted_centroids = []

    sample_idx = 0
    frame_idx = 0
    while frame_idx < n_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = frame_idx / fps

        # 1) 사람 위치: 가벼운 전체 프레임 추론 (원본 해상도까지 필요 없음)
        person_frame = cv2.resize(frame, (PERSON_WORK_W, person_work_h))
        pres = person_model.predict(source=person_frame, conf=PERSON_CONF, classes=[0], verbose=False)[0]
        person_centers = []
        if pres.boxes is not None and len(pres.boxes) > 0:
            xyxy = pres.boxes.xyxy.cpu().numpy() / person_scale
            for x1, y1, x2, y2 in xyxy:
                person_centers.append(((x1 + x2) / 2, (y1 + y2) / 2))

        # 2) 후보 물건: SAHI 타일 분할로 원본 해상도 그대로 탐지 (TACO + COCO 병행)
        result = get_sliced_prediction(
            frame, sahi_model,
            slice_height=SLICE_SIZE, slice_width=SLICE_SIZE,
            overlap_height_ratio=OVERLAP_RATIO, overlap_width_ratio=OVERLAP_RATIO,
            verbose=0,
        )
        coco_result = get_sliced_prediction(
            frame, coco_litter_model,
            slice_height=SLICE_SIZE, slice_width=SLICE_SIZE,
            overlap_height_ratio=OVERLAP_RATIO, overlap_width_ratio=OVERLAP_RATIO,
            verbose=0,
        )
        cur_objs = []
        for pred in result.object_prediction_list:
            name = pred.category.name
            if name not in LITTER_CLASSES:
                continue
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            cur_objs.append({"bbox": (x1, y1, x2, y2), "centroid": (cx, cy),
                              "label": name, "conf": float(pred.score.value)})
        for pred in coco_result.object_prediction_list:
            name = pred.category.name
            if name not in COCO_LITTER_CLASSES:
                continue
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            cur_objs.append({"bbox": (x1, y1, x2, y2), "centroid": (cx, cy),
                              "label": name, "conf": float(pred.score.value)})

        # 3) 샘플 간 트랙 매칭 (클래스 + 근접도)
        used = set()
        for ob in cur_objs:
            best_id, best_d = None, match_dist
            for tid, tb in tracked.items():
                if tid in used or tb["label"] != ob["label"]:
                    continue
                d = float(np.hypot(ob["centroid"][0] - tb["centroid"][0], ob["centroid"][1] - tb["centroid"][1]))
                if d < best_d:
                    best_d, best_id = d, tid
            min_dist_to_person = min(
                (float(np.hypot(ob["centroid"][0] - pc[0], ob["centroid"][1] - pc[1])) for pc in person_centers),
                default=float("inf"),
            )
            far_from_person = min_dist_to_person > person_far_dist
            if best_id is not None:
                tb = tracked[best_id]
                tb["bbox"] = ob["bbox"]
                tb["centroid"] = ob["centroid"]
                tb["conf"] = ob["conf"]
                tb["last_sample"] = sample_idx
                tb["last_time"] = t_sec
                tb["hits"] += 1
                tb["far_run"] = tb["far_run"] + 1 if far_from_person else 0
                used.add(best_id)
            else:
                tracked[next_id] = {
                    "bbox": ob["bbox"], "centroid": ob["centroid"], "label": ob["label"], "conf": ob["conf"],
                    "first_time": t_sec, "first_sample": sample_idx, "last_sample": sample_idx, "last_time": t_sec,
                    "hits": 1, "far_run": 1 if far_from_person else 0, "alerted": False,
                }
                used.add(next_id)
                next_id += 1

        # 4) 오래 안 보인 트랙 정리
        stale = [tid for tid, tb in tracked.items() if sample_idx - tb["last_sample"] > MISS_DROP_SAMPLES]
        for tid in stale:
            del tracked[tid]

        # 5) 알림 판정: 충분히 오래 관찰됐고, 최근 계속 사람과 떨어져 있었는가
        for tid, tb in tracked.items():
            if tb["alerted"] or tb["first_sample"] <= GENESIS_SAMPLES:
                continue  # 영상 초반부터 있던 물건은 원래 있던 물건이지 투기물이 아님
                          # (첫 프레임 1장만 보면 occlusion/인식 흔들림으로 놓칠 수 있어 여유를 둠)
            duration = tb["last_time"] - tb["first_time"]
            far_duration = tb["far_run"] * SAMPLE_INTERVAL_SEC
            if duration >= MIN_TRACK_SEC and far_duration >= MIN_UNATTENDED_SEC:
                near_prev = any(
                    np.hypot(tb["centroid"][0] - pc[0], tb["centroid"][1] - pc[1]) < alerted_cooldown_dist
                    for pc in alerted_centroids
                )
                tb["alerted"] = True
                if near_prev:
                    continue
                alerted_centroids.append(tb["centroid"])
                label = f"{tb['label']}({tb['conf']:.2f})"
                events.append({
                    "video": video_path.name, "event_id": tid,
                    "time_sec": round(tb["first_time"], 2),
                    "label": label, "bbox": [round(float(v), 1) for v in tb["bbox"]],
                })
                print(f"[ALERT] {video_path.name} @ {tb['first_time']:.1f}s — 쓰레기 방치 의심 (추정: {label})")
                if slack_webhook:
                    location = LOCATION_NAMES.get(video_path.stem, video_path.stem)
                    send_slack_alert(slack_webhook, video_path.name, location, tb["first_time"], label)
                snap = frame.copy()
                x1, y1, x2, y2 = [int(v) for v in tb["bbox"]]
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(snap, f"{video_path.stem} {tb['first_time']:.1f}s {label}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imwrite(str(snap_dir / f"{video_path.stem}_evt{tid}.jpg"), snap)

        # 6) 주석 프레임 기록
        annotated = frame.copy()
        for tid, tb in tracked.items():
            x1, y1, x2, y2 = [int(v) for v in tb["bbox"]]
            color = (0, 0, 255) if tb["alerted"] else (0, 200, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            tag = f"{tb['label']} {'DUMPED?' if tb['alerted'] else ''}"
            cv2.putText(annotated, tag, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        for pc in person_centers:
            cv2.drawMarker(annotated, (int(pc[0]), int(pc[1])), (255, 180, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(annotated, f"{t_sec:5.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(annotated)

        print(f"  ...{video_path.name} {t_sec:5.1f}s / {n_frames/fps:.1f}s 처리 중", end="\r")

        sample_idx += 1
        frame_idx += frame_step

    print()
    writer.release()
    cap.release()

    # OpenCV의 mp4v(MPEG-4 Part2) 코덱은 macOS/브라우저 등에서 재생 시 초록색으로
    # 깨지는 경우가 많아, 재생 호환성이 좋은 H.264로 다시 인코딩한다.
    h264_path = out_video_path.with_name(out_video_path.stem + "_h264.mp4")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(out_video_path),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(h264_path)],
        capture_output=True,
    )
    if result.returncode == 0:
        h264_path.replace(out_video_path)
    else:
        print(f"  [경고] H.264 재인코딩 실패, mp4v 원본을 그대로 둠: {result.stderr.decode(errors='ignore')[:200]}")

    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="results_taco")
    ap.add_argument("--litter-model", default="/home/kevin/naver/lab6/taco_yolov8m.pt",
                     help="쓰레기 후보를 찾는 모델 (TACO로 학습됨, 60종 쓰레기 클래스)")
    ap.add_argument("--person-model", default="/home/kevin/naver/lab2/yolo11n.pt",
                     help="사람 위치를 찾는 모델 (COCO 클래스 0=person). TACO 모델엔 person 클래스가 없으므로 별도 유지")
    ap.add_argument("--slack-webhook", default=default_slack_webhook(),
                     help="알림 발생 시 전송할 슬랙 웹훅 URL (기본값: SLACK_WEBHOOK_URL 환경변수, 없으면 slack_webhook.txt)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.litter_model,
        confidence_threshold=SAHI_CONF, device="cuda:0",
    )
    coco_litter_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.person_model,
        confidence_threshold=COCO_SAHI_CONF, device="cuda:0",
    )
    person_model = YOLO(args.person_model)

    if not args.slack_webhook:
        print("[안내] SLACK_WEBHOOK_URL이 설정되지 않아 슬랙 알림 없이 진행합니다.")

    all_events = []
    for v in args.videos:
        vp = Path(v)
        print(f"\n=== 처리 중: {vp.name} ===")
        events = process_video(vp, sahi_model, coco_litter_model, person_model, out_dir,
                                slack_webhook=args.slack_webhook)
        all_events.extend(events)

    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "event_id", "time_sec", "label", "bbox"])
        writer.writeheader()
        for e in all_events:
            writer.writerow(e)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_events, f, ensure_ascii=False, indent=2)

    print("\n\n===== 최종 요약 =====")
    videos_with_events = sorted({e["video"] for e in all_events})
    if not videos_with_events:
        print("무단투기 의심 이벤트가 탐지되지 않았습니다.")
    else:
        for vname in videos_with_events:
            evts = [e for e in all_events if e["video"] == vname]
            times = ", ".join(f"{e['time_sec']}s({e['label']})" for e in evts)
            print(f"- {vname}: {len(evts)}건 -> {times}")


if __name__ == "__main__":
    main()
