"""
detect_dumping.py — SAM3(오픈보캐뷸러리 텍스트 프롬프트 탐지) + YOLO 기반 무단투기(쓰레기 방치) 탐지

이전 버전(TACO/COCO YOLO + SAHI)의 문제:
  - 고정된 클래스 집합 + bbox 회귀 방식이라 "찌그러진 캔"(학습 데이터와 형태가 다름),
    "옆으로 넘어진 컵"(평소와 다른 자세) 같은 흔치 않은 케이스를 잘 놓쳤다.
  - TACO 단독으론 컵을, COCO 단독으론 캔을 놓쳐서 두 모델을 병행해야 했는데도
    문고리 등 고정 사물을 오탐하는 문제가 남아 있었다.

이번 방법 (test_sam3_litter.py에서 검증):
  1) SAM3의 "promptable concept segmentation"으로 "trash"라는 포괄적 텍스트 프롬프트를
     매 프레임에 걸어 그 개념에 맞는 모든 인스턴스를 찾는다.
     -> 특정 클래스명("cup")보다 오히려 "trash"가 자세가 이상한 물건까지 더 잘 잡음
        (찌그러진 캔 0.92, 옆으로 넘어진 컵 0.44로 확인. 둘 다 기존 TACO/COCO는 실패했던 케이스).
  2) 사람 위치는 별도의 가벼운 전체프레임 YOLO(사람만)로 매 샘플마다 구한다.
     -> SAM3엔 "person" 개념이 따로 없고, 사람 탐지는 속도/정확도 모두 기존 YOLO가 충분하므로 분리 유지.
  3) 같은 물건을 여러 샘플에 걸쳐 추적하다가, 일정 시간 이상 존재했고 최근 일정 시간
     동안 어떤 사람과도 충분히 떨어져 있으면 "방치" 알림을 1회 발생시킨다.
     (SAM3 video predictor의 자동 추적은 "프롬프트를 건 첫 프레임에 있던 것만" 추적하고
      영상 중간에 새로 나타나는 물건은 못 잡는 것으로 확인되어[test_sam3_litter_video.py],
      샘플링+자체 추적 방식을 그대로 유지한다.)

사용법:
  python detect_dumping.py video1.mp4 video2.mp4 video3.mp4 --out results

슬랙 알림을 받으려면 웹훅 URL을 환경변수로 넣고 실행:
  export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
  python detect_dumping.py video1.mp4 video2.mp4 video3.mp4 --out results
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
import torch
from PIL import Image
from ultralytics import YOLO

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# 영상 파일명(stem) -> 촬영 장소. 슬랙 알림에 "어느 위치"인지 표시하기 위함.
LOCATION_NAMES = {
    "IMG_1320": "짧은복도",
    "IMG_1321": "긴복도",
    "IMG_1324": "엘리베이터 옆",
    "0903_test1": "엘리베이터 옆 대기공간",
    "0903_test2": "회의실",
    "0903_test3": "긴 복도",
}

SAMPLE_INTERVAL_SEC = 0.5   # 이 간격으로 프레임을 뽑아 추론 (매 프레임 할 필요 없음)
SAM3_CONF = 0.3              # SAM3 "trash" 프롬프트의 신뢰도 문턱 (테스트에서 실사용 탐지는 0.35~0.92)
PERSON_CONF = 0.25
PERSON_WORK_W = 960          # 사람 탐지는 크지 않아도 되므로 가벼운 해상도로 전체 프레임 1회 추론

MATCH_DIST_FRAC = 0.05       # 프레임 대각선 대비 이 비율 이내면 같은 물체로 간주(샘플 간 매칭)
PERSON_FAR_FRAC = 0.10       # 프레임 대각선 대비 이 비율보다 멀면 "사람과 떨어짐"으로 간주
MIN_TRACK_SEC = 1.2          # 최소 이만큼 관찰된 물체만 후보
MIN_UNATTENDED_SEC = 1.2     # 최근 이만큼 계속 사람 없이 방치돼야 알림
MISS_DROP_SAMPLES = 3        # 이 샘플 수만큼 연속으로 안 보이면 트랙 종료(미알림 트랙)
CLEANUP_CONFIRM_SAMPLES = 6  # 이미 "방치" 알림이 나간 물체는 이 샘플 수(=3초)만큼 안 보여야
                              # "치워짐"으로 확정 (사람이 잠깐 가려서 순간적으로 안 보이는 것과 구분)
GENESIS_SAMPLES = 3          # 영상 시작 이 샘플 수(=1.5초) 안에 처음 보인 물건은 원래 있던 것으로 간주
ALERTED_COOLDOWN_FRAC = 0.06 # 같은 자리 중복 알림 억제 거리(대각선 대비)

# SAM3에 걸 텍스트 프롬프트. 클래스별로 하나씩 걸어서 물체마다 구체적인 라벨이
# 나오게 한다. 참고: "trash"처럼 포괄적인 프롬프트가 자세가 이상한 물건(찌그러진 캔,
# 옆으로 넘어진 컵)까지 더 잘 잡긴 하지만(test_sam3_litter.py), 라벨이 뭉뚱그려져서
# 클래스별 프롬프트를 우선 사용한다.
SAM3_PROMPTS = ["tissue", "snack bag", "can", "plastic bottle", "paper cup"]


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


def iter_tiles(w, h, rows, cols, overlap=0.15):
    """프레임을 rows x cols 로 나눈 (x, y, w, h) 목록. 경계에 걸친 물체를 놓치지
    않도록 이웃 타일과 overlap 비율만큼 겹치게 자른다."""
    if rows <= 1 and cols <= 1:
        return [(0, 0, w, h)]
    tw, th = w / cols, h / rows
    ox, oy = tw * overlap, th * overlap
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * tw - ox))
            y0 = max(0, int(r * th - oy))
            x1 = min(w, int((c + 1) * tw + ox))
            y1 = min(h, int((r + 1) * th + oy))
            tiles.append((x0, y0, x1 - x0, y1 - y0))
    return tiles


def nms(objs, iou_thresh=0.5):
    """겹치는 타일에서 같은 물체가 중복으로 잡히므로 IoU로 정리한다."""
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    kept = []
    for ob in sorted(objs, key=lambda o: -o["conf"]):
        if all(iou(ob["bbox"], k["bbox"]) < iou_thresh for k in kept
               if k["label"] == ob["label"]):
            kept.append(ob)
    return kept


def frame_diagonal(w, h):
    return float(np.hypot(w, h))


def send_slack_alert(webhook_url, video_name, location, time_sec, label, status="DUMPED"):
    if status == "CLEANED_UP":
        text = f":white_check_mark: *방치된 쓰레기가 치워짐* — {location} ({video_name}) @ {time_sec:.1f}s\n추정 물체: {label}"
    else:
        text = f":warning: *쓰레기 방치 의심* — {location} ({video_name}) @ {time_sec:.1f}s\n추정 물체: {label}"
    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=5)
        if resp.status_code != 200:
            print(f"  [경고] 슬랙 알림 전송 실패: HTTP {resp.status_code}")
    except requests.RequestException as e:
        print(f"  [경고] 슬랙 알림 전송 실패: {e}")


def process_video(video_path: Path, sam3_processor: Sam3Processor, person_model: YOLO, out_dir: Path,
                   slack_webhook=None, prompts=SAM3_PROMPTS, tile_grid=(1, 1)):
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
        # 이 t_sec은 플레이어(브라우저/ffmpeg -ss)가 재생하는 시각과 일치한다.
        # 촬영본 일부는 edit list가 있어 ffprobe의 원시 PTS가 음수로 시작하지만
        # (2층긴복도 -6.167초), 플레이어와 OpenCV 모두 edit list를 반영한 뒤의
        # 기준을 쓰므로 여기서 따로 보정하면 오히려 어긋난다. 실제 프레임에
        # bbox를 그려 확인함(view/sync_lab6_events.py 주석 참고).
        t_sec = frame_idx / fps

        # 1) 사람 위치: 가벼운 전체 프레임 추론 (원본 해상도까지 필요 없음)
        person_frame = cv2.resize(frame, (PERSON_WORK_W, person_work_h))
        pres = person_model.predict(source=person_frame, conf=PERSON_CONF, classes=[0], verbose=False)[0]
        person_centers = []
        if pres.boxes is not None and len(pres.boxes) > 0:
            xyxy = pres.boxes.xyxy.cpu().numpy() / person_scale
            for x1, y1, x2, y2 in xyxy:
                person_centers.append(((x1 + x2) / 2, (y1 + y2) / 2))

        # 2) 후보 물건: SAM3 텍스트 프롬프트로 탐지.
        #    4K 프레임을 통째로 넣으면 모델 입력 해상도로 줄어들면서 작은 물체가
        #    사라진다(3840x2160에서 70x30px짜리 카드는 어떤 프롬프트로도 안 잡혔고,
        #    같은 프레임을 1000x600으로 잘라 넣으니 0.89로 잡혔다).
        #    그래서 tile_grid가 지정되면 겹치도록 잘라 타일별로 추론한 뒤
        #    좌표를 원본 기준으로 되돌리고 NMS로 중복을 정리한다.
        cur_objs = []
        for (tx, ty, tw_, th_) in iter_tiles(w0, h0, tile_grid[0], tile_grid[1]):
            sub = frame[ty:ty + th_, tx:tx + tw_]
            state = sam3_processor.set_image(
                Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)))
            for prompt in prompts:
                sam3_processor.reset_all_prompts(state)
                state = sam3_processor.set_text_prompt(state=state, prompt=prompt)
                boxes = state["boxes"].cpu().tolist() if len(state.get("boxes", [])) else []
                scores = state["scores"].cpu().tolist() if len(state.get("scores", [])) else []
                for (x1, y1, x2, y2), score in zip(boxes, scores):
                    x1, y1, x2, y2 = x1 + tx, y1 + ty, x2 + tx, y2 + ty
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    cur_objs.append({"bbox": (x1, y1, x2, y2), "centroid": (cx, cy),
                                      "label": prompt, "conf": float(score)})
        cur_objs = nms(cur_objs)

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

        # 4) 오래 안 보인 트랙 정리. 이미 "방치" 알림이 나간 물체는 더 오래 기다렸다가
        #    (CLEANUP_CONFIRM_SAMPLES) 없어진 게 확실하면 "치워짐" 알림을 낸다.
        stale = []
        for tid, tb in tracked.items():
            miss = sample_idx - tb["last_sample"]
            threshold = CLEANUP_CONFIRM_SAMPLES if tb["alerted"] else MISS_DROP_SAMPLES
            if miss > threshold:
                stale.append(tid)
        for tid in stale:
            tb = tracked[tid]
            if tb["alerted"]:
                label = f"{tb['label']}({tb['conf']:.2f})"
                print(f"[CLEANED] {video_path.name} @ {t_sec:.1f}s — 방치됐던 쓰레기가 치워짐 (추정: {label})")
                if slack_webhook:
                    location = LOCATION_NAMES.get(video_path.stem, video_path.stem)
                    send_slack_alert(slack_webhook, video_path.name, location, t_sec, label, status="CLEANED_UP")
                events.append({
                    "video": video_path.name, "event_id": tid,
                    "time_sec": round(t_sec, 2),
                    "label": label, "bbox": [round(float(v), 1) for v in tb["bbox"]],
                    "status": "CLEANED_UP",
                })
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
                    "status": "DUMPED",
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
    ap.add_argument("--out", default="results")
    ap.add_argument("--person-model", default="/home/kevin/naver/lab2/yolo11n.pt",
                     help="사람 위치를 찾는 모델 (COCO 클래스 0=person). SAM3엔 person 개념이 없으므로 별도 유지")
    ap.add_argument("--prompts", nargs="+", default=SAM3_PROMPTS,
                     help="SAM3에 걸 텍스트 프롬프트 목록. 찾으려는 물체가 기본 목록에 "
                          "없으면 지정한다 (예: --prompts box \"cardboard box\" card)")
    ap.add_argument("--tiles", default="1x1",
                     help="프레임을 나눠 타일별로 추론한다 (예: 4x4). 4K 영상에서 "
                          "카드처럼 작은 물체는 통짜 추론으로는 잡히지 않는다")
    ap.add_argument("--slack-webhook", default=default_slack_webhook(),
                     help="알림 발생 시 전송할 슬랙 웹훅 URL (기본값: SLACK_WEBHOOK_URL 환경변수, 없으면 slack_webhook.txt)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_grid = tuple(int(v) for v in args.tiles.lower().split("x"))
    if len(tile_grid) != 2:
        raise SystemExit(f"--tiles 형식은 행x열 입니다 (받은 값: {args.tiles})")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"
    sam3_model = build_sam3_image_model(bpe_path=bpe_path)
    sam3_processor = Sam3Processor(sam3_model, confidence_threshold=SAM3_CONF)
    person_model = YOLO(args.person_model)

    if not args.slack_webhook:
        print("[안내] SLACK_WEBHOOK_URL이 설정되지 않아 슬랙 알림 없이 진행합니다.")

    all_events = []
    for v in args.videos:
        vp = Path(v)
        print(f"\n=== 처리 중: {vp.name} ===")
        events = process_video(vp, sam3_processor, person_model, out_dir,
                                slack_webhook=args.slack_webhook, prompts=args.prompts,
                                tile_grid=tile_grid)
        all_events.extend(events)

    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "event_id", "time_sec", "label", "bbox", "status"])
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
            times = ", ".join(f"{e['time_sec']}s({e['label']})[{e['status']}]" for e in evts)
            print(f"- {vname}: {len(evts)}건 -> {times}")


if __name__ == "__main__":
    main()
