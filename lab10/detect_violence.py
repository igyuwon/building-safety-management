#!/usr/bin/env python3
"""CCTV 영상에서 폭력(때리기) 행위 감지 — YOLO pose + ByteTrack + 룰.

판단 근거 (2층우측복도.mp4에서 확인한 패턴)
  가해자가 팔을 어깨 위로 짧게 치켜들었다 내리치는 동작을, 바로 옆 사람을 향해
  몇 초 안에 여러 번 반복한다. 피해자는 가해자에게 가려져 키포인트가 불안정하므로
  판단은 "가해자의 팔 동작 + 옆에 사람이 있다"에 둔다.

  1) 타격(strike) 후보: 한 트랙에서 손목이 어깨보다 RAISE_MIN(키 대비) 이상 올라간
     구간. 0.2~1.5초 사이로 짧아야 하고(계속 들고 있는 건 손 흔들기·기지개·오검출),
     최대 높이가 PEAK_RAISE_MIN 이상, 그 순간 상체가 서 있어야(UPRIGHT_MIN) 한다.
  2) 대상 확인: 그 구간 동안 비슷한 크기(=비슷한 거리)의 다른 사람 박스가 붙어 있고,
     올라간 손목이 그 사람 박스 근처에 있어야 한다.
  3) 이벤트: 같은 가해자의 타격이 STRIKE_GAP_SEC 이내로 MIN_STRIKES회 이상 이어지면
     폭력 1건. 유리 반사 등으로 같은 시각에 이벤트가 겹치면 타격 수가 많은 쪽만 남긴다.

오탐을 걸러낸 요소
  - 유리 반사 속 인물: 팔을 치켜드는 동작이 없어 후보가 안 나온다.
  - 영상 내내 같은 자리에 잡히는 오검출(손목이 계속 올라간 상태): 구간 길이 상한과
    주변 사람 조건에서 걸러진다.
  - 1층로비: 걸으며 휴대폰을 얼굴 높이로 드는 동작 → PEAK_RAISE_MIN, EPISODE_MIN_SEC.
  - 2층계단: 부감 시점에서 쓰러진 사람을 부축(팔을 어깨에 두름) → UPRIGHT_MIN.
  - 그 밖에 한 번만 팔을 드는 동작(손 흔들기 등)은 MIN_STRIKES에서 걸러진다.

출력 (view/manual_events.json과 같은 형식, kind="violence")
  results/<영상이름>_events.json   이벤트 목록 (time_sec=첫 타격, resolved_sec=두 사람이 떨어진 시각)
  results/<영상이름>_strikes.json  개별 타격 목록 (튜닝·검증용)
  results/<영상이름>_annotated.mp4 이벤트 구간 주석 영상 (--no-video로 생략)

사용법 (naver-yolo env — base env의 torch는 드라이버와 CUDA 버전이 안 맞음)
  python detect_violence.py <영상.mp4> [--out results] [--no-video]
"""
import argparse
import json
import pickle
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# COCO keypoint index
NOSE, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 9, 10, 11, 12
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

VID_STRIDE = 2          # 60fps 원본 기준 30fps로 분석 (타격 1회가 0.3~0.7초라 충분)
KP_CONF = 0.4           # 손목/어깨 키포인트 최소 신뢰도
RAISE_MIN = 0.03        # 손목이 어깨보다 (박스 높이 대비) 이만큼 위에 있으면 "올림"
EPISODE_MERGE_SEC = 0.2  # 올림 구간 사이 끊김을 이만큼까지는 한 구간으로 본다
EPISODE_MIN_SEC = 0.2   # 이보다 짧으면 키포인트 튐 (실제 타격 0.30~0.80s)
EPISODE_MAX_SEC = 1.5
PEAK_RAISE_MIN = 0.07   # 구간 중 최대 올림. 휴대폰 드는 동작은 0.03~0.04, 실제 타격 0.09~0.21
UPRIGHT_MIN = 0.3       # 서 있는 사람만. 부축·웅크림(부감 계단)은 0.00~0.20, 실제 가해자 0.42
SIZE_RATIO = (0.6, 1.6)  # 대상 박스 높이 / 가해자 박스 높이 (비슷한 거리의 사람만)
NEAR_GAP = 0.25          # 두 박스 가로 간격 허용치 (가해자 키 대비, 겹치면 음수)
WRIST_REACH = 0.25       # 올린 손목이 대상 박스에서 이만큼(키 대비) 안쪽이어야 함
MIN_STRIKES = 2
STRIKE_GAP_SEC = 5.0
SEPARATE_SEC = 1.0       # 마지막 타격 뒤 이만큼 연속으로 떨어져 있으면 resolved


def run_pose(video, device):
    from ultralytics import YOLO
    model = YOLO(str(Path(__file__).parent / "yolo11x-pose.pt"))
    tracks = defaultdict(dict)  # tid -> {frame: (box[4], kps[17,3])}
    for i, r in enumerate(model.track(str(video), stream=True, imgsz=1280, conf=0.3,
                                      vid_stride=VID_STRIDE, tracker="bytetrack.yaml",
                                      persist=True, verbose=False, device=device)):
        if r.boxes.id is None:
            continue
        for tid, box, kps in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.cpu().numpy(),
                                 r.keypoints.data.cpu().numpy()):
            tracks[tid][i * VID_STRIDE] = (box, kps)
    return tracks


def wrist_raise(box, kps):
    """(올림 정도, 손목 좌표, 손목 신뢰도) — 두 손목 중 더 높이 올린 쪽. 판단 불가면 None."""
    if kps[L_SH, 2] < KP_CONF and kps[R_SH, 2] < KP_CONF:
        return None
    sh_y = min(kps[j, 1] for j in (L_SH, R_SH) if kps[j, 2] >= KP_CONF)
    h = box[3] - box[1]
    best = None
    for w in (L_WR, R_WR):
        if kps[w, 2] < KP_CONF:
            continue
        r = (sh_y - kps[w, 1]) / h
        if best is None or r > best[0]:
            best = (r, kps[w, :2], kps[w, 2])
    return best


def raised_episodes(track, fps):
    """손목을 어깨 위로 올린 짧은 구간들: [(start_frame, end_frame, peak_frame, 평균 손목 신뢰도)]"""
    raised = []
    for f in sorted(track):
        wr = wrist_raise(*track[f])
        if wr and wr[0] > RAISE_MIN:
            raised.append((f, wr[0], wr[2]))
    episodes, cur = [], []
    for item in raised:
        if cur and (item[0] - cur[-1][0]) / fps > EPISODE_MERGE_SEC:
            episodes.append(cur)
            cur = []
        cur.append(item)
    if cur:
        episodes.append(cur)
    out = []
    for ep in episodes:
        dur = (ep[-1][0] - ep[0][0] + VID_STRIDE) / fps
        peak = max(ep, key=lambda x: x[1])
        if (EPISODE_MIN_SEC <= dur <= EPISODE_MAX_SEC and peak[1] >= PEAK_RAISE_MIN
                and upright(*track[peak[0]]) >= UPRIGHT_MIN):
            out.append(dict(start_frame=ep[0][0], end_frame=ep[-1][0], peak_frame=peak[0],
                            duration_sec=round(dur, 3), peak_raise=round(float(peak[1]), 3),
                            wrist_conf=round(float(np.mean([x[2] for x in ep])), 3),
                            upright=round(upright(*track[peak[0]]), 3)))
    return out


def upright(box, kps):
    """상체가 서 있는 정도: (엉덩이 y - 어깨 y) / 박스 높이. 판단 불가면 0."""
    sh = [kps[j, 1] for j in (L_SH, R_SH) if kps[j, 2] >= KP_CONF]
    hip = [kps[j, 1] for j in (L_HIP, R_HIP) if kps[j, 2] >= KP_CONF]
    if not sh or not hip:
        return 0.0
    return float((np.mean(hip) - np.mean(sh)) / (box[3] - box[1]))


def is_near(box_a, box_b):
    ha, hb = box_a[3] - box_a[1], box_b[3] - box_b[1]
    if not SIZE_RATIO[0] <= hb / ha <= SIZE_RATIO[1]:
        return False
    gap = max(box_a[0], box_b[0]) - min(box_a[2], box_b[2])
    return gap <= NEAR_GAP * ha


def find_target(tracks, tid, start, end):
    """타격 구간 동안 가해자 옆에 붙어 있고 손목이 닿는 범위에 있는 다른 트랙."""
    me = tracks[tid]
    for f in range(start, end + 1, VID_STRIDE):
        if f not in me:
            continue
        box, kps = me[f]
        wr = wrist_raise(box, kps)
        h = box[3] - box[1]
        for other, ot in tracks.items():
            if other == tid or f not in ot:
                continue
            obox = ot[f][0]
            if not is_near(box, obox):
                continue
            if wr and obox[0] - WRIST_REACH * h <= wr[1][0] <= obox[2] + WRIST_REACH * h:
                return other
    return None


def detect(tracks, fps):
    strikes = []
    for tid, track in tracks.items():
        for ep in raised_episodes(track, fps):
            target = find_target(tracks, tid, ep["start_frame"], ep["end_frame"])
            if target is not None:
                strikes.append(dict(attacker=tid, target=target, **ep))
    strikes.sort(key=lambda x: x["start_frame"])

    # 같은 가해자의 연속 타격을 한 이벤트로 묶는다
    by_attacker = defaultdict(list)
    for s in strikes:
        by_attacker[s["attacker"]].append(s)
    events = []
    for tid, ss in by_attacker.items():
        group = [ss[0]]
        for s in ss[1:] + [None]:
            if s and (s["start_frame"] - group[-1]["end_frame"]) / fps <= STRIKE_GAP_SEC:
                group.append(s)
                continue
            if len(group) >= MIN_STRIKES:
                events.append(make_event(tracks, group, fps))
            group = [s] if s else []

    # 반사 등으로 같은 시각에 겹친 이벤트는 타격 수가 많은 쪽만 남긴다
    events.sort(key=lambda e: -e["strikes"])
    kept = []
    for e in events:
        if all(e["resolved_sec"] < k["time_sec"] or e["time_sec"] > k["resolved_sec"] for k in kept):
            kept.append(e)
    kept.sort(key=lambda e: e["time_sec"])
    return strikes, kept


def make_event(tracks, group, fps):
    tid = group[0]["attacker"]
    targets = sorted({s["target"] for s in group})
    first = group[0]
    f0 = first["peak_frame"]
    boxes = [tracks[tid][f0][0]] + [tracks[t][f0][0] for t in targets if f0 in tracks[t]]
    bbox = [round(float(v), 1) for v in (min(b[0] for b in boxes), min(b[1] for b in boxes),
                                         max(b[2] for b in boxes), max(b[3] for b in boxes))]

    # 마지막 타격 이후 가해자와 대상이 SEPARATE_SEC 동안 계속 떨어져 있게 된 시각
    last = group[-1]["end_frame"]
    resolved, apart_since = None, None
    for f in sorted(fr for fr in tracks[tid] if fr > last):
        box = tracks[tid][f][0]
        near = any(f in tracks[t] and is_near(box, tracks[t][f][0]) for t in targets)
        if near:
            apart_since = None
        elif apart_since is None:
            apart_since = f
        if apart_since is not None and (f - apart_since) / fps >= SEPARATE_SEC:
            resolved = apart_since
            break
    if resolved is None:  # 트랙이 끊긴 경우: 가해자가 마지막으로 보인 시각
        resolved = max(tracks[tid])

    # 휴리스틱 점수: 타격 3회면 포화, 손목 키포인트 신뢰도로 가중
    wconf = float(np.mean([s["wrist_conf"] for s in group]))
    conf = round(min(1.0, len(group) / 3) * (0.5 + 0.5 * wconf), 2)
    return dict(event_id=0, time_sec=round(first["start_frame"] / fps, 2), kind="violence",
                label="assault", confidence=conf, bbox=bbox, status="VIOLENCE",
                resolved_sec=round(resolved / fps, 2), strikes=len(group),
                last_strike_sec=round(last / fps, 2), attacker_track=tid, target_tracks=targets)


def render(video, tracks, strikes, events, fps, out_path, pad_sec=2.0, width=1920):
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = width / W
    tmp = out_path.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps / VID_STRIDE,
                         (width, int(H * s)))
    for ev in events:
        f_start = max(0, int((ev["time_sec"] - pad_sec) * fps))
        f_end = int((ev["resolved_sec"] + pad_sec) * fps)
        involved = {ev["attacker_track"], *ev["target_tracks"]}
        ev_strikes = [x for x in strikes if x["attacker"] == ev["attacker_track"]]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
        for f in range(f_start, f_end + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f % VID_STRIDE:
                continue
            img = cv2.resize(img, (width, int(H * s)))
            striking = any(x["start_frame"] <= f <= x["end_frame"] for x in ev_strikes)
            active = ev["time_sec"] * fps <= f <= ev["resolved_sec"] * fps
            for tid in involved:
                if f not in tracks[tid]:
                    continue
                box, kps = tracks[tid][f]
                color = (0, 0, 255) if tid == ev["attacker_track"] else (0, 200, 255)
                x1, y1, x2, y2 = (box * s).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 4 if striking else 2)
                role = "attacker" if tid == ev["attacker_track"] else "target"
                cv2.putText(img, f"#{tid} {role}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                for a, b in SKELETON:
                    if kps[a, 2] > KP_CONF and kps[b, 2] > KP_CONF:
                        cv2.line(img, tuple((kps[a, :2] * s).astype(int)),
                                 tuple((kps[b, :2] * s).astype(int)), color, 2)
            n_done = sum(x["start_frame"] <= f for x in ev_strikes)
            if active:
                cv2.rectangle(img, (0, 0), (width, 70), (0, 0, 180), -1)
                cv2.putText(img, f"VIOLENCE  strikes {n_done}/{ev['strikes']}  conf {ev['confidence']:.2f}",
                            (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            if striking:
                cv2.putText(img, "STRIKE", (width - 260, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
            cv2.putText(img, f"{f / fps:6.2f}s", (20, int(H * s) - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            vw.write(img)
    vw.release()
    cap.release()
    # 브라우저에서 재생되도록 H.264로 재인코딩
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)], check=True)
    tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="포즈 캐시를 무시하고 다시 추론")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    name = unicodedata.normalize("NFC", args.video.name)  # 한글 파일명(NFD) 정규화
    stem = Path(name).stem
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    cache = args.out / f"{stem}_pose.pkl"  # 룰만 바꿔 다시 돌릴 때 포즈 추론 생략
    if cache.exists() and not args.no_cache:
        tracks = pickle.loads(cache.read_bytes())
    else:
        tracks = run_pose(args.video, args.device)
        cache.write_bytes(pickle.dumps(dict(tracks)))
    strikes, events = detect(tracks, fps)
    for i, e in enumerate(events, 1):
        e["event_id"] = i
        e["video"] = name
    events = [{"video": e.pop("video"), **e} for e in events]

    for s in strikes:
        s["start_sec"] = round(s["start_frame"] / fps, 2)
        s["end_sec"] = round(s["end_frame"] / fps, 2)
    (args.out / f"{stem}_strikes.json").write_text(json.dumps(strikes, ensure_ascii=False, indent=2))
    (args.out / f"{stem}_events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2))

    print(f"{name}: 타격 후보 {len(strikes)}건, 폭력 이벤트 {len(events)}건")
    for s in strikes:
        print(f"  strike  {s['start_sec']:6.2f}-{s['end_sec']:6.2f}s  track {s['attacker']} -> {s['target']}"
              f"  dur {s['duration_sec']:.2f}  raise {s['peak_raise']:.2f}  upright {s['upright']:.2f}"
              f"  wconf {s['wrist_conf']:.2f}")
    for e in events:
        print(f"  EVENT #{e['event_id']}  {e['time_sec']:.2f}s ~ {e['resolved_sec']:.2f}s  "
              f"타격 {e['strikes']}회  conf {e['confidence']}  bbox {e['bbox']}")

    if events and not args.no_video:
        render(args.video, tracks, strikes, events, fps, args.out / f"{stem}_annotated.mp4")
        print(f"  주석 영상: {args.out / f'{stem}_annotated.mp4'}")


if __name__ == "__main__":
    main()
