#!/usr/bin/env python3
"""무인 구간 영상에서 랙별 이상을 검출한다.

판정 대상
  1) 변화 이벤트 : 배경 대비 ROI 픽셀 변화가 임계 이상으로 지속
  2) LED 소등    : ROI 의 채도(S) 평균이 기준 대비 급락 (RGB 팬/전원 LED)

핸드헬드 드리프트 대응으로 배경은 고정 프레임이 아니라 EMA 로 천천히 갱신한다.
사람이 들어오거나 카메라가 크게 흔들린 구간은 전역 모션 게이트로 통째로 건너뛴다.

사용법:
    python src/02_video_audit.py data/raw/IMG_1298.mp4
    python src/02_video_audit.py data/raw/S1.mp4 --zones config/zones_3rack.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_zones_path = "config/zones.json"
if "--zones" in sys.argv:
    _i = sys.argv.index("--zones")
    _zones_path = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]
CFG = json.loads((ROOT / _zones_path).read_text(encoding="utf-8"))
PIX_THR = 30
EMA = 0.05            # 배경 갱신 속도 (작을수록 느리게 따라감)
HOLD_SEC = 1.5        # 이 시간 이상 지속돼야 이벤트로 승격
SETTLE_SEC = 3.0      # 배경(EMA)이 수렴할 때까지 판정 보류
SAT_DROP = 0.75       # 채도가 기준의 75% 밑으로 떨어지면 LED 소등 의심


def hhmmss(t: float) -> str:
    return f"{int(t) // 3600:02d}:{int(t) % 3600 // 60:02d}:{int(t) % 60:02d}"


def audit(src: Path):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(fps / CFG["sample_fps"])))
    hold_n = max(2, int(CFG["sample_fps"] * HOLD_SEC))

    bg, sat_ref, run = {}, {}, {k: 0 for k in CFG["zones"]}
    events, prev_small, skipped, i = [], None, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if i % step == 0 and t >= CFG["warmup_sec"]:
            small = cv2.cvtColor(cv2.resize(frame, (270, 480)), cv2.COLOR_BGR2GRAY)
            moving = (prev_small is not None and
                      float((cv2.absdiff(small, prev_small) > 25).mean())
                      > CFG["global_motion_gate"])
            prev_small = small
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            for key, z in CFG["zones"].items():
                x1, y1, x2, y2 = z["box"]
                roi = frame[y1:y2, x1:x2]
                g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
                sat = float(hsv[y1:y2, x1:x2, 1].mean())

                if key not in bg:
                    bg[key], sat_ref[key] = g, sat
                    continue
                if moving or t < CFG["warmup_sec"] + SETTLE_SEC:
                    # 사람·카메라 이동 구간, 그리고 배경 수렴 전 구간은 판정 보류
                    bg[key] = (1 - EMA) * bg[key] + EMA * g
                    sat_ref[key] = 0.9 * sat_ref[key] + 0.1 * sat
                    run[key] = 0
                    continue

                ratio = float((cv2.absdiff(g, bg[key]) > PIX_THR).mean())
                if ratio > z["diff_thr"]:
                    run[key] += 1
                    if run[key] == hold_n:
                        crop = ROOT / f"out/frames/{key}_{int(t)}s.jpg"
                        cv2.imwrite(str(crop), roi)
                        events.append({"zone": key, "label": z["label"],
                                       "type": "change", "t": round(t, 1),
                                       "at": hhmmss(t), "ratio": round(ratio, 4),
                                       "crop": crop.name})
                else:
                    run[key] = 0
                    bg[key] = (1 - EMA) * bg[key] + EMA * g

                if sat < sat_ref[key] * SAT_DROP:
                    events.append({"zone": key, "label": z["label"],
                                   "type": "led_off", "t": round(t, 1),
                                   "at": hhmmss(t), "sat": round(sat, 1)})
                    sat_ref[key] = sat
                else:
                    sat_ref[key] = 0.98 * sat_ref[key] + 0.02 * sat
        if i % step == 0 and t < CFG["warmup_sec"]:
            skipped += 1
        i += 1
    cap.release()
    return events, i / fps, skipped


if __name__ == "__main__":
    src = Path(sys.argv[1])
    events, dur, skipped = audit(src)

    per_zone = {k: 0 for k in CFG["zones"]}
    for e in events:
        per_zone[e["zone"]] += 1

    summary = {}
    for key, z in CFG["zones"].items():
        n = per_zone[key]
        summary[key] = (f"이상 {n}건" if n else "이상 없음")

    out = {"duration_sec": round(dur, 1),
           "analyzed_from_sec": CFG["warmup_sec"],
           "events": events,
           "zone_summary": summary}
    (ROOT / "out/json/video_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[video] {dur:.1f}s 중 {CFG['warmup_sec']}s 이후 분석 "
          f"(워밍업 {skipped} 샘플 제외)")
    for k, v in summary.items():
        print(f"  {CFG['zones'][k]['label']:6s} {v}")
