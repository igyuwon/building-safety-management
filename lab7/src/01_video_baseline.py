#!/usr/bin/env python3
"""이상이 없는 클립으로 ROI 별 정상 변동폭을 학습해 diff 임계값을 정한다.

핸드헬드 촬영이라 미세 흔들림이 항상 있고, 랙마다 그 크기가 다르다.
임계값을 한 개로 고정하면 아래 선반(rack_4)만 계속 오탐이 난다.

사용법:
    python src/01_video_baseline.py data/raw/IMG_1298.mp4
    → config/zones.json 의 diff_thr 를 실측값으로 덮어씀
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config/zones.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
PIX_THR = 30          # 픽셀 밝기 변화 판정 기준
K_MAD = 10.0          # 정상 변동(median+K*MAD)을 넘어야 이벤트 후보
THR_MIN, THR_MAX = 0.015, 0.300


def zone_series(src: Path):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(fps / CFG["sample_fps"])))
    prev, series, glob = {}, {k: [] for k in CFG["zones"]}, []
    prev_small, i = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if i % step == 0 and t >= CFG["warmup_sec"]:
            small = cv2.cvtColor(cv2.resize(frame, (270, 480)), cv2.COLOR_BGR2GRAY)
            if prev_small is not None:
                glob.append(float((cv2.absdiff(small, prev_small) > 25).mean()))
            prev_small = small
            for key, z in CFG["zones"].items():
                x1, y1, x2, y2 = z["box"]
                g = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                if key in prev:
                    d = cv2.absdiff(g, prev[key])
                    series[key].append(float((d > PIX_THR).mean()))
                prev[key] = g
        i += 1
    cap.release()
    return series, np.array(glob)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    series, glob = zone_series(src)

    # 카메라가 크게 흔들린 샘플은 '정상 변동'이 아니므로 학습에서 제외한다.
    gate = round(float(np.percentile(glob, 90)), 4)
    keep = np.array(glob) <= gate
    print(f"흔들림 제외: {len(glob)}개 중 {int(keep.sum())}개 사용 (gate={gate})")

    report = {}
    for key, vals in series.items():
        a = np.array(vals)[: len(keep)][keep]
        med = float(np.median(a))
        mad = float(np.median(np.abs(a - med))) + 1e-6
        thr = round(min(THR_MAX, max(THR_MIN, med + K_MAD * mad)), 4)
        CFG["zones"][key]["diff_thr"] = thr
        report[key] = {"median": round(med, 5), "mad": round(mad, 5),
                       "p95": round(float(np.percentile(a, 95)), 5), "thr": thr}
        print(f'{key:8s} median={med:.5f} mad={mad:.5f} '
              f'p95={report[key]["p95"]:.5f} → diff_thr={thr}')

    CFG["global_motion_gate"] = gate
    print(f'global_motion_gate = {gate}  (사람 접근·카메라 이동 구간 제외용)')

    CFG_PATH.write_text(json.dumps(CFG, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "out/json/video_baseline.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[baseline] {CFG_PATH} 갱신 완료")
