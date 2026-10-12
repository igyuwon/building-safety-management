# make_gt.py — 룰베이스(hue)로 프레임별 기계 상태 판별
#  출력 1: gt.csv       — 초 단위 세그먼트별 기계 상태 + split (공용 정답)
#  출력 2: labels/*.txt — YOLO 학습 라벨 (프레임별)
# ※ GT는 룰베이스 초안이므로 verify 이미지로 반드시 눈검수할 것.
import os, glob, csv
import cv2
import numpy as np
from collections import Counter
from config import *

os.makedirs(LABELS_DIR, exist_ok=True)

def classify_led(frame, pts, r):
    """기계 LED 위치(들)에서 점등 여부 + 색 판별. 반환: 'normal' 또는 색상명"""
    best = ("normal", 0.0)
    hsv = None
    for (cx, cy) in pts:
        patch = frame[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        lit = (v > V_ON) & (s > S_MIN)
        if lit.sum() < 3:            # 점등 화소가 거의 없음
            continue
        med_h = np.median(h[lit])
        vmax = float(v[lit].max())
        for color, ranges in HUE_RANGE.items():
            if any(lo <= med_h <= hi for lo, hi in ranges):
                if vmax > best[1]:
                    best = (color, vmax)
    color = best[0]
    return "normal" if color in ("normal", "green") else color

def led_center(frame, pts, r):
    """라벨 bbox 중심: 가장 밝은 지정 좌표 반환"""
    if len(pts) == 1:
        return pts[0]
    scores = []
    for (cx, cy) in pts:
        patch = frame[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
        v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]
        scores.append(v.max() if v.size else 0)
    return pts[int(np.argmax(scores))]

files = sorted(glob.glob(f"{FRAMES_DIR}/*.jpg"))
assert files, f"프레임 없음: {FRAMES_DIR}"
frame0 = cv2.imread(files[0]); H, W = frame0.shape[:2]

# ---------- 1) 프레임별 상태 판별 + YOLO 라벨 ----------
frame_states = []   # [(frame_idx, {m: state})]
for i, f in enumerate(files):
    frame = cv2.imread(f)
    states, lines = {}, []
    for m, pts in MACHINE_LED.items():
        st = classify_led(frame, pts, R[m])
        states[m] = st
        if st != "normal":
            cx, cy = led_center(frame, pts, R[m])
            b = BOX[m]
            lines.append(f"{CLASSES[st]} {cx/W:.6f} {cy/H:.6f} {b/W:.6f} {b/H:.6f}")
    frame_states.append((i, states))
    out = os.path.join(LABELS_DIR, os.path.basename(f).replace(".jpg", ".txt"))
    open(out, "w").write("\n".join(lines))

# ---------- 2) 초 단위 세그먼트 GT (프레임 다수결) ----------
n_seg = len(files) // FPS
rows = []
for t in range(n_seg):
    idxs = range(t * FPS, min((t + 1) * FPS, len(files)))
    seg = {}
    for m in MACHINE_LED:
        votes = Counter(frame_states[i][1][m] for i in idxs)
        seg[m] = votes.most_common(1)[0][0]
    rows.append(seg)

# 시간순 split 부여
def split_of(t):
    p = t / n_seg
    if p < SPLIT["train"]: return "train"
    if p < SPLIT["train"] + SPLIT["val"]: return "val"
    return "test"

with open(GT_CSV, "w", newline="") as fp:
    wr = csv.writer(fp)
    wr.writerow(["seg", "split", "m1", "m2", "m3"])
    for t, seg in enumerate(rows):
        wr.writerow([t, split_of(t), seg[1], seg[2], seg[3]])

# ---------- 3) 요약 + 검수 이미지 ----------
cnt = Counter()
for seg in rows:
    for m in MACHINE_LED:
        cnt[seg[m]] += 1
print(f"세그먼트 {n_seg}개 생성 → {GT_CSV}")
print("상태 분포(기계×세그먼트):", dict(cnt))

vdir = os.path.join(WORKDIR, "verify"); os.makedirs(vdir, exist_ok=True)
import random
for f in random.sample(files, min(20, len(files))):
    frame = cv2.imread(f)
    lf = os.path.join(LABELS_DIR, os.path.basename(f).replace(".jpg", ".txt"))
    for line in open(lf):
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx)*W, float(cy)*H, float(w)*W, float(h)*H
        p1, p2 = (int(cx-w/2), int(cy-h/2)), (int(cx+w/2), int(cy+h/2))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        cv2.putText(frame, ANOM[int(c)], (p1[0], p1[1]-6), 0, 0.6, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(vdir, os.path.basename(f)), frame)
print(f"검수 이미지 20장 → {vdir} (bbox 위치/색 확인 필수)")
