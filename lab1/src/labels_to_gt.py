# labels_to_gt.py — 검수 완료된 YOLO 라벨(txt)에서 gt.csv 역생성
import os, csv, glob
import cv2
import numpy as np
from collections import Counter
from config import *

files = sorted(glob.glob(f"{FRAMES_DIR}/*.jpg"))
assert files, f"프레임 없음: {FRAMES_DIR}"
frame0 = cv2.imread(files[0]); H, W = frame0.shape[:2]

# ---------- 기계 매핑 경계 (LED x좌표 중점) ----------
mx = {m: np.mean([p[0] for p in pts]) for m, pts in MACHINE_LED.items()}
ms = sorted(mx, key=lambda m: mx[m])
bounds = [(mx[ms[i]] + mx[ms[i + 1]]) / 2 for i in range(len(ms) - 1)]

def which_machine(cx_px):
    for i, b in enumerate(bounds):
        if cx_px < b:
            return ms[i]
    return ms[-1]

# ---------- 1) 프레임별 상태 파싱 ----------
frame_states = []
n_missing, n_conflict = 0, 0
for f in files:
    lf = os.path.join(LABELS_DIR, os.path.basename(f).replace(".jpg", ".txt"))
    states = {m: "normal" for m in MACHINE_LED}
    if not os.path.exists(lf):
        n_missing += 1
        frame_states.append((f, None))   # 라벨 파일 없음 = 검수에서 제외된 프레임
        continue
    for line in open(lf):
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx = int(parts[0]), float(parts[1]) * W
        m = which_machine(cx)
        st = ANOM[cls]
        if states[m] != "normal" and states[m] != st:
            n_conflict += 1              # 한 기계에 서로 다른 상태 2개 → 뒤 것 무시
            continue
        states[m] = st
    frame_states.append((f, states))

print(f"프레임 {len(files)}장 | 라벨 없음 {n_missing}장 | 기계 내 충돌 {n_conflict}건")

# ---------- 2) 초 단위 세그먼트 (프레임 다수결) ----------
n_seg = len(files) // FPS

def split_of(t):
    p = t / n_seg
    if p < SPLIT["train"]: return "train"
    if p < SPLIT["train"] + SPLIT["val"]: return "val"
    return "test"

rows, n_drop = [], 0
for t in range(n_seg):
    chunk = [frame_states[i][1] for i in range(t * FPS, min((t + 1) * FPS, len(files)))]
    chunk = [c for c in chunk if c is not None]
    if not chunk:
        n_drop += 1
        continue
    seg = {}
    for m in MACHINE_LED:
        seg[m] = Counter(c[m] for c in chunk).most_common(1)[0][0]
    rows.append((t, seg))

with open(GT_CSV, "w", newline="") as fp:
    wr = csv.writer(fp)
    wr.writerow(["seg", "split", "m1", "m2", "m3"])
    for t, seg in rows:
        wr.writerow([t, split_of(t), seg[1], seg[2], seg[3]])

# ---------- 3) 요약 ----------
cnt = Counter()
for _, seg in rows:
    for m in MACHINE_LED:
        cnt[seg[m]] += 1
print(f"세그먼트 {len(rows)}개 (제외 {n_drop}) → {GT_CSV}")
print("상태 분포(기계×세그먼트):", dict(cnt))
for sp in ["train", "val", "test"]:
    sub = [seg for t, seg in rows if split_of(t) == sp]
    c = Counter(s for seg in sub for s in seg.values())
    print(f"  {sp}: {len(sub)} seg, {dict(c)}")