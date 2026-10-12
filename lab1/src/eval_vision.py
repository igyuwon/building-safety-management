# eval_vision.py — 시각 단독: YOLO → 기계 매핑 → 세그먼트 다수결 → GT 대비 평가
# 사용법: python eval_vision.py <best.pt> [--split test] [--save-probs vision_probs.npz]
import argparse, csv, glob, os
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
from config import *

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--split", default="test")
ap.add_argument("--save-probs", default=None)
args = ap.parse_args()

# 기계 매핑 경계: LED x좌표 중점
mx = {m: np.mean([p[0] for p in pts]) for m, pts in MACHINE_LED.items()}
ms = sorted(mx, key=lambda m: mx[m])
bounds = [(mx[ms[i]] + mx[ms[i + 1]]) / 2 for i in range(len(ms) - 1)]

def which_machine(cx):
    for i, b in enumerate(bounds):
        if cx < b:
            return ms[i]
    return ms[-1]

# GT 로드
gt = {}
for row in csv.DictReader(open(GT_CSV)):
    if row["split"] == args.split:
        gt[int(row["seg"])] = {1: row["m1"], 2: row["m2"], 3: row["m3"]}

model = YOLO(args.weights)
files = sorted(glob.glob(f"{FRAMES_DIR}/*.jpg"))
STATES = ["normal"] + ANOM

# 세그먼트×기계별 확률 벡터 축적: P(normal, blue, yellow, red)
probs = {t: {m: np.zeros(4) for m in MACHINE_LED} for t in gt}
for t in gt:
    idxs = [i for i in range(t * FPS, min((t + 1) * FPS, len(files)))]
    for i in idxs:
        res = model(files[i], verbose=False)[0]
        det = {m: (0.0, None) for m in MACHINE_LED}   # (conf, state)
        for box in res.boxes:
            cx = float((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
            m = which_machine(cx)
            conf = float(box.conf)
            if conf > det[m][0]:
                det[m] = (conf, ANOM[int(box.cls)])
        for m in MACHINE_LED:
            conf, st = det[m]
            v = np.zeros(4)
            if st is None:
                v[0] = 1.0                      # 탐지 없음 = normal
            else:
                v[STATES.index(st)] = conf
                v[0] = 1.0 - conf
            probs[t][m] += v / len(idxs)

# ---------- 평가 ----------
def macro_f1(y_true, y_pred, labels):
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s)), dict(zip(labels, [round(f, 3) for f in f1s]))

yt, yp = [], []
acc_m = defaultdict(lambda: [0, 0])
conf_mat = defaultdict(int)
for t in sorted(gt):
    for m in MACHINE_LED:
        pred = STATES[int(np.argmax(probs[t][m]))]
        true = gt[t][m]
        yt.append(true); yp.append(pred)
        acc_m[m][0] += pred == true; acc_m[m][1] += 1
        conf_mat[(true, pred)] += 1

mf1, per = macro_f1(yt, yp, STATES)
print(f"[시각 단독 | split={args.split}] 세그먼트 {len(gt)}개 × 기계 3대")
print(f"  전체 정확도: {sum(a==b for a,b in zip(yt,yp))/len(yt):.4f}")
print(f"  macro-F1: {mf1:.4f}  {per}")
for m in sorted(acc_m):
    c, n = acc_m[m]
    print(f"  기계{m} 정확도: {c/n:.4f} ({c}/{n})")
print("  confusion (true→pred, 오류만):")
for (t_, p_), n in sorted(conf_mat.items()):
    if t_ != p_:
        print(f"    {t_}→{p_}: {n}")

if args.save_probs:
    np.savez(args.save_probs,
             segs=np.array(sorted(gt)),
             probs=np.array([[probs[t][m] for m in sorted(MACHINE_LED)] for t in sorted(gt)]))
    print(f"확률 저장 → {args.save_probs} (융합 평가에서 사용)")
