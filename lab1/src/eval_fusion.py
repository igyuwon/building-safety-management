# eval_fusion.py — 시각+음향 late fusion 평가
# 융합식 (기계 m, 세그먼트 t):
#   P_fused(anomaly s) = w·P_vis(m,s) + (1-w)·P_aud(s)
#   P_fused(normal)    = w·P_vis(m,normal) + (1-w)·Π(1-P_aud(s))
#   ※ 음향은 기계를 특정하지 못하므로 P_aud는 모든 기계에 동일 적용 (원리적 한계)
# 사용법:
#   python eval_fusion.py <best.pt>            # val에서 w 탐색 → test 평가
#   (eval_vision.py --save-probs 를 내부에서 재사용)
import argparse, csv, pickle, subprocess, sys, os
import numpy as np
import librosa
from collections import defaultdict
from config import *

ap = argparse.ArgumentParser()
ap.add_argument("weights")
args = ap.parse_args()

STATES = ["normal"] + ANOM

# ---------- 음향 확률 ----------
bundle = pickle.load(open(AUDIO_MODEL, "rb"))
models, SR, N_MELS = bundle["models"], bundle["sr"], bundle["n_mels"]
wav, _ = librosa.load(AUDIO_WAV, sr=SR)

def audio_probs(t):
    a = wav[int(t * SEG * SR): int((t + 1) * SEG * SR)]
    if len(a) < SR // 2:
        return np.zeros(len(ANOM))
    m = librosa.feature.melspectrogram(y=a, sr=SR, n_mels=N_MELS, n_fft=1024, hop_length=256)
    logm = librosa.power_to_db(m)
    feat = np.concatenate([logm.mean(1), logm.max(1), logm.std(1)]).reshape(1, -1)
    return np.array([models[c].predict_proba(feat)[0, 1] if c in models else 0.0 for c in ANOM])

# ---------- 시각 확률 (eval_vision 재사용) ----------
def vision_probs(split):
    npz = os.path.join(WORKDIR, f"vision_probs_{split}.npz")
    if not os.path.exists(npz):
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "eval_vision.py"),
                        args.weights, "--split", split, "--save-probs", npz], check=True)
    d = np.load(npz)
    return {int(s): d["probs"][i] for i, s in enumerate(d["segs"])}   # seg → (3기계, 4상태)

# ---------- GT ----------
gt = defaultdict(dict)
for row in csv.DictReader(open(GT_CSV)):
    gt[row["split"]][int(row["seg"])] = {1: row["m1"], 2: row["m2"], 3: row["m3"]}

def fuse(vp, ap_, w):
    """vp: (4,) 시각 확률, ap_: (3,) 음향 소리 존재 확률 → 융합 (4,)"""
    out = np.zeros(4)
    out[0] = w * vp[0] + (1 - w) * np.prod(1 - ap_)
    for i in range(len(ANOM)):
        out[i + 1] = w * vp[i + 1] + (1 - w) * ap_[i]
    return out

def evaluate(split, w):
    vps = vision_probs(split)
    yt, yp = [], []
    acc_m = defaultdict(lambda: [0, 0])
    for t, states in gt[split].items():
        if t not in vps:
            continue
        ap_ = audio_probs(t)
        for mi, m in enumerate(sorted(MACHINE_LED)):
            pred = STATES[int(np.argmax(fuse(vps[t][mi], ap_, w)))]
            true = states[m]
            yt.append(true); yp.append(pred)
            acc_m[m][0] += pred == true; acc_m[m][1] += 1
    acc = sum(a == b for a, b in zip(yt, yp)) / len(yt)
    f1s = []
    for c in STATES:
        tp = sum(t == c and p == c for t, p in zip(yt, yp))
        fp = sum(t != c and p == c for t, p in zip(yt, yp))
        fn = sum(t == c and p != c for t, p in zip(yt, yp))
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return acc, float(np.mean(f1s)), dict(zip(STATES, [round(f, 3) for f in f1s])), dict(acc_m)

# ---------- w 탐색 (val) → test ----------
print("val에서 융합 가중치 w 탐색:")
best_w, best_f1 = 1.0, -1
for w in np.arange(0.3, 1.01, 0.1):
    acc, mf1, _, _ = evaluate("val", round(w, 1))
    print(f"  w={w:.1f}: acc={acc:.4f} macroF1={mf1:.4f}")
    if mf1 > best_f1:
        best_w, best_f1 = round(w, 1), mf1
print(f"→ 선택 w={best_w} (w=1.0은 시각 단독과 동일)")

acc, mf1, per, acc_m = evaluate("test", best_w)
print(f"\n[시각+음향 융합 | split=test, w={best_w}]")
print(f"  전체 정확도: {acc:.4f}")
print(f"  macro-F1: {mf1:.4f}  {per}")
for m, (c, n) in sorted(acc_m.items()):
    print(f"  기계{m} 정확도: {c/n:.4f} ({c}/{n})")

# 비교용: 시각 단독 test 결과도 같은 방식으로 출력
acc_v, mf1_v, per_v, _ = evaluate("test", 1.0)
print(f"\n[비교] 시각 단독(w=1.0) test: acc={acc_v:.4f} macroF1={mf1_v:.4f}")
print(f"[비교] 융합(w={best_w})   test: acc={acc:.4f} macroF1={mf1:.4f}")
