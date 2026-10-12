# audio_train.py — 음향 소리1/2/3 존재 여부 분류기 학습 (multi-label, 초 단위)
# 라벨: gt.csv에서 유도 — 어떤 기계든 해당 상태면 그 소리가 존재
#   소리1=blue(중지), 소리2=yellow(이상), 소리3=red(심각)
# 모델: log-mel 통계 특징 + 로지스틱 회귀 3개 (경량, 소데이터에 적합)
import csv, pickle
import numpy as np
import librosa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from config import *

SR = 16000
N_MELS = 64

def load_segments():
    rows = list(csv.DictReader(open(GT_CSV)))
    y, _ = librosa.load(AUDIO_WAV, sr=SR)
    X, Y, splits = [], [], []
    for row in rows:
        t = int(row["seg"])
        a = y[int(t * SEG * SR): int((t + 1) * SEG * SR)]
        if len(a) < SR // 2:
            continue
        m = librosa.feature.melspectrogram(y=a, sr=SR, n_mels=N_MELS, n_fft=1024, hop_length=256)
        logm = librosa.power_to_db(m)
        # 밴드별 mean/max/std → 192차원
        feat = np.concatenate([logm.mean(1), logm.max(1), logm.std(1)])
        X.append(feat)
        states = {row["m1"], row["m2"], row["m3"]}
        Y.append([int(c in states) for c in ANOM])   # [blue존재, yellow존재, red존재]
        splits.append(row["split"])
    return np.array(X), np.array(Y), np.array(splits)

X, Y, splits = load_segments()
tr, va = splits == "train", splits == "val"
print(f"세그먼트: train {tr.sum()} / val {va.sum()} / test {(splits=='test').sum()}")
for i, c in enumerate(ANOM):
    print(f"  {c}: train 양성 {Y[tr, i].sum()}, val 양성 {Y[va, i].sum()}")

models = {}
for i, c in enumerate(ANOM):
    if Y[tr, i].sum() < 5:
        print(f"[경고] {c} 양성 샘플 부족({Y[tr,i].sum()}) — 이 소리는 학습 불가, 데이터 추가 필요")
        continue
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(X[tr], Y[tr, i])
    pv = clf.predict(X[va])
    print(f"{c}: val F1 = {f1_score(Y[va, i], pv, zero_division=0):.3f}")
    models[c] = clf

pickle.dump({"models": models, "n_mels": N_MELS, "sr": SR}, open(AUDIO_MODEL, "wb"))
print(f"저장 → {AUDIO_MODEL}")
