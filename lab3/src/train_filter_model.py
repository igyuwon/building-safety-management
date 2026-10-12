#!/usr/bin/env python3
"""
필터 오염도 추정 - 2단계: 회귀 학습 + 검증

입력
  features.csv : filter_features.py 출력 (image, run, level, 특징들)
  labels.csv   : image,mass_g   (전자저울 실측 누적 투입량)
                 없으면 level을 라벨로 사용

사용법
  python train_filter_model.py --features features.csv --labels labels.csv \
      --out-dir out --saturation-g 3.0

검증은 run 단위 GroupKFold(= leave-one-run-out).
같은 run의 이미지가 train/test에 섞이면 성능이 과대평가된다.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

DROP = {"image", "run", "level", "mass_g", "y"}


def load(features, labels):
    df = pd.read_csv(features)
    if labels and os.path.exists(labels):
        lab = pd.read_csv(labels)[["image", "mass_g"]]
        df = df.drop(columns=[c for c in ("mass_g",) if c in df.columns])
        # 파일명 대소문자 차이(IMG_1.JPG vs IMG_1.jpg)로 매칭이 깨지는 걸 방지
        key = df["image"].str.lower()
        lab = lab.assign(_key=lab["image"].str.lower()).drop(columns=["image"])
        df = df.assign(_key=key).merge(lab, on="_key", how="inner").drop(columns=["_key"])
        n_lost = len(pd.read_csv(features)) - len(df)
        if n_lost:
            print(f"(경고: features {n_lost}건이 labels와 매칭되지 않아 제외됨)")
        df["y"] = df["mass_g"]
        unit = "g"
    else:
        df["y"] = df["level"].astype(float)
        unit = "level"
    df = df[df["y"] >= 0].reset_index(drop=True)
    return df, unit


def models():
    return {
        "ridge": make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "rf": RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                    random_state=0, n_jobs=-1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features.csv")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--saturation-g", type=float, default=None,
                    help="오염도 100%로 볼 기준 질량. 지정 시 %단위 리포트")
    ap.add_argument("--alarm-pct", type=float, default=70.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    df, unit = load(a.features, a.labels)
    feat_cols = [c for c in df.columns if c not in DROP]
    X, y, g = df[feat_cols].values, df["y"].values, df["run"].values

    valid_runs = {r for r in g if isinstance(r, str) and r}
    n_groups = len(valid_runs)
    print(f"n={len(df)}  runs={n_groups}  features={len(feat_cols)}  unit={unit}")
    if n_groups < 2:
        print("(경고: 유효한 run 정보가 없어 leave-one-run-out 대신 일반 5-fold로 검증합니다. "
              "동일 run 이미지가 train/test에 섞여 성능이 과대평가될 수 있습니다.)")
        cv, split_args = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=0), (X, y)
    else:
        cv = LeaveOneGroupOut() if n_groups <= 8 else GroupKFold(n_splits=5)
        split_args = (X, y, g)

    results = {}
    for name, mdl in models().items():
        pred = np.zeros_like(y, dtype=float)
        for tr, te in cv.split(*split_args):
            m = models()[name]
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        mae = mean_absolute_error(y, pred)
        r2 = r2_score(y, pred)
        rho = spearmanr(y, pred).statistic
        results[name] = {"mae": float(mae), "r2": float(r2), "spearman": float(rho)}
        print(f"  {name:6s} MAE={mae:.3f}{unit}  R2={r2:.3f}  Spearman={rho:.3f}")
        df[f"pred_{name}"] = pred

    best = min(results, key=lambda k: results[k]["mae"])
    print(f"-> best: {best}")

    final = models()[best]
    final.fit(X, y)
    joblib.dump({"model": final, "features": feat_cols, "unit": unit,
                 "saturation_g": a.saturation_g},
                os.path.join(a.out_dir, "filter_model.joblib"))

    # 특징 중요도 / 계수
    if best == "rf":
        imp = sorted(zip(feat_cols, final.feature_importances_),
                     key=lambda t: -t[1])[:8]
    else:
        coef = final[-1].coef_
        imp = sorted(zip(feat_cols, np.abs(coef) / np.abs(coef).sum()),
                     key=lambda t: -t[1])[:8]
    print("\n상위 기여 특징")
    for k, v in imp:
        print(f"  {k:22s} {v:.3f}")

    # 알람 임계 성능 (교체 판정)
    if a.saturation_g:
        thr = a.saturation_g * a.alarm_pct / 100.0
        yt, pt = y >= thr, df[f"pred_{best}"].values >= thr
        tp = int((yt & pt).sum()); fp = int((~yt & pt).sum())
        fn = int((yt & ~pt).sum()); tn = int((~yt & ~pt).sum())
        print(f"\n교체알람 임계 {a.alarm_pct:.0f}% ({thr:.2f}g): "
              f"TP={tp} FP={fp} FN={fn} TN={tn} acc={(tp+tn)/len(y):.3f}")
        results["alarm"] = {"threshold_g": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    df.to_csv(os.path.join(a.out_dir, "predictions.csv"), index=False)
    json.dump(results, open(os.path.join(a.out_dir, "metrics.json"), "w"), indent=2)

    # 산점도
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(4.5, 4.5))
        plt.scatter(y, df[f"pred_{best}"], c="#3b7dd8", s=40, alpha=.8)
        lim = [min(y.min(), df[f'pred_{best}'].min()), max(y.max(), df[f'pred_{best}'].max())]
        plt.plot(lim, lim, "k--", lw=1)
        plt.xlabel(f"actual ({unit})"); plt.ylabel(f"predicted ({unit})")
        plt.title(f"{best}  MAE={results[best]['mae']:.3f}  R2={results[best]['r2']:.3f}")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out_dir, "scatter.png"), dpi=140)
    except Exception as e:
        print(f"(plot skip: {e})")

    print(f"\n-> {a.out_dir}/filter_model.joblib, predictions.csv, metrics.json")


if __name__ == "__main__":
    main()
