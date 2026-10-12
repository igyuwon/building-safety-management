#!/usr/bin/env python3
"""
필터 오염도 추정 - held-out 테스트셋 평가

train_filter_model.py의 leave-one-run-out 검증과 별개로, 학습에 전혀 쓰이지
않은 이미지(datasets/test/*)에 대해 실측 mass_g와 predicted 값을 비교한다.

입력
  test_labels.csv : image,mass_g   (전자저울 실측값)
  datasets/test/*  : 해당 이미지

사용법
  python evaluate_test.py --model out/filter_model.joblib \
      --test-dir ../datasets/test --labels test_labels.csv --out-dir out
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

from predict_filter import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/filter_model.joblib")
    ap.add_argument("--test-dir", default="../datasets/test")
    ap.add_argument("--labels", default="test_labels.csv")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--alarm-pct", type=float, default=70.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    labels = pd.read_csv(a.labels)
    rows = []
    for _, r in labels.iterrows():
        path = os.path.join(a.test_dir, r["image"])
        val, pct, feats = predict(a.model, path)
        rows.append({"image": r["image"], "mass_g": r["mass_g"],
                      "predicted_g": val, "contamination_pct": pct})

    df = pd.DataFrame(rows)
    df["abs_err_g"] = (df["mass_g"] - df["predicted_g"]).abs()
    df["err_g"] = df["predicted_g"] - df["mass_g"]

    mae = mean_absolute_error(df["mass_g"], df["predicted_g"])
    rmse = float(np.sqrt(((df["mass_g"] - df["predicted_g"]) ** 2).mean()))
    r2 = r2_score(df["mass_g"], df["predicted_g"]) if len(df) > 1 else float("nan")
    rho = spearmanr(df["mass_g"], df["predicted_g"]).statistic if len(df) > 1 else float("nan")

    print(f"n={len(df)}  MAE={mae:.3f}g  RMSE={rmse:.3f}g  R2={r2:.3f}  Spearman={rho:.3f}")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    metrics = {"n": len(df), "mae_g": float(mae), "rmse_g": rmse,
               "r2": float(r2), "spearman": float(rho)}

    bundle_sat = None
    try:
        import joblib
        bundle_sat = joblib.load(a.model).get("saturation_g")
    except Exception:
        pass
    if bundle_sat:
        thr = bundle_sat * a.alarm_pct / 100.0
        yt = df["mass_g"] >= thr
        pt = df["predicted_g"] >= thr
        tp = int((yt & pt).sum()); fp = int((~yt & pt).sum())
        fn = int((yt & ~pt).sum()); tn = int((~yt & ~pt).sum())
        acc = (tp + tn) / len(df)
        print(f"\n교체알람 임계 {a.alarm_pct:.0f}% ({thr:.2f}g): "
              f"TP={tp} FP={fp} FN={fn} TN={tn} acc={acc:.3f}")
        metrics["alarm"] = {"threshold_g": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "acc": acc}

    df.to_csv(os.path.join(a.out_dir, "test_predictions.csv"), index=False)
    json.dump(metrics, open(os.path.join(a.out_dir, "test_metrics.json"), "w"), indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(4.5, 4.5))
        plt.scatter(df["mass_g"], df["predicted_g"], c="#d8703b", s=60, alpha=.9)
        for _, r in df.iterrows():
            plt.annotate(r["image"].replace(".JPG", ""), (r["mass_g"], r["predicted_g"]),
                         fontsize=7, xytext=(4, 4), textcoords="offset points")
        lim = [0, max(df["mass_g"].max(), df["predicted_g"].max()) * 1.1]
        plt.plot(lim, lim, "k--", lw=1)
        plt.xlabel("actual (g)"); plt.ylabel("predicted (g)")
        plt.title(f"test set  MAE={mae:.3f}g  R2={r2:.3f}")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out_dir, "test_scatter.png"), dpi=140)
    except Exception as e:
        print(f"(plot skip: {e})")

    print(f"\n-> {a.out_dir}/test_predictions.csv, test_metrics.json, test_scatter.png")


if __name__ == "__main__":
    main()
