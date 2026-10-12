#!/usr/bin/env python3
"""
필터 오염도 추정 - 3단계: 추론

  python predict_filter.py --model out/filter_model.joblib --image new.jpg
"""
import argparse
import joblib
import numpy as np
import cv2

from filter_features import extract_roi, extract_features


def predict(model_path, image_path, debug=None):
    bundle = joblib.load(model_path)
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise RuntimeError(f"읽기 실패: {image_path}")
    roi = extract_roi(bgr)
    feats, mask = extract_features(roi)
    x = np.array([[feats[c] for c in bundle["features"]]])
    val = float(bundle["model"].predict(x)[0])

    sat = bundle.get("saturation_g")
    pct = 100.0 * val / sat if sat else None
    if debug:
        vis = roi.copy()
        vis[mask > 0] = (0.4 * vis[mask > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(debug, vis)
    return val, pct, feats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/filter_model.joblib")
    ap.add_argument("--image", required=True)
    ap.add_argument("--debug")
    ap.add_argument("--alarm-pct", type=float, default=60.0)
    a = ap.parse_args()

    val, pct, feats = predict(a.model, a.image, a.debug)
    print(f"predicted     : {val:.3f}")
    if pct is not None:
        state = "교체 필요" if pct >= a.alarm_pct else "정상"
        print(f"contamination : {pct:.1f}%  -> {state}")
    print(f"coverage      : {feats['coverage']:.3f}")
    print(f"optical density: {feats['opt_density']:.3f}")
