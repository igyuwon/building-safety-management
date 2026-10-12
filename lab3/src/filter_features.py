#!/usr/bin/env python3
"""
필터 오염도 추정 - 1단계: ROI 추출 + 특징 벡터화

사용법:
  # 단일 이미지 확인 (디버그 이미지 저장)
  python filter_features.py --image data/raw/run01_lv3.jpg --debug out/debug

  # 폴더 일괄 처리 -> features.csv
  python filter_features.py --dir data/raw --out features.csv --debug out/debug

파일명 규칙(라벨 자동 파싱): {run}_{lv}.jpg  예) run01_lv3.jpg
labels.csv (image,mass_g) 가 있으면 --labels 로 join 가능
"""
import argparse
import csv
import os
import re
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------- ROI 추출


def extract_roi(bgr, out_size=512, init_rect=(0.28, 0.15, 0.44, 0.70), margin=0.05):
    """
    필터 패드 영역을 찾아 정면 뷰로 워핑.
    폼 패드와 금속 배경은 밝기가 비슷해 임계값 분할이 안 되므로 GrabCut 사용.
    init_rect = (x, y, w, h) 비율. 촬영 지그가 고정이면 이 값만 맞추면 된다.
    """
    H, W = bgr.shape[:2]
    s = 640.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=s, fy=s)
    h, w = small.shape[:2]

    rx, ry, rw, rh = init_rect
    rect = (int(w * rx), int(h * ry), int(w * rw), int(h * rh))
    m = np.zeros((h, w), np.uint8)
    cv2.grabCut(small, m, rect, np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_RECT)
    fg = (((m == 1) | (m == 3)) * 255).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    ff = fg.copy()
    fmask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, fmask, (0, 0), 255)
    fg = fg | cv2.bitwise_not(ff)

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("ROI를 찾지 못했습니다")
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.03 * h * w:
        raise RuntimeError("ROI가 너무 작습니다 (촬영 구도 확인)")

    box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    ssum, dif = box.sum(1), np.diff(box, axis=1).ravel()
    ordered = np.array([box[np.argmin(ssum)], box[np.argmin(dif)],
                        box[np.argmax(ssum)], box[np.argmax(dif)]], np.float32) / s

    dst = np.array([[0, 0], [out_size - 1, 0],
                    [out_size - 1, out_size - 1], [0, out_size - 1]], np.float32)
    roi = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(ordered, dst),
                              (out_size, out_size))
    mg = int(out_size * margin)          # 테두리/그림자 제거
    return roi[mg:out_size - mg, mg:out_size - mg]


# ------------------------------------------------------------ 오염 마스크


def flat_field(L, ksize=101):
    """
    조명 불균일 보정. 큰 커널 morphological closing으로 '어두운 오염부'를 메워
    조명 성분만 남긴 뒤 나눠준다 (rolling-ball 방식).
    그림자 때문에 깨끗한 폼이 오염으로 잡히는 문제를 근본적으로 없앤다.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    illum = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k)
    illum = cv2.GaussianBlur(illum, (0, 0), ksize / 4.0)
    return L / np.maximum(illum, 1e-6) * float(np.median(illum))


def soil_mask(roi, l_ratio=0.88, b_delta=1.5, l_hard=0.55, min_area=6,
              use_flat_field=True, use_chroma_gate=True):
    """
    오염 마스크.
      flat_field  : 조명 그라디언트 제거 -> 그림자 오검출 방지
      chroma_gate : 커피/먼지는 유채색(b*+), 그림자는 무채색.
                    '어둡다 AND 갈색이다'로 바꿔 그림자를 배제.
                    단 아주 진한 뭉침(l_hard 미만)은 색과 무관하게 오염 처리.
      min_area    : 폼 기공 그림자 같은 미세 blob 제거 (픽셀)
    화이트/그레이 레퍼런스 카드를 촬영하는 경우 l_ref/b_ref를 카드 실측값으로 대체할 것.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32) - 128.0

    if use_flat_field:
        L = flat_field(L)

    l_ref = float(np.percentile(L, 97))       # 깨끗한 폼 밝기
    b_ref = float(np.percentile(b, 10))       # 깨끗한 폼 색도
    l_norm = L / max(l_ref, 1e-6)
    db = b - b_ref

    if use_chroma_gate:
        mask = ((l_norm < l_ratio) & (db > b_delta)) | (l_norm < l_hard)
    else:
        mask = (l_norm < l_ratio) | (db > b_delta)
    mask = mask.astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if min_area > 0:
        n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros(n, np.uint8)
        keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
        mask = keep[lbl]
    return mask, L, b, l_ref, b_ref


def debug_panel(roi, mask, path):
    """
    4분할 진단 패널 저장.
      좌상 ROI 원본 / 우상 조명보정 후 밝기 / 좌하 색도(갈색도) / 우하 마스크 오버레이
    오검출 원인 판별법:
      * 우상(조명보정)이 여전히 한쪽으로 어둡다  -> flat_field ksize를 키울 것
      * 좌하(색도)가 어두운데 마스크는 칠해짐    -> 그림자 오검출. chroma_gate 확인
      * 좌하가 밝은데 마스크가 안 칠해짐         -> b_delta를 낮출 것
    """
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    Lraw = lab[:, :, 0].astype(np.float32)
    Lc = flat_field(Lraw)
    db = lab[:, :, 2].astype(np.float32) - 128.0
    db = db - float(np.percentile(db, 10))

    def norm(x, lo, hi):
        v = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)

    tl = roi
    tr = norm(Lc, np.percentile(Lc, 2), np.percentile(Lc, 98))
    bl = norm(db, 0, 20)
    br = roi.copy()
    br[mask > 0] = (0.4 * br[mask > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)

    for img, txt in ((tl, "ROI"), (tr, "flat-field L"),
                     (bl, "chroma b*"), (br, f"mask {mask.mean()*100:.1f}%")):
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))


# ------------------------------------------------------------ 특징 추출


def extract_features(roi, grid=8):
    mask, L, b, l_ref, b_ref = soil_mask(roi)
    l_norm = L / max(l_ref, 1e-6)
    db = b - b_ref

    f = {}
    # 1) 면적 기반 - 가장 물리적으로 해석 가능한 핵심 지표
    f["coverage"] = float(mask.mean())
    for t in (0.60, 0.70, 0.80, 0.90):
        f[f"dark_ratio_{int(t*100)}"] = float((l_norm < t).mean())

    # 2) 광학적 감쇠 (얇게 깔린 미세먼지는 면적보다 밝기저하로 나타남)
    f["l_mean"] = float(l_norm.mean())
    f["l_p10"] = float(np.percentile(l_norm, 10))
    f["l_p50"] = float(np.percentile(l_norm, 50))
    f["l_std"] = float(l_norm.std())
    f["opt_density"] = float(-np.log10(np.clip(l_norm, 0.02, 1.0)).mean())

    # 3) 색도 (오염물 종류/누적 정도)
    f["b_mean"] = float(db.mean())
    f["b_p90"] = float(np.percentile(db, 90))

    # 4) 질감 (뭉침 vs 균일 분포)
    f["lap_var"] = float(cv2.Laplacian(L, cv2.CV_32F).var()) / 100.0
    f["local_std"] = float(cv2.blur(L * L, (15, 15)).mean() - cv2.blur(L, (15, 15)).mean() ** 2) / 1000.0

    # 5) 공간 균일도 (grid x grid 셀별 coverage 분포)
    hh, ww = mask.shape
    cells = [mask[i * hh // grid:(i + 1) * hh // grid,
                  j * ww // grid:(j + 1) * ww // grid].mean()
             for i in range(grid) for j in range(grid)]
    cells = np.array(cells)
    f["cell_mean"] = float(cells.mean())
    f["cell_std"] = float(cells.std())
    f["cell_max"] = float(cells.max())
    f["cell_p25"] = float(np.percentile(cells, 25))
    f["cell_frac_over50"] = float((cells > 0.5).mean())
    return f, mask


# ------------------------------------------------------------ 실행


def calibrate(clean_dir, debug_dir=None, target=0.02):
    """클린(L0) 이미지에서 오검출률을 재고 파라미터를 권고한다."""
    paths = sorted(os.path.join(clean_dir, f) for f in os.listdir(clean_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    covs = []
    for p in paths:
        bgr = cv2.imread(p)
        roi = extract_roi(bgr)
        for label, kw in (("current", {}),
                          ("no_flatfield", {"use_flat_field": False}),
                          ("no_chromagate", {"use_chroma_gate": False})):
            m, *_ = soil_mask(roi, **kw)
            if label == "current":
                covs.append(float(m.mean()))
                cur = float(m.mean())
            else:
                print(f"    [{label:14s}] {m.mean():.4f}", end="")
        print(f"\n{os.path.basename(p):24s} coverage={cur:.4f}")
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(p))[0]
            m, *_ = soil_mask(roi)
            debug_panel(roi, m, os.path.join(debug_dir, f"{stem}_panel.jpg"))

    if not covs:
        print("클린 이미지가 없습니다"); return
    mx, mean = max(covs), sum(covs) / len(covs)
    print(f"\n클린 오검출률  mean={mean:.4f}  max={mx:.4f}  (목표 < {target})")
    if mx <= target:
        print("OK. 현재 파라미터 그대로 사용하세요.")
    else:
        print("과검출입니다. 위 [no_flatfield]/[no_chromagate] 수치와 비교해")
        print("  - no_flatfield가 훨씬 크면 -> 조명 문제. flat_field ksize를 키우거나 조명 재세팅")
        print("  - no_chromagate가 훨씬 크면 -> 그림자 문제. chroma_gate 유지 + b_delta를 올릴 것")
        print("  - 둘 다 비슷하면 -> l_ratio를 0.80에서 0.72까지 낮춰가며 재실행")


def parse_label(name):
    m = re.match(r"(?P<run>[A-Za-z0-9]+)_lv(?P<lv>\d+)", os.path.splitext(name)[0])
    return (m.group("run"), int(m.group("lv"))) if m else ("", -1)


def process(path, debug_dir=None):
    bgr = cv2.imread(path)
    if bgr is None:
        raise RuntimeError(f"읽기 실패: {path}")
    roi = extract_roi(bgr)
    feats, mask = extract_features(roi)
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        vis = roi.copy()
        vis[mask > 0] = (0.4 * vis[mask > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(os.path.join(debug_dir, f"{stem}_roi.jpg"), roi)
        cv2.imwrite(os.path.join(debug_dir, f"{stem}_mask.jpg"), vis)
        debug_panel(roi, mask, os.path.join(debug_dir, f"{stem}_panel.jpg"))
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--dir")
    ap.add_argument("--out", default="features.csv")
    ap.add_argument("--debug")
    ap.add_argument("--calibrate", metavar="CLEAN_DIR",
                    help="클린(L0) 이미지 폴더로 오검출률 점검")
    a = ap.parse_args()

    if a.calibrate:
        calibrate(a.calibrate, a.debug)
        return

    paths = []
    if a.image:
        paths = [a.image]
    elif a.dir:
        paths = sorted(os.path.join(a.dir, f) for f in os.listdir(a.dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
    else:
        ap.error("--image 또는 --dir 필요")

    rows = []
    for p in paths:
        try:
            f = process(p, a.debug)
        except Exception as e:
            print(f"[skip] {p}: {e}", file=sys.stderr)
            continue
        run, lv = parse_label(os.path.basename(p))
        rows.append({"image": os.path.basename(p), "run": run, "level": lv, **f})
        print(f"{os.path.basename(p):28s} coverage={f['coverage']:.3f} "
              f"l_mean={f['l_mean']:.3f} OD={f['opt_density']:.3f} cell_std={f['cell_std']:.3f}")

    if rows and a.dir:
        with open(a.out, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
