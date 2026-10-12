"""
SAM3 마스크 좌표만으로 "액체가 많이/적게 흘렀는지" 등급 판정 (floor_rectify 캘리브레이션 불필요).

    python liquid_amount.py ../poc_data/positive
    python liquid_amount.py ../poc_data/positive/IMG_1189.JPG
    python liquid_amount.py ../poc_data/positive --tiles 2x2 --clahe

방식
----
SAM3가 반환한 모든 마스크 인스턴스(웅덩이가 여러 개 흩어져 있으면 여러 개)를
프롬프트 간 중복(같은 웅덩이를 여러 프롬프트가 각자 검출하는 경우)까지 합쳐서,
원본 이미지 대비 "합산" 면적 비율(area_ratio)을 구하고, 그 값을 --low/--high
기준선과 비교해 적음/보통/많음 3단계로 분류한다. 점수가 제일 높은 인스턴스
하나만 보지 않는다 — 작은 웅덩이가 여러 개면 합쳐서 많을 수 있고, 반대로
여러 개 잡혀도 다 작으면 합쳐도 적을 수 있다.

floor_rectify.py의 실제 cm^2 환산과 다른 점: 카메라 거리·각도 보정을 하지
않으므로, 같은 실제 크기라도 카메라에서 멀리 찍힌 웅덩이는 "적음"으로 낮게
나올 수 있다. 이 데이터셋처럼 촬영 구도(카메라 높이/각도)가 사진마다 비슷할
때 상대 비교 용도로 쓰기에 적합하다. 절대적인 cm^2 수치가 필요하면
estimate_liquid_area.py를 쓸 것.
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import cv2
import numpy as np

import quick_check
from estimate_liquid_area import build_model
from quick_check import DEFAULT_PROMPTS, merge_instances_full_res

# quick_check.DEFAULT_PROMPTS를 그대로 쓴다 — 대조군 분리에 슬라이싱으로 의존하지 않음
# (quick_check.py에서 프롬프트 목록을 바꾸면 자동으로 반영됨)
LIQUID_PROMPTS = DEFAULT_PROMPTS

LEVEL_COLOR = {"많음": (0, 0, 255), "보통": (0, 165, 255), "적음": (0, 220, 220)}


def classify(area_ratio: float, low: float, high: float) -> str:
    if area_ratio >= high:
        return "많음"
    if area_ratio >= low:
        return "보통"
    return "적음"


def instance_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def process_one(processor, amp_ctx, path: Path, qc_args, out_dir: Path, low: float, high: float):
    # quick_check 자체 프롬프트별 오버레이는 끈다 (여기서 등급 라벨이 붙은 오버레이를 따로 만듦)
    detect_args = copy.copy(qc_args)
    detect_args.no_vis = True
    results, roi_info = quick_check.check(processor, amp_ctx, path, LIQUID_PROMPTS, detect_args)
    instances = merge_instances_full_res(results, roi_info, LIQUID_PROMPTS)
    if not instances:
        return {"file": path.name, "detected": False, "level": "없음"}

    img_area = roi_info["H0"] * roi_info["W0"]
    areas = [float(m.sum()) for m, _ in instances]
    total_area_ratio = sum(areas) / img_area
    num_instances = len(instances)
    level = classify(total_area_ratio, low, high)
    best_score = max(s for _, s in instances)

    if not qc_args.no_vis:
        out_dir.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(path))
        vis = img.copy()
        tint = vis.copy()
        for m, _ in instances:
            tint[m] = LEVEL_COLOR[level]
        vis = cv2.addWeighted(tint, 0.45, vis, 0.55, 0)
        for m, s in instances:
            x0, y0, x1, y1 = instance_bbox(m)
            cv2.rectangle(vis, (x0, y0), (x1, y1), LEVEL_COLOR[level], 3)
            cv2.putText(vis, f"{s:.2f}", (x0, max(30, y0 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, LEVEL_COLOR[level], 2, cv2.LINE_AA)
        label = f"{level}  {num_instances}개 합산 area {total_area_ratio*100:.2f}%"
        cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{path.stem}__amount.jpg"), vis)

    return {"file": path.name, "detected": True, "level": level, "num_instances": num_instances,
            "score": best_score, "area_ratio_pct": total_area_ratio * 100,
            "largest_instance_pct": max(areas) / img_area * 100}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--out", type=Path, default=None, help="시각화 출력 폴더 (기본: <입력폴더>_amount)")
    ap.add_argument("--csv-out", type=Path, default=None, help="요약 CSV (기본: <출력폴더>/liquid_amount.csv)")
    ap.add_argument("--low", type=float, default=0.15,
                     help="이 area%% 미만이면 '적음' (기본 0.15%%)")
    ap.add_argument("--high", type=float, default=0.30,
                     help="이 area%% 이상이면 '많음' (기본 0.30%%)")
    # quick_check로 그대로 전달되는 SAM3 검출 옵션
    ap.add_argument("--tiles", default="2x2")
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--roi", type=quick_check.parse_roi, default=(0.0, 0.0, 1.0, 1.0))
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--score-thr", type=float, default=0.60)
    ap.add_argument("--min-area-ratio", type=float, default=0.0005)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--no-vis", action="store_true")
    args = ap.parse_args()
    args.nx, args.ny = quick_check.parse_tiles(args.tiles)
    low, high = args.low / 100.0, args.high / 100.0

    paths = ([args.path] if args.path.is_file()
              else sorted(p for p in args.path.iterdir() if p.suffix.lower() in quick_check.IMG_EXT))
    if not paths:
        raise SystemExit(f"이미지를 찾을 수 없습니다: {args.path}")

    out_dir = args.out or (args.path.parent / f"{args.path.name}_amount" if args.path.is_dir()
                            else args.path.parent / "amount")
    csv_out = args.csv_out or out_dir / "liquid_amount.csv"

    processor, amp_ctx = build_model(args.fp32)

    rows = []
    print(f"\n{'file':<18}{'level':<8}{'n':>3}{'area%(합산)':>12}{'area%(최대)':>12}")
    print("-" * 57)
    for path in paths:
        r = process_one(processor, amp_ctx, path, args, out_dir, low, high)
        rows.append(r)
        if r["detected"]:
            print(f"{r['file']:<18}{r['level']:<8}{r['num_instances']:>3}"
                  f"{r['area_ratio_pct']:>11.2f}%{r['largest_instance_pct']:>11.2f}%")
        else:
            print(f"{r['file']:<18}{'없음':<8}")

    n = {"많음": 0, "보통": 0, "적음": 0, "없음": 0}
    for r in rows:
        n[r["level"]] += 1
    print(f"\n완료: 많음 {n['많음']} / 보통 {n['보통']} / 적음 {n['적음']} / 없음 {n['없음']}  (기준: low={args.low}%, high={args.high}%)")
    if not args.no_vis:
        print(f"시각화 저장 위치: {out_dir.resolve()}")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "detected", "level", "num_instances", "score",
                                           "area_ratio_pct", "largest_instance_pct"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"CSV 저장: {csv_out}")


if __name__ == "__main__":
    main()
