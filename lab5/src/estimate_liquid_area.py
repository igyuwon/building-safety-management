"""
SAM3로 검출한 액체(웅덩이) 마스크를 floor_rectify의 호모그래피로 실제 cm^2 면적으로 환산.

    python estimate_liquid_area.py ../poc_data/positive --points-file points.json
    python estimate_liquid_area.py ../poc_data/positive/IMG_1189.JPG --points-file points.json
    python estimate_liquid_area.py ../poc_data/positive --points-file points.json --tiles 2x2 --clahe

points.json은 tile_picker 아티팩트로 만든, floor_rectify.py --points-file과 동일한 형식:
    {"IMG_xxxx.JPG": {"points": [[x,y]x4], "tiles": [nx,ny], "tile_cm": 45}, ...}
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from floor_rectify import compute_rectification, RectifyError
import quick_check
from quick_check import DEFAULT_PROMPTS, merge_instances_full_res

# quick_check.DEFAULT_PROMPTS를 그대로 쓴다 — 대조군 분리에 슬라이싱으로 의존하지 않음
# (quick_check.py에서 프롬프트 목록을 바꾸면 자동으로 반영됨)
LIQUID_PROMPTS = DEFAULT_PROMPTS

OVERLAY_COLOR = (0, 165, 255)  # BGR, 주황
GRID_COLOR = (90, 220, 90)     # BGR, 연두 — 격자가 정사각형인지 육안 검증용


def draw_verify_grid(vis, rect, tile_cm):
    """정류된 이미지 위에 tile_cm 간격의 격자를 그린다. 타일이 실제로 정사각형으로
    폈는지 눈으로 확인하는 용도 (호모그래피가 맞다면 격자 칸도 정사각형으로 보여야 함)."""
    step = tile_cm * rect.px_per_cm
    for x in np.arange(0, rect.out_w, step):
        cv2.line(vis, (int(x), 0), (int(x), rect.out_h), GRID_COLOR, 1, cv2.LINE_AA)
    for y in np.arange(0, rect.out_h, step):
        cv2.line(vis, (0, int(y)), (rect.out_w, int(y)), GRID_COLOR, 1, cv2.LINE_AA)
    return vis


def build_model(fp32: bool):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"모델 로딩... (device={dev}, {'fp32' if fp32 else 'autocast bf16'})")
    model = quick_check.build_sam3_image_model().to(dev)
    if fp32:
        model = model.float()
    processor = quick_check.Sam3Processor(model.eval())

    import contextlib
    if fp32 or dev == "cpu":
        amp_ctx = contextlib.nullcontext
    else:
        def amp_ctx():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return processor, amp_ctx


def process_one(processor, amp_ctx, path: Path, calib: dict, qc_args, out_dir: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise RectifyError(f"이미지를 열 수 없습니다: {path}")

    rect = compute_rectification(
        img, points=calib["points"], tiles=calib["tiles"],
        tile_cm=calib.get("tile_cm", 45.0), px_per_cm=qc_args.px_per_cm,
        force=qc_args.force)

    # quick_check 자체 프롬프트별 오버레이(SAM3 원본 예측, 왜곡 없는 사진 위)는
    # sam3_raw/ 밑에 그대로 저장 — 프롬프트마다 뭐가 잡혔는지 눈으로 확인하는 용도.
    detect_args = copy.copy(qc_args)
    detect_args.out = out_dir / "sam3_raw"
    results, roi_info = quick_check.check(processor, amp_ctx, path, LIQUID_PROMPTS, detect_args)
    instances = merge_instances_full_res(results, roi_info, LIQUID_PROMPTS)
    if not instances:
        return {"file": path.name, "detected": False}

    # 검출된 웅덩이가 여러 개면 겹치지 않는 인스턴스들을 합쳐 하나의 마스크로 만들고
    # 그 총합에 대해 실제 면적을 구한다 (점수가 제일 높은 것 하나만 쓰면 나머지를 놓친다).
    mask_union = np.zeros_like(instances[0][0])
    for m, _ in instances:
        mask_union |= m
    area_cm2 = rect.area_cm2(mask_union)
    num_instances = len(instances)
    best_score = max(s for _, s in instances)

    if not qc_args.no_vis:
        out_dir.mkdir(parents=True, exist_ok=True)

        # 정류 결과 + 액체 마스크 + 검증용 격자(타일 간격과 같은 tile_cm 눈금)
        floor = rect.warp(img)
        mask_warp = rect.warp(mask_union.astype(np.uint8), interpolation=cv2.INTER_NEAREST) > 0
        vis = floor.copy()
        tint = vis.copy()
        tint[mask_warp] = OVERLAY_COLOR
        vis = cv2.addWeighted(tint, 0.45, vis, 0.55, 0)
        draw_verify_grid(vis, rect, calib.get("tile_cm", 45.0))
        label = f"{num_instances}개 합산  {area_cm2/1e4:.3f} m^2  (score {best_score:.2f})"
        cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{path.stem}__liquid_area.jpg"), vis)

    return {"file": path.name, "detected": True, "num_instances": num_instances,
            "score": best_score, "area_cm2": area_cm2, "area_m2": area_cm2 / 1e4}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--points-file", type=Path, required=True,
                     help="floor_rectify 좌표 캘리브레이션 JSON (tile_picker 아티팩트 출력)")
    ap.add_argument("--out", type=Path, default=None,
                     help="시각화 출력 폴더 (기본: <입력폴더>_liquid)")
    ap.add_argument("--csv-out", type=Path, default=None,
                     help="요약 CSV 저장 경로 (기본: <출력폴더>/liquid_areas.csv)")
    ap.add_argument("--px-per-cm", type=float, default=2.0, help="정류 캔버스 해상도 (cm당 픽셀)")
    ap.add_argument("--force", action="store_true", help="정류 검증 실패해도 강제 진행")
    # quick_check로 그대로 전달되는 SAM3 검출 옵션
    ap.add_argument("--tiles", default="2x2")
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--roi", type=quick_check.parse_roi, default=(0.0, 0.0, 1.0, 1.0),
                     help="SAM3 검출용 정규화 크롭 (floor_rectify의 --roi와 별개)")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--score-thr", type=float, default=0.60)
    ap.add_argument("--min-area-ratio", type=float, default=0.0005)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--no-vis", action="store_true")
    args = ap.parse_args()
    args.nx, args.ny = quick_check.parse_tiles(args.tiles)

    with open(args.points_file, encoding="utf-8") as f:
        calib_all = json.load(f)

    if args.path.is_dir():
        items = [(args.path / name, calib) for name, calib in calib_all.items()
                  if (args.path / name).exists()]
        out_dir = args.out or args.path.parent / f"{args.path.name}_liquid"
    else:
        name = args.path.name
        if name not in calib_all:
            raise SystemExit(f"points-file에 '{name}' 캘리브레이션이 없습니다.")
        items = [(args.path, calib_all[name])]
        out_dir = args.out or args.path.parent / "liquid"

    if not items:
        raise SystemExit("처리할 이미지가 없습니다 (points-file과 폴더 내용이 안 맞습니다).")
    csv_out = args.csv_out or out_dir / "liquid_areas.csv"

    processor, amp_ctx = build_model(args.fp32)

    rows = []
    print(f"\n{'file':<18}{'detected':>10}{'n':>4}{'score':>8}{'area_m2':>10}")
    print("-" * 50)
    for path, calib in items:
        try:
            r = process_one(processor, amp_ctx, path, calib, args, out_dir)
        except RectifyError as e:
            r = {"file": path.name, "detected": False, "error": str(e).splitlines()[0]}
        rows.append(r)
        if r["detected"]:
            print(f"{r['file']:<18}{'yes':>10}{r['num_instances']:>4}{r['score']:>8.3f}{r['area_m2']:>10.3f}")
        else:
            tag = r.get("error", "미검출")
            print(f"{r['file']:<18}{'no':>10}{tag[:34]}")

    n_hit = sum(1 for r in rows if r["detected"])
    print(f"\n완료: {n_hit}/{len(rows)}장에서 액체 검출")
    if not args.no_vis:
        print(f"시각화 저장 위치: {out_dir.resolve()}")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "detected", "num_instances", "score", "area_cm2", "area_m2", "error"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"CSV 저장: {csv_out}")


if __name__ == "__main__":
    main()
