"""
액체 감지 간이 확인 — 타일 분할 지원판

    python quick_check.py IMG_1174.JPG                      # 원본 1장 그대로
    python quick_check.py ./positive --tiles 2x2            # 4분할
    python quick_check.py ./positive --tiles 2x2 --roi 0,0.45,1,1   # 바닥만 4분할
    python quick_check.py ./positive --tiles 2x2 --clahe    # 대비 증폭까지
    python quick_check.py ./positive --fp32                 # dtype 오류 시

왜 타일 분할인가
---------------
SAM 3는 입력을 ~1008px로 리사이즈한다. 4032x3024 폰 사진에서 화면의 5%를
차지하는 웅덩이는 50픽셀짜리로 쪼그라들어 사실상 사라진다.
2x2로 자르면 유효 해상도가 2배가 된다. --roi로 바닥만 남기면 더 커진다.

읽는 법
------
  마른 바닥 사진에서 액체 프롬프트가 0.3 이상이면 그건 오탐이다.
  대조군 'floor' / 'shadow on the floor'와 반드시 비교할 것.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_PROMPTS = [
    "puddle of liquid",
    "spilled liquid on the floor",

]


# ---------------------------------------------------------------------------
# 텐서 변환
# ---------------------------------------------------------------------------

def to_masks(m):
    if m is None:
        return np.zeros((0, 1, 1), dtype=bool)
    if isinstance(m, torch.Tensor):
        m = m.detach().float().cpu().numpy()
    m = np.asarray(m)
    if m.ndim == 4:
        m = m[:, 0]
    elif m.ndim == 2:
        m = m[None]
    return m > 0.5


def to_scores(s):
    if s is None:
        return np.zeros((0,), dtype=np.float32)
    if isinstance(s, torch.Tensor):
        s = s.detach().float().cpu().numpy()
    return np.asarray(s).reshape(-1)


# ---------------------------------------------------------------------------
# 타일 분할
# ---------------------------------------------------------------------------

def make_tiles(w: int, h: int, nx: int, ny: int, overlap: float
               ) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) 리스트. overlap 비율만큼 서로 겹치게 자른다.

    겹침이 없으면 이음새에 걸친 웅덩이가 두 조각으로 잘려 각각 작아진다.
    """
    if nx <= 1 and ny <= 1:
        return [(0, 0, w, h)]

    tw, th = w / nx, h / ny
    ox, oy = tw * overlap, th * overlap
    boxes = []
    for iy in range(ny):
        for ix in range(nx):
            x0 = max(0, int(ix * tw - ox))
            y0 = max(0, int(iy * th - oy))
            x1 = min(w, int((ix + 1) * tw + ox))
            y1 = min(h, int((iy + 1) * th + oy))
            boxes.append((x0, y0, x1, y1))
    return boxes


def paste(mask_t: np.ndarray, box, full_shape) -> np.ndarray:
    """타일 좌표 마스크를 원본 크기 캔버스에 붙인다."""
    x0, y0, x1, y1 = box
    canvas = np.zeros(full_shape, dtype=bool)
    canvas[y0:y1, x0:x1] = mask_t
    return canvas


def merge(masks: list[np.ndarray], scores: list[float], iou_thr: float = 0.3):
    """타일 경계에서 쪼개진 같은 웅덩이를 합친다. score는 최대값 유지."""
    out_m: list[np.ndarray] = []
    out_s: list[float] = []
    order = np.argsort(scores)[::-1]
    for i in order:
        m, s = masks[i], scores[i]
        for j, mm in enumerate(out_m):
            inter = np.logical_and(m, mm).sum()
            if inter and inter / min(m.sum(), mm.sum()) >= iou_thr:
                out_m[j] = np.logical_or(mm, m)
                out_s[j] = max(out_s[j], s)
                break
        else:
            out_m.append(m)
            out_s.append(s)
    return out_m, out_s


# ---------------------------------------------------------------------------
# 전처리 / 시각화
# ---------------------------------------------------------------------------

def apply_clahe(rgb: np.ndarray) -> np.ndarray:
    """무광 바닥의 미묘한 명도차를 증폭. 물이 육안으로도 잘 보이게 된다."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def overlay(bgr, masks, scores, boxes=None):
    vis = bgr.copy()
    if boxes and len(boxes) > 1:
        for (x0, y0, x1, y1) in boxes:
            cv2.rectangle(vis, (x0, y0), (x1, y1), (200, 200, 200), 2)
    for m, s in zip(masks, scores):
        ov = vis.copy()
        ov[m] = (0, 165, 255)
        vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
        ys, xs = np.where(m)
        if len(xs):
            cv2.rectangle(vis, (xs.min(), ys.min()), (xs.max(), ys.max()),
                          (0, 165, 255), 3)
            cv2.putText(vis, f"{s:.2f}", (int(xs.min()), max(30, int(ys.min()) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return vis


# ---------------------------------------------------------------------------
# 본체
# ---------------------------------------------------------------------------

@torch.inference_mode()
def check(processor, amp_ctx, path: Path, prompts: list[str], args):
    # EXIF Orientation을 반영해서 cv2.imread(자동 회전 적용)와 같은 좌표계로 맞춘다.
    # 안 맞추면 SAM3 마스크 좌표가 floor_rectify/points.json 좌표계와 어긋난다.
    pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    rgb_full = np.array(pil)
    H0, W0 = rgb_full.shape[:2]

    # ROI 크롭 (정규화 좌표)
    rx0, ry0, rx1, ry1 = args.roi
    ox, oy = int(W0 * rx0), int(H0 * ry0)
    rgb = rgb_full[oy:int(H0 * ry1), ox:int(W0 * rx1)]
    if args.clahe:
        rgb = apply_clahe(rgb)
    H, W = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    boxes = make_tiles(W, H, args.nx, args.ny, args.overlap)

    # 타일별로 인코더 1회씩 -> state 캐시 (프롬프트는 재사용)
    states = []
    for (x0, y0, x1, y1) in boxes:
        tile = Image.fromarray(rgb[y0:y1, x0:x1])
        with amp_ctx():
            states.append(processor.set_image(tile))

    print(f"\n=== {path.name}  원본 {W0}x{H0} → ROI {W}x{H} → "
          f"타일 {args.nx}x{args.ny} ({len(boxes)}개, ~{W//args.nx}x{H//args.ny}) ===")
    print(f"{'prompt':<30}{'n':>4}{'best':>8}{'area%':>8}{'tile':>7}")
    print("-" * 57)

    results = {}
    for p in prompts:
        all_m: list[np.ndarray] = []
        all_s: list[float] = []
        best_tile = -1
        best_val = 0.0

        for ti, ((x0, y0, x1, y1), st) in enumerate(zip(boxes, states)):
            with amp_ctx():
                res = processor.set_text_prompt(state=st, prompt=p)
            masks, scores = to_masks(res.get("masks")), to_scores(res.get("scores"))
            tile_area = (x1 - x0) * (y1 - y0)

            for m, s in zip(masks, scores):
                if s < args.score_thr:
                    continue
                if m.sum() / tile_area < args.min_area_ratio:
                    continue
                all_m.append(paste(m, (x0, y0, x1, y1), (H, W)))
                all_s.append(float(s))
                if s > best_val:
                    best_val, best_tile = float(s), ti

        if all_m:
            all_m, all_s = merge(all_m, all_s)
            bi = int(np.argmax(all_s))
            area = all_m[bi].sum() / (H * W) * 100
            flag = "  <-- 확인" if all_s[bi] >= 0.5 else ""
            print(f"{p[:28]:<30}{len(all_m):>4}{all_s[bi]:>8.3f}"
                  f"{area:>7.2f}%{best_tile:>7}{flag}")
            if not args.no_vis:
                args.out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.out / f"{path.stem}__{p.replace(' ', '_')}.jpg"),
                            overlay(bgr, all_m, all_s, boxes))
        else:
            print(f"{p[:28]:<30}{0:>4}{'-':>8}{'-':>8}{'-':>7}")
        results[p] = {"masks": all_m, "scores": all_s}

    roi_info = {"H": H, "W": W, "H0": H0, "W0": W0, "ox": ox, "oy": oy}
    return results, roi_info


def merge_instances_full_res(results: dict, roi_info: dict, prompts: list[str] | None = None,
                              iou_thr: float = 0.3):
    """results(check() 반환값)의 모든 프롬프트·인스턴스를 모아 원본 해상도로 옮기고,
    겹치는 마스크는 하나로 합친다 (서로 다른 프롬프트가 같은 웅덩이를 중복 검출하는
    경우 방지). 웅덩이가 여러 개 흩어져 있으면 그만큼 여러 개가 리스트로 나온다 —
    "액체가 많은지"는 이 리스트 전체를 합산해서 판단해야 하며, 점수가 제일 높은
    하나만 쓰면 나머지 웅덩이를 놓치게 된다.

    반환: [(mask: 원본 해상도 bool 배열, score), ...] (검출 없으면 빈 리스트)"""
    all_m, all_s = [], []
    for p, r in results.items():
        if prompts is not None and p not in prompts:
            continue
        all_m.extend(r["masks"])
        all_s.extend(r["scores"])
    if not all_m:
        return []
    merged_m, merged_s = merge(all_m, all_s, iou_thr=iou_thr)

    ox, oy = roi_info["ox"], roi_info["oy"]
    out = []
    for m, s in zip(merged_m, merged_s):
        full = np.zeros((roi_info["H0"], roi_info["W0"]), dtype=bool)
        full[oy:oy + roi_info["H"], ox:ox + roi_info["W"]] = m
        out.append((full, float(s)))
    return out


def parse_tiles(s: str) -> tuple[int, int]:
    a, _, b = s.lower().partition("x")
    return int(a), int(b or a)


def parse_roi(s: str) -> tuple[float, float, float, float]:
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("roi 형식: x0,y0,x1,y1 (0~1)")
    return tuple(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--out", type=Path, default=Path("qc"))
    ap.add_argument("-p", "--prompt", action="append", default=None)
    ap.add_argument("--tiles", default="2x2", help="'2x2', '3x3', '1x1'(분할 안함)")
    ap.add_argument("--overlap", type=float, default=0.15, help="타일 겹침 비율")
    ap.add_argument("--roi", type=parse_roi, default=(0.0, 0.0, 1.0, 1.0),
                    help="정규화 크롭 x0,y0,x1,y1. 바닥만 보려면 0,0.45,1,1")
    ap.add_argument("--clahe", action="store_true", help="대비 증폭 전처리")
    ap.add_argument("--score-thr", type=float, default=0.20)
    ap.add_argument("--min-area-ratio", type=float, default=0.0005,
                    help="타일 면적 대비. 분할하면 상대 면적이 커지므로 낮게 잡음")
    ap.add_argument("--fp32", action="store_true",
                    help="autocast 대신 float32 강제 (dtype 오류 시)")
    ap.add_argument("--no-vis", action="store_true")
    args = ap.parse_args()
    args.nx, args.ny = parse_tiles(args.tiles)

    paths = ([args.path] if args.path.is_file()
             else sorted(p for p in args.path.iterdir()
                         if p.suffix.lower() in IMG_EXT))
    if not paths:
        raise SystemExit(f"이미지를 찾을 수 없습니다: {args.path}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"모델 로딩... (device={dev}, {'fp32' if args.fp32 else 'autocast bf16'})")
    model = build_sam3_image_model().to(dev)
    if args.fp32:
        model = model.float()
    processor = Sam3Processor(model.eval())

    import contextlib
    if args.fp32 or dev == "cpu":
        amp_ctx = contextlib.nullcontext
    else:
        def amp_ctx():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    for p in paths:
        check(processor, amp_ctx, p, args.prompt or DEFAULT_PROMPTS, args)

    if not args.no_vis:
        print(f"\n오버레이 저장됨: {args.out.resolve()}")
    print("\n[해석] 마른 바닥에서 액체 프롬프트가 0.3 이상이면 오탐입니다.")
    print("       'floor'가 잘 잡히는지부터 확인하세요. 이게 안 되면 설치 문제입니다.")


if __name__ == "__main__":
    main()
