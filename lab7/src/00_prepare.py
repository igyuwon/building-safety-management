#!/usr/bin/env python3
"""mp4 1개 -> 16kHz mono wav + 기준 프레임 + ROI 오버레이 이미지

사용법:
    python src/00_prepare.py data/raw/IMG_1298.mp4
    python src/00_prepare.py data/raw/S1.mp4 --zones config/zones_3rack.json
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
_zones_path = "config/zones.json"
if "--zones" in sys.argv:
    _i = sys.argv.index("--zones")
    _zones_path = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]
CFG = json.loads((ROOT / _zones_path).read_text(encoding="utf-8"))


def extract_audio(src: Path) -> Path:
    out = ROOT / "data" / f"{src.stem}_16k.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", str(out)],
        check=True,
    )
    return out


def reference_frame(src: Path) -> Path:
    """워밍업 구간을 건너뛴 첫 안정 프레임을 기준 프레임으로 저장."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(CFG["warmup_sec"] * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("기준 프레임을 읽지 못했습니다. warmup_sec 를 줄여보세요.")
    out = ROOT / "out/frames/reference.jpg"
    cv2.imwrite(str(out), frame)
    return out


def draw_zones(ref: Path) -> Path:
    """ROI 가 실제 랙 위에 올라갔는지 눈으로 확인하기 위한 오버레이."""
    img = cv2.imread(str(ref))
    for key, z in CFG["zones"].items():
        x1, y1, x2, y2 = z["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 3)
        cv2.putText(img, f'{key} thr={z["diff_thr"]}', (x1 + 6, y1 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
    out = ROOT / "out/frames/zones_overlay.jpg"
    cv2.imwrite(str(out), img)
    return out


if __name__ == "__main__":
    src = Path(sys.argv[1])
    cap = cv2.VideoCapture(str(src))
    meta = {
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 3),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    meta["duration_sec"] = round(meta["frames"] / meta["fps"], 2)
    cap.release()

    wav = extract_audio(src)
    ref = reference_frame(src)
    ovl = draw_zones(ref)

    (ROOT / "out/json/meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    print(f"[prepare] wav={wav}\n[prepare] ref={ref}\n[prepare] overlay={ovl}")
    print(f"→ zones_overlay.jpg 를 열어 {len(CFG['zones'])}개 박스가 랙 위에 맞는지 먼저 확인하세요.")
