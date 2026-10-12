"""
test_sam3_litter.py — SAM3(텍스트 프롬프트 기반 오픈보캐뷸러리 탐지)로
TACO/COCO YOLO가 놓쳤던 쓰레기를 잡을 수 있는지 확인하는 테스트 스크립트.

배경:
  - YOLO(TACO/COCO)는 고정된 클래스 집합 + bbox 회귀 방식이라
    * 찌그러진 캔(학습 데이터의 "깨끗한 캔" 형태와 다름) → IMG_1320, 위치는 겨우 잡았지만
      라벨이 "Clear plastic bottle(0.16)"로 완전히 틀림
    * 옆으로 넘어진 종이컵(평소의 "세워진 컵" 자세와 다름) → IMG_1321, TACO/COCO 둘 다 탐지 자체를 실패
    같은 "흔치 않은 자세/형태"에 취약했다.
  - SAM3는 "promptable concept segmentation"을 지원해서, 고정 클래스가 아니라
    자유로운 문구("crushed can", "cup lying on its side" 등)로 이미지 내 모든
    인스턴스를 다시 찾아볼 수 있다. 이게 실제로 더 잘 잡는지 확인하는 게 이 스크립트의 목적.

사용법:
  python test_sam3_litter.py
결과: sam3_test_out/ 에 프롬프트별 박스가 그려진 이미지 저장 + 콘솔에 점수 출력.
"""
import os
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

SCRATCH_DIR = Path(
    "/tmp/claude-2022/-home-kevin/3b9f8b03-9a8a-4fde-be2a-cf1135748567/scratchpad"
)
OUT_DIR = Path(__file__).parent / "sam3_test_out"
CONFIDENCE_THRESHOLD = 0.3

# (테스트 이미지, 시도해볼 텍스트 프롬프트들)
# 앞의 두 개는 기존 YOLO가 실패했던 어려운 케이스, 마지막은 성공했던 대조군.
TEST_CASES = [
    ("orig_1320_34s.png", ["can", "crushed can", "trash", "aluminum can on the floor"]),
    ("can_still_raw.png", ["can", "crushed can", "trash"]),
    ("orig_1321_19s.png", ["cup", "paper cup", "trash", "cup lying on its side"]),
    ("cup_1321_crop.png", ["cup", "paper cup", "trash", "cup lying on its side"]),
    ("v3_orig_11s.png", ["cup", "paper cup"]),  # 대조군: COCO가 89%로 잘 잡았던 케이스
]


def main():
    OUT_DIR.mkdir(exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"
    model = build_sam3_image_model(bpe_path=bpe_path)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)

    for fname, prompts in TEST_CASES:
        img_path = SCRATCH_DIR / fname
        if not img_path.exists():
            print(f"[건너뜀] {fname} 없음")
            continue

        image = Image.open(img_path).convert("RGB")
        print(f"\n=== {fname} ({image.width}x{image.height}) ===")
        state = processor.set_image(image)

        for prompt in prompts:
            processor.reset_all_prompts(state)
            state = processor.set_text_prompt(state=state, prompt=prompt)

            boxes = state["boxes"].cpu().tolist() if len(state.get("boxes", [])) else []
            scores = state["scores"].cpu().tolist() if len(state.get("scores", [])) else []
            print(f"  프롬프트 '{prompt}': {len(boxes)}건 탐지")
            for box, score in zip(boxes, scores):
                print(f"    - score={score:.2f} box={[round(v, 1) for v in box]}")

            vis = image.copy()
            draw = ImageDraw.Draw(vis)
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=4)
                draw.text((x1, max(0, y1 - 20)), f"{prompt} {score:.2f}", fill=(255, 0, 0))
            safe_prompt = prompt.replace(" ", "_")
            vis.save(OUT_DIR / f"{img_path.stem}__{safe_prompt}.jpg")

    print(f"\n결과 이미지 저장 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
