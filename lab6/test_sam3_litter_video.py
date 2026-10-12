"""
test_sam3_litter_video.py — SAM3 영상 전용 API(promptable concept segmentation +
dense tracking)로 실제 3개 영상에서 "쓰레기"를 자동으로 찾고 추적할 수 있는지 확인.

test_sam3_litter.py(이미지 단일 프레임 테스트)에서 "trash" 프롬프트가 기존 YOLO가
실패했던 케이스(옆으로 넘어진 컵)까지 잡아내는 걸 확인했다. 이번엔 영상 전용 API로:
  1) 프레임 0에 "trash" 텍스트 프롬프트를 걸고
  2) propagate_in_video로 영상 끝까지 전파했을 때
  3) 프레임 0엔 없던 물건(영상 중간에 떨어뜨린 쓰레기)도 나중에 새 오브젝트로
     자동으로 잡히는지
확인한다. 이게 되면 지금 detect_dumping.py에서 직접 짠 "SAHI 샘플링 + 중심점
매칭 추적" 로직 전체를 SAM3 video predictor로 대체할 수 있다는 뜻.

사용법:
  python test_sam3_litter_video.py
결과: sam3_video_test_out/ 에 오브젝트별 대표 프레임(첫 등장/마지막 등장) 저장,
콘솔에 오브젝트별 등장 구간(초) 출력.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from sam3.model_builder import build_sam3_video_predictor

VIDEO_DIR = Path(__file__).parent
OUT_DIR = Path(__file__).parent / "sam3_video_test_out"
PROMPT = "trash"
VIDEOS = ["0903_test1.mp4", "0903_test2.mp4", "0903_test3.mp4"]


def propagate_in_video(predictor, session_id):
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(type="propagate_in_video", session_id=session_id)
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]
    return outputs_per_frame


def save_frame_with_boxes(video_path, frame_idx, out, save_path):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for obj_id, box_xywh, prob in zip(
        out["out_obj_ids"], out["out_boxes_xywh"], out["out_probs"]
    ):
        x, y, w, h = box_xywh
        draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=4)
        draw.text((x, max(0, y - 20)), f"id={obj_id} {prob:.2f}", fill=(255, 0, 0))
    image.save(save_path)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    gpus_to_use = list(range(torch.cuda.device_count())) or [0]
    predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

    for vname in VIDEOS:
        video_path = VIDEO_DIR / vname
        print(f"\n=== {vname} ===")

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        response = predictor.handle_request(
            request=dict(type="start_session", resource_path=str(video_path))
        )
        session_id = response["session_id"]

        predictor.handle_request(
            request=dict(
                type="add_prompt", session_id=session_id, frame_index=0, text=PROMPT
            )
        )

        outputs_per_frame = propagate_in_video(predictor, session_id)

        # obj_id -> [첫 등장 프레임, 마지막 등장 프레임, 등장 횟수, 마지막 out(시각화용)]
        obj_track = {}
        for frame_idx in sorted(outputs_per_frame.keys()):
            out = outputs_per_frame[frame_idx]
            for obj_id in out["out_obj_ids"]:
                obj_id = int(obj_id)
                if obj_id not in obj_track:
                    obj_track[obj_id] = [frame_idx, frame_idx, 0, None, None]
                obj_track[obj_id][1] = frame_idx
                obj_track[obj_id][2] += 1
                obj_track[obj_id][3] = frame_idx
                obj_track[obj_id][4] = out

        print(f"  총 {len(obj_track)}개 오브젝트 트랙 발견 (프롬프트: '{PROMPT}')")
        for obj_id, (first, last, count, last_frame_idx, last_out) in sorted(obj_track.items()):
            print(f"    - id={obj_id}: {first/fps:.1f}s ~ {last/fps:.1f}s ({count}프레임)")
            stem = video_path.stem
            save_frame_with_boxes(
                video_path, first, outputs_per_frame[first],
                OUT_DIR / f"{stem}_id{obj_id}_first_{first/fps:.1f}s.jpg",
            )
            save_frame_with_boxes(
                video_path, last, last_out,
                OUT_DIR / f"{stem}_id{obj_id}_last_{last/fps:.1f}s.jpg",
            )

        predictor.handle_request(request=dict(type="close_session", session_id=session_id))

    print(f"\n결과 이미지 저장 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
