"""
count_video_noline.py
라인 설정 없이 사람 탐지+트래킹으로 통행 인원 카운팅
- 새로운 track ID가 일정 프레임 이상 유지되면 통행 1회로 집계
  (min-frames 조건으로 순간 오탐 필터링)
- 결과 영상: results/annotated_<원본이름>.mp4
- 이벤트 로그: results/events_<원본이름>.csv

사용법:
  python count_video_noline.py --video videos/test1.mp4
옵션:
  --min-frames 10   ID가 10프레임 이상 유지되어야 카운트 (오탐 방지)
"""
import cv2
import csv
import argparse
from pathlib import Path
from ultralytics import YOLO

THRESHOLD = 3  # 청소 알림 기준


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/home/kevin/naver/lab2/test1.mp4")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--min-frames", type=int, default=10,
                        help="ID가 이 프레임 수 이상 유지돼야 카운트")
    parser.add_argument("--vid-stride", type=int, default=1)
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_video_path = out_dir / f"annotated_{video_path.stem}.mp4"
    out_csv_path = out_dir / f"events_{video_path.stem}.csv"

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = cv2.VideoWriter(str(out_video_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)

    seen_frames = {}      # track_id -> 누적 관측 프레임 수
    counted_ids = set()   # 이미 카운트된 ID
    total_count = 0
    events = []
    frame_idx = 0

    results = model.track(source=str(video_path), classes=[0],
                          tracker="bytetrack.yaml", conf=args.conf,
                          vid_stride=args.vid_stride, stream=True,
                          verbose=False)

    for r in results:
        frame = r.orig_img.copy()
        frame_idx += args.vid_stride
        current_n = 0

        if r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            boxes = r.boxes.xyxy.tolist()
            current_n = len(ids)

            for (x1, y1, x2, y2), tid in zip(boxes, ids):
                seen_frames[tid] = seen_frames.get(tid, 0) + 1

                # min-frames 이상 유지된 신규 ID -> 통행 +1
                if tid not in counted_ids and seen_frames[tid] >= args.min_frames:
                    counted_ids.add(tid)
                    total_count += 1
                    t_sec = frame_idx / fps
                    events.append([frame_idx, round(t_sec, 2), tid,
                                   total_count])
                    print(f"[{t_sec:6.2f}s] 신규 인원 id={tid} "
                          f"-> 누적 {total_count}")
                    if total_count % THRESHOLD == 0:
                        print(f"[ALERT] 통행 {total_count}회 도달 — 청소 알림!")

                color = (0, 200, 0) if tid in counted_ids else (0, 200, 255)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                              color, 2)
                cv2.putText(frame, f"id:{tid}", (int(x1), int(y1) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 오버레이: 누적 통행 + 현재 화면 인원
        cv2.rectangle(frame, (10, 10), (340, 95), (30, 30, 30), -1)
        cv2.putText(frame, f"Total: {total_count}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(frame, f"Now on screen: {current_n}", (20, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        writer.write(frame)

    writer.release()

    with open(out_csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_sec", "track_id", "cumulative_count"])
        wr.writerows(events)

    print("\n===== 결과 =====")
    print(f"총 통행(고유 ID): {total_count}회")
    print(f"결과 영상: {out_video_path}")
    print(f"이벤트 로그: {out_csv_path}")


if __name__ == "__main__":
    main()
