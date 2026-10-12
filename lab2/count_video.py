"""
count_video.py
핸드폰 촬영 영상에서 사람 트래킹 + 라인 크로싱 통행 카운팅
- 결과 영상: results/annotated_<원본이름>.mp4 (박스/라인/카운트 오버레이)
- 이벤트 로그: results/events.csv (frame, time_sec, track_id, direction, count)
- THRESHOLD 도달 시 콘솔에 [ALERT] 출력 (실서비스에선 웹훅으로 교체)

사용법:
  python count_video.py --video videos/test1.mp4 --line line.json
"""
import cv2
import json
import csv
import argparse
from pathlib import Path
from ultralytics import YOLO

THRESHOLD = 3  # 청소 알림 기준 통행 횟수
ENTER_DIR = "A->B"  # 이 방향만 "이용 1회"로 카운트 (반대 방향=퇴장, 왕복 중복 방지)
MIN_GAP_SEC = 1.5  # 같은 id가 이 시간 안에 다시 크로싱하면 라인 위 잔류 노이즈로 보고 무시


def side_of_line(p1, p2, pt):
    """점 pt가 라인(p1->p2)의 어느 쪽에 있는지 부호로 반환 (외적)"""
    return (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="videos/test1.mp4")
    parser.add_argument("--line", default="line.json")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--vid-stride", type=int, default=1,
                        help="프레임 스킵 (CPU 느리면 2~3)")
    parser.add_argument("--show", action="store_true", help="실시간 창 표시")
    args = parser.parse_args()

    with open(args.line) as f:
        line_cfg = json.load(f)
    p1, p2 = tuple(line_cfg["p1"]), tuple(line_cfg["p2"])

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

    prev_side = {}   # track_id -> 마지막 부호
    last_cross_time = {}  # track_id -> 마지막으로 카운트된 크로싱 시각(초)
    total_count = 0
    dir_count = {"A->B": 0, "B->A": 0}
    events = []
    frame_idx = 0

    results = model.track(source=str(video_path), classes=[0],
                          tracker="bytetrack.yaml", conf=args.conf,
                          vid_stride=args.vid_stride, stream=True,
                          verbose=False)

    for r in results:
        frame = r.orig_img.copy()
        frame_idx += args.vid_stride

        if r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            boxes = r.boxes.xyxy.tolist()
            for (x1, y1, x2, y2), tid in zip(boxes, ids):
                # 발 위치(박스 하단 중앙) 기준 — 상체만 걸쳐도 오카운트 방지
                cx, cy = (x1 + x2) / 2, y2
                s = side_of_line(p1, p2, (cx, cy))

                prev = prev_side.get(tid)
                t_sec = frame_idx / fps
                if prev is not None and prev * s < 0:  # 부호 반전 = 라인 통과
                    last_t = last_cross_time.get(tid)
                    if last_t is not None and t_sec - last_t < MIN_GAP_SEC:
                        pass  # 라인 위 잔류로 인한 재크로싱 노이즈 -> 무시
                    else:
                        last_cross_time[tid] = t_sec
                        direction = "A->B" if s > 0 else "B->A"
                        dir_count[direction] += 1
                        if direction == ENTER_DIR:  # 입장 방향만 이용 카운트 (왕복 중복 방지)
                            total_count += 1
                            events.append([frame_idx, round(t_sec, 2), tid,
                                           direction, total_count])
                            print(f"[{t_sec:6.2f}s] id={tid} {direction} "
                                  f"-> 누적 {total_count}")
                            if total_count % THRESHOLD == 0:
                                print(f"[ALERT] 통행 {total_count}회 도달 — 청소 알림!")
                        else:
                            print(f"[{t_sec:6.2f}s] id={tid} {direction} (퇴장, 미카운트)")
                if s != 0:
                    prev_side[tid] = s

                # 시각화: 박스 + ID
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                              (255, 160, 0), 2)
                cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"id:{tid}", (int(x1), int(y1) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 160, 0), 2)

        # 라인 + 카운트 오버레이
        cv2.line(frame, p1, p2, (0, 220, 0), 3)
        cv2.rectangle(frame, (10, 10), (330, 95), (30, 30, 30), -1)
        cv2.putText(frame, f"Total: {total_count}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(frame,
                    f"A->B: {dir_count['A->B']}  B->A: {dir_count['B->A']}",
                    (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (200, 200, 200), 2)

        writer.write(frame)
        if args.show:
            cv2.imshow("count", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    with open(out_csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_sec", "track_id", "direction",
                     "cumulative_count"])
        wr.writerows(events)

    print("\n===== 결과 =====")
    print(f"총 통행: {total_count}회 (A->B {dir_count['A->B']}, "
          f"B->A {dir_count['B->A']})")
    print(f"결과 영상: {out_video_path}")
    print(f"이벤트 로그: {out_csv_path}")


if __name__ == "__main__":
    main()
