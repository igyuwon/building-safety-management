"""
calibrate.py
영상 첫 프레임에서 마우스로 카운팅 라인 두 점을 클릭 → line.json 저장
사용법: python calibrate.py --video videos/test1.mp4
"""
import cv2
import json
import argparse

points = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        print(f"점 {len(points)}: ({x}, {y})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/home/kevin/naver/lab2/test1.mp4")
    parser.add_argument("--out", default="line.json")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise SystemExit(f"영상을 열 수 없습니다: {args.video}")

    print("카운팅 라인의 시작점과 끝점을 클릭하세요. (r: 리셋, s: 저장, q: 종료)")
    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrate", on_mouse)

    while True:
        vis = frame.copy()
        for p in points:
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(vis, points[0], points[1], (0, 255, 0), 2)
        cv2.imshow("calibrate", vis)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
            print("리셋")
        elif key == ord("s") and len(points) == 2:
            data = {"p1": list(points[0]), "p2": list(points[1]),
                    "video": args.video,
                    "frame_size": [frame.shape[1], frame.shape[0]]}
            with open(args.out, "w") as f:
                json.dump(data, f, indent=2)
            print(f"저장 완료: {args.out} -> {data}")
            break
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
