#!/usr/bin/env python3
"""Build the data file behind monitor.html (the control-room style demo page).

The demo videos in data/final/ are cuts of the annotated videos, so each parking spot's
outline is already drawn in them: green = empty, red = occupied. monitor.html reads that
outline colour straight from the frame it is showing, so its available-space counter
always agrees with the boxes on screen. For that it needs to know where each outline is;
this script writes those positions (monitor_data.js) and checks that the outline really
is readable in every video.

Re-run after adding a video to data/final/ or changing which spots file belongs to it:
    python3 build_monitor.py

Each camera needs the spots file its video was annotated with (CAMERAS below). The video
must keep the full original frame (no crop/resize of the picture area).

Why the page reads pixels instead of using a precomputed timeline: the cuts were made
without re-encoding, and browsers disagree on where such a file starts (Firefox also plays
the frames before the cut point), so times measured here do not line up with playback.
"""
import json
import subprocess
import sys
import unicodedata
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "data" / "final"
OUT_PATH = ROOT / "monitor_data.js"

CAMERAS = [
    {"file": "주차장영상2.mp4", "name": "CAM 01", "zone": "B4", "spots": "spots/data3.json"},
    {"file": "주차장영상3.mp4", "name": "CAM 02", "zone": "B5", "spots": "spots/IMG_3280.json"},
    {"file": "주차장영상4.mp4", "name": "CAM 03", "zone": "B5", "spots": "spots/IMG_3281.json"},
    {"file": "주차장영상5.mp4", "name": "CAM 04", "zone": "B5", "spots": "spots/IMG_3278.json"},
]

# 구역별 전체 주차면 수. 페이지의 주차가능대수 = 이 값 - (그 구역 영상에서 빨강인 칸 수)
ZONE_CAPACITY = {"B4": 40, "B5": 40}

FPS = 30            # 색을 읽는 시간 해상도
BAND = 16           # 테두리를 찾는 폭(px). 흔들림 보정으로 폴리곤이 라벨 위치에서 조금 움직인다
LINE = 3            # analyze_occupancy.py 가 그리는 테두리 두께
GREEN_ON = 0.5      # 테두리 길이 대비 초록 화소 비율이 이 이상이면 공석(초록)
GREEN_OFF = 0.1     # 이 이하면 점유(빨강). 그 사이는 판정 보류
HOLD_FRAMES = 3     # 이만큼 연속으로 같아야 상태 변화로 인정 (압축 잡음 한두 프레임 무시)


def probe(video: Path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height:format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    return info["streams"][0]["width"], info["streams"][0]["height"], float(info["format"]["duration"])


def spot_bands(spots, width, height):
    """For each spot: the pixels to inspect (near its own outline, away from other spots'
    outlines — neighbours share an edge) and how many outline pixels to expect there."""
    outlines, bands = [], []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND + 1, 2 * BAND + 1))
    for s in spots:
        outline = np.zeros((height, width), np.uint8)
        cv2.polylines(outline, [np.array(s["polygon"], np.int32)], True, 255, LINE)
        outlines.append(outline)
        bands.append(cv2.dilate(outline, kernel))
    result = []
    for i in range(len(spots)):
        own = bands[i].copy()
        for j in range(len(spots)):
            if j != i:
                own[bands[j] > 0] = 0
        result.append({"mask": own > 0, "expected": int(np.count_nonzero((outlines[i] > 0) & (own > 0)))})
    return result


def read_states(video: Path, spots_path: Path):
    data = json.loads(spots_path.read_text())
    width, height, duration = probe(video)
    calib_w, calib_h = data["frame_size"]
    spots = [{"id": str(s["id"]),
              "polygon": [[x * width / calib_w, y * height / calib_h] for x, y in s["polygon"]]} for s in data["spots"]]
    bands = spot_bands(spots, width, height)

    # 검사할 영역만 잘라서 받는다 (ffmpeg 는 브라우저와 같은 시간축으로 디코딩한다)
    union = np.zeros((height, width), bool)
    for b in bands:
        union |= b["mask"]
    ys, xs = np.where(union)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cw, ch = x1 - x0, y1 - y0
    for b in bands:
        b["mask"] = b["mask"][y0:y1, x0:x1]

    # format=bgr24 를 crop 앞에 둔다: yuv420 상태에서 자르면 ffmpeg 가 홀수 크기/위치를 짝수로
    # 바꿔 버려서, 받은 프레임 크기가 cw x ch 와 달라지고 프레임 경계가 밀린다.
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video),
                             "-vf", f"fps={FPS},format=bgr24,crop={cw}:{ch}:{x0}:{y0}",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    raw = [[] for _ in spots]   # per frame: True(occupied) / False(empty) / None(outline not found)
    frame_bytes = cw * ch * 3
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(ch, cw, 3).astype(np.int16)
        b, g, r = frame[..., 0], frame[..., 1], frame[..., 2]
        green = (g > 140) & (g - r > 60) & (g - b > 60)
        # 초록 테두리가 있느냐만 본다. 초록 화소 비율은 공석일 때 ~1.0, 점유일 때 ~0.0 으로
        # 깨끗하게 갈리지만, 빨강은 브레이크등 불빛이나 바닥의 분홍 구획선과 섞여 믿을 수 없다.
        for i, band in enumerate(bands):
            ratio = np.count_nonzero(green & band["mask"]) / band["expected"]
            raw[i].append(False if ratio >= GREEN_ON else True if ratio <= GREEN_OFF else None)
    proc.wait()

    result = []
    for s, states in zip(spots, raw):
        n = len(states)
        unknown = sum(v is None for v in states)
        known = [v for v in states if v is not None]
        if not known:
            raise SystemExit(f"{video.name}: no green/red outline found for {s['id']} — is {spots_path.name} the right spots file?")
        state = known[0]
        changes, streak = [], 0
        for k, v in enumerate(states):
            if v is None or v == state:
                streak = 0
                continue
            streak += 1
            if streak >= HOLD_FRAMES:
                state = v
                changes.append({"t": round((k - HOLD_FRAMES + 1) / FPS, 2), "occupied": state})
                streak = 0
        result.append({"id": s["id"], "initial": known[0], "changes": changes, "unknown_frames": unknown, "frames": n,
                       "polygon": [[round(x), round(y)] for x, y in s["polygon"]]})
    return width, height, duration, result


def find_video(name: str) -> Path:
    """macOS 에서 온 파일은 한글 이름이 자모로 분해(NFD)돼 있어 문자열이 그대로는 안 맞는다."""
    wanted = unicodedata.normalize("NFC", name)
    for p in VIDEO_DIR.iterdir():
        if unicodedata.normalize("NFC", p.name) == wanted:
            return p
    raise SystemExit(f"missing video: {VIDEO_DIR / name}")


def main():
    cameras = []
    for cam in CAMERAS:
        video = find_video(cam["file"])
        width, height, duration, spots = read_states(video, ROOT / cam["spots"])
        print(f"{cam['name']} {cam['file']} ({duration:.1f}s, {width}x{height}, zone {cam['zone']})")
        for s in spots:
            # 여기 찍히는 시각은 확인용이다 (ffmpeg 기준 — 브라우저 재생 위치와는 몇 초 어긋날 수 있다)
            timeline = " -> ".join([("점유" if s["initial"] else "공석") + "@0"] +
                                   [f"{'점유' if c['occupied'] else '공석'}@{c['t']}" for c in s["changes"]])
            note = f"   [outline unreadable in {s['unknown_frames']}/{s['frames']} frames]" if s["unknown_frames"] else ""
            print(f"   {s['id']}: {timeline}{note}")
            if s["unknown_frames"] > 0.02 * s["frames"]:
                raise SystemExit(f"{cam['file']}: outline of {s['id']} is unreadable too often — "
                                 f"check that {cam['spots']} matches this video and the picture is not cropped")
        # 디스크의 실제 파일명을 그대로 URL 인코딩해 둔다 (정규화 형태가 바뀌면 서버가 못 찾는다)
        src = urllib.parse.quote(video.relative_to(ROOT).as_posix())
        cameras.append({"name": cam["name"], "zone": cam["zone"], "src": src, "width": width, "height": height,
                        "spots": [{"id": s["id"], "polygon": s["polygon"]} for s in spots]})

    missing = sorted({c["zone"] for c in cameras} - set(ZONE_CAPACITY))
    if missing:
        raise SystemExit(f"ZONE_CAPACITY has no entry for zone(s): {', '.join(missing)}")
    zones = [{"name": z, "capacity": ZONE_CAPACITY[z]} for z in dict.fromkeys(c["zone"] for c in cameras)]
    OUT_PATH.write_text("// build_monitor.py 가 생성한 파일 — 직접 고치지 말고 스크립트를 다시 실행할 것\n"
                        "window.MONITOR_DATA = " + json.dumps({"zones": zones, "cameras": cameras}, ensure_ascii=False, indent=1) + ";\n")
    print(f"-> {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
