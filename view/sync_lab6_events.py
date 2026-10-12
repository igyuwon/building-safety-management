#!/usr/bin/env python3
"""Pull SAM3 detection results from the lab6 pipeline into the view app.

lab6/detect_dumping.py runs SAM3 (+ a person YOLO) over recorded video and
writes results/summary.json — a flat list of {video, event_id, time_sec,
label, bbox, status} records, where `label` is "<name>(<confidence>)" e.g.
"cardboard box(0.91)".

This script re-reads that summary, splits the confidence back out of the
label string, and writes a plain view/lab6_events.json that app.js can
fetch. The confidence threshold is applied in the browser (see
CONF_THRESHOLD in detections.js), not here — this file carries every
detection so the threshold can be tuned without re-running this script.

타임라인에 대해 (건드리지 말 것)
  lab6의 time_sec은 "프레임 인덱스 / fps" 기준이라, 촬영본 일부에서 컨테이너
  길이와 어긋나 보인다(2층긴복도: 프레임 기준 99.1초 vs 컨테이너 92.9초).
  ffprobe로 원시 PTS를 보면 첫 값이 -6.167초라 "그만큼 밀어야 한다"고
  판단하기 쉬운데, 실제로는 보정하면 안 된다. 이 파일들에는 edit list가
  있어서 플레이어(브라우저)와 ffmpeg -ss 는 이미 그것을 반영해 0부터
  재생하고, OpenCV의 프레임 인덱싱도 같은 기준을 따른다. ffprobe의
  packet=pts_time 만 edit list 적용 전 값을 보여줄 뿐이다.
  검증: 두 영상에서 보정 없는 시각의 프레임을 뽑아 bbox를 그려보니 물체에
  정확히 맞았고(2층긴복도 31.97초=손에 든 박스, 옥상정원 32.97초=바닥의
  페트병), 보정한 시각은 빈 바닥이었다. 그러므로 시각은 그대로 넘긴다.

떨어진 시각(landed_sec)
  DUMPED의 time_sec은 트랙이 "처음 보인" 시각이라, 사람이 물건을 들고
  걸어가는 중일 때가 많다(2층긴복도: 31.97초는 손에 든 상태, 실제로 바닥에
  닿는 건 34.4초). 반면 bbox는 방치 판정 시점의 바닥 위치다. 그래서 time_sec
  에 bbox를 그리면 "떨어지기 전에 박스가 뜬다".
  여기서 원본 영상을 열어, 물체가 확실히 놓여 있는 뒤쪽 시각의 bbox 영역을
  기준으로 삼고 0.1초씩 거꾸로 훑어 그 모습이 처음 나타난 시각을
  landed_sec으로 넣는다(약간의 흔들림을 견디도록 주변 여백 안에서 템플릿
  매칭). 영상이 없거나 판정이 안 되면 null이고, 뷰어는 time_sec을 쓴다.

Re-run this whenever lab6 produces a new results/summary.json:
  python3 sync_lab6_events.py [경로/summary.json]
"""
import json
import re
import sys
from pathlib import Path

import cv2

BASE = Path(__file__).parent
# 여러 결과 폴더를 인자로 넘기면 합쳐서 읽는다(해상도별로 따로 돌릴 때 필요).
#
# 기본값에서 타일 추론 결과(results_tiles_*)는 일부러 뺐다. 카드떨굼 영상을
# 타일 분할 + "small object" 프롬프트로 돌려봤지만, 상위 점수가 전부 바닥
# 얼룩이나 배수구 뚜껑 같은 고정물이었고(옥상 0.82 = 배수구 뚜껑) 정작 카드는
# 0.5 언저리에 머물렀다. 그대로 합치면 임계치를 조금만 낮춰도 엉뚱한 시각에
# 알림이 뜬다. 필요하면 경로를 직접 넘겨서 확인할 것.
DEFAULT_SUMMARIES = [
    Path("/home/kevin/naver/lab6/results_view_0907/summary.json"),
]
OUT_PATH = BASE / "lab6_events.json"

LABEL_RE = re.compile(r"^(?P<name>.+)\((?P<conf>[0-9.]+)\)$")

VIDEO_DIR = BASE / "data" / "origin"
LAND_REF_AFTER = 6.0   # 기준 모습은 처음 보인 뒤 이만큼 지난 프레임에서 뜬다
LAND_STEP = 0.1        # 거꾸로 훑는 간격(초)
LAND_MATCH = 0.9       # 이 이상 닮으면 "이미 놓여 있음"
LAND_PAD = 12          # 매칭 시 허용하는 흔들림(px)


def find_landed_sec(video, time_sec, bbox, cleared_sec):
    """물체가 bbox 자리에 실제로 놓인 첫 시각. 판정 불가면 None."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / video))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)

    def gray_at(t):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            return None
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    ref_t = time_sec + LAND_REF_AFTER
    if cleared_sec is not None:
        ref_t = min(ref_t, cleared_sec - 1.0)
    if ref_t <= time_sec:
        return None
    g = gray_at(ref_t)
    if g is None:
        return None
    ref = g[y1:y2, x1:x2]

    landed = None
    t = ref_t
    while t >= max(0.0, time_sec - 1.0):
        g = gray_at(t)
        if g is None:
            break
        win = g[max(0, y1 - LAND_PAD):min(h, y2 + LAND_PAD),
                max(0, x1 - LAND_PAD):min(w, x2 + LAND_PAD)]
        if cv2.matchTemplate(win, ref, cv2.TM_CCOEFF_NORMED).max() < LAND_MATCH:
            break
        landed = t
        t -= LAND_STEP
    cap.release()
    return round(landed, 2) if landed is not None else None


def main():
    paths = [Path(a) for a in sys.argv[1:]] or DEFAULT_SUMMARIES
    found = [p for p in paths if p.exists()]
    if not found:
        raise SystemExit("summary.json 을 하나도 찾지 못했습니다: "
                         + ", ".join(str(p) for p in paths))

    raw = []
    for p in found:
        raw.extend(json.loads(p.read_text(encoding="utf-8")))

    cleared = {}
    for e in raw:
        if e["status"] == "CLEANED_UP":
            k = (e["video"], e["event_id"])
            cleared[k] = min(cleared.get(k, e["time_sec"]), e["time_sec"])

    events = []
    for e in raw:
        m = LABEL_RE.match(e["label"])
        if not m:
            continue
        events.append({
            "video": e["video"],
            "event_id": e["event_id"],
            "time_sec": e["time_sec"],
            "landed_sec": (find_landed_sec(e["video"], e["time_sec"], e["bbox"],
                                           cleared.get((e["video"], e["event_id"])))
                           if e["status"] == "DUMPED" else None),
            "label": m.group("name"),
            "confidence": round(float(m.group("conf")), 2),
            "bbox": e["bbox"],
            "status": e["status"],
        })

    OUT_PATH.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(found)}개 결과 폴더에서 {len(events)}건 → {OUT_PATH}")
    for p in found:
        print(f"  · {p}")
    for e in sorted(events, key=lambda x: -x["confidence"]):
        mark = "통과" if e["confidence"] >= 0.9 else "  - "
        print(f"  [{mark}] {e['video']} @ {e['time_sec']}s"
              f"{' (놓인 시각 ' + str(e['landed_sec']) + 's)' if e['landed_sec'] is not None else ''} "
              f"{e['label']}({e['confidence']}) {e['status']}")


if __name__ == "__main__":
    main()
