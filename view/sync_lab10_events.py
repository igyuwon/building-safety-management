#!/usr/bin/env python3
"""lab10(폭력 감지) 결과를 view로 가져온다.

lab10/detect_violence.py는 영상마다 results/<영상>_events.json을 쓴다
(kind="violence", status="VIOLENCE"). 이 스크립트는 그것들을 합쳐
view/lab10_events.json으로 옮기고, detections.js가 lab6·manual 이벤트와
함께 읽는다.

시각은 그대로 넘긴다. lab10은 OpenCV 프레임 인덱스 / fps 기준이라
lab6과 같은 타임라인이다(sync_lab6_events.py의 타임라인 설명 참고).
  time_sec      첫 타격 시각. 알림과 박스가 켜지는 시점
  resolved_sec  두 사람이 떨어진 시각. 이 뒤로는 박스를 지운다

lab10에서 영상을 새로 돌렸으면 다시 실행한다:
  python3 sync_lab10_events.py [결과폴더]
"""
import json
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).parent
DEFAULT_RESULTS = Path("/home/kevin/naver/lab10/results")
OUT_PATH = BASE / "lab10_events.json"


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
    events = []
    for path in sorted(results.glob("*_events.json")):
        for e in json.loads(path.read_text(encoding="utf-8")):
            e["video"] = unicodedata.normalize("NFC", e["video"])
            events.append(e)
    events.sort(key=lambda e: (e["video"], e["time_sec"]))
    OUT_PATH.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(events)}건 → {OUT_PATH}")
    for e in events:
        print(f"  {e['video']}  {e['time_sec']:.2f}s ~ {e['resolved_sec']:.2f}s  "
              f"{e['label']}({e['confidence']})  타격 {e.get('strikes', '-')}회")


if __name__ == "__main__":
    main()
