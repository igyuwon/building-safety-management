#!/usr/bin/env python3
"""data/origin/*.mp4 를 훑어 videos.json 매니페스트를 만든다.

파일명 규칙:
  <촬영장소>.mp4            정상 영상
  <촬영장소>_<현상>.mp4      문제가 발생한 영상 (예: 2층긴복도_박스떨굼.mp4)

해상도는 SAM3 bbox 좌표(원본 픽셀 기준)를 화면 크기에 맞춰 환산할 때 필요하고,
VFR 여부는 lab6의 타임스탬프가 신뢰 가능한지 판단하는 데 쓴다.

  python3 build_manifest.py
"""
import json
import subprocess
from pathlib import Path

BASE = Path(__file__).parent
ORIGIN_DIR = BASE / "data" / "origin"
OUT_PATH = BASE / "videos.json"


def probe(path: Path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    width, height, rate, nb_frames, duration = out
    num, den = rate.split("/")
    fps = int(num) / int(den)
    duration = float(duration)
    # 컨테이너 길이와 (프레임수 / 선언fps)가 어긋나면 가변 프레임레이트다.
    # 이 경우 lab6의 t_sec = frame_idx / fps 가 실제 재생 시각과 벌어지므로
    # 탐지 시각을 PTS 기준으로 뽑아야 한다.
    cfr_duration = int(nb_frames) / fps
    return {
        "width": int(width),
        "height": int(height),
        "fps": round(fps, 3),
        "duration": round(duration, 3),
        "vfr": abs(cfr_duration - duration) > 0.5,
    }


def main():
    videos = []
    for path in sorted(ORIGIN_DIR.glob("*.mp4")):
        stem = path.stem
        location, _, issue = stem.partition("_")
        videos.append({
            "file": path.name,
            "location": location,
            "issue": issue or None,  # "박스떨굼" 등. 정상 영상이면 None
            **probe(path),
        })

    OUT_PATH.write_text(json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8")
    issues = [v for v in videos if v["issue"]]
    vfr = [v for v in videos if v["vfr"]]
    print(f"{len(videos)}개 영상 → {OUT_PATH}")
    print(f"  문제 영상 {len(issues)}개: " + ", ".join(f"{v['location']}({v['issue']})" for v in issues))
    print(f"  VFR {len(vfr)}개: " + ", ".join(v["location"] for v in vfr))


if __name__ == "__main__":
    main()
