"""폭력 영상 + 비폭력 영상 묶음에 detect_violence.py를 돌려 오탐/미탐을 확인한다 (GPU 3장 병렬)."""
import os, subprocess, sys, unicodedata as u
from concurrent.futures import ThreadPoolExecutor

DATA = "/home/kevin/naver/view/data"
VIDEOS = [  # (폴더, 파일, 폭력 포함 여부)
    ("origin", "2층우측복도.mp4", True),
    ("origin", "1층로비.mp4", False),
    ("origin", "2층계단.mp4", False),
    ("origin", "1층우편함.mp4", False),
    ("origin_0907", "2층긴복도_박스떨굼.mp4", False),
    ("origin_0907", "2층우측긴복도_카드떨굼.mp4", False),
]
OUT = "results_eval"
extra = sys.argv[1:]


def find(folder, name):
    base = f"{DATA}/{folder}"
    return next(f"{base}/{f}" for f in os.listdir(base) if u.normalize("NFC", f) == name)


def run(i_item):
    i, (folder, name, violent) = i_item
    r = subprocess.run([sys.executable, "detect_violence.py", find(folder, name), "--no-video",
                        "--device", str(i % 3), "--out", OUT, *extra],
                       capture_output=True, text=True)
    return violent, r.stdout.strip() or r.stderr[-2000:]


with ThreadPoolExecutor(3) as ex:
    for violent, out in ex.map(run, enumerate(VIDEOS)):
        print(f"[{'폭력' if violent else '정상'}] {out}\n")
