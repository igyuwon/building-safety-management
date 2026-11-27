#!/usr/bin/env python3
"""Run occupancy analysis for every video whose parking spots have been labeled.

For each video, looks for spots/<name>.json (saved by label_tool.html). Labeled videos
are analyzed with analyze_occupancy.py and get results/<name>.json plus an annotated
video (and an H.264 copy that plays in browsers / VS Code); unlabeled ones are listed
and skipped.

Usage:
    python3 run_batch.py                          # all of data/new/*.mp4
    python3 run_batch.py data/new/IMG_3278.mp4    # just these

Defaults are tuned for the dark underground footage in data/new: the large yolo11x
model at 1280px (yolov8n at 640px misses most dark cars there) and camera-motion
compensation (IMG_3279 drifts by up to ~100px over the clip).
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPOTS_DIR = ROOT / "spots"
RESULTS_DIR = ROOT / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path, help="default: data/new/*.mp4")
    ap.add_argument("--zone", default="B5", help="zone name shown in the annotated banner (default: %(default)s)")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-stabilize", action="store_true", help="treat the camera as perfectly fixed")
    ap.add_argument("--no-annotate", action="store_true", help="skip the annotated videos (faster)")
    ap.add_argument("--no-banner", action="store_true",
                    help="leave the available-count banner out of the annotated videos")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                    help="where the result JSONs and annotated videos go (default: results/)")
    args = ap.parse_args()
    results_dir = args.results_dir.resolve()  # 분석기는 프로젝트 폴더에서 실행되므로 절대경로로 넘긴다

    videos = args.videos or sorted((ROOT / "data" / "new").glob("*.mp4"))
    if not videos:
        raise SystemExit("no videos found")

    done, unlabeled, failed = [], [], []
    for video in videos:
        name = video.stem
        spots_path = SPOTS_DIR / f"{name}.json"
        if not spots_path.exists():
            unlabeled.append(name)
            continue
        n_spots = len(json.loads(spots_path.read_text())["spots"])

        cmd = [sys.executable, str(ROOT / "analyze_occupancy.py"), str(video),
               "--spots", str(spots_path), "--out", str(results_dir / f"{name}.json"),
               "--model", str(args.model), "--imgsz", str(args.imgsz),
               "--zone", args.zone, "--capacity", str(n_spots)]  # 배너 = 라벨링한 칸 중 빈 칸 수
        if not args.no_stabilize:
            cmd.append("--stabilize")
        if args.no_banner:
            cmd.append("--no-banner")
        annotated = results_dir / f"{name}_annotated.mp4"
        if not args.no_annotate:
            cmd += ["--annotate", str(annotated)]

        print(f"\n=== {name} ({n_spots} spots) ===", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(name)
            continue
        done.append(name)

        if not args.no_annotate:
            # OpenCV 가 쓰는 mp4v 코덱은 브라우저/VS Code 에서 재생되지 않아 H.264 사본을 만든다
            if shutil.which("ffmpeg"):
                h264 = annotated.with_name(f"{name}_annotated_h264.mp4")
                conv = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(annotated), "-c:v", "libx264",
                                       "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(h264)])
                print(f"-> {h264}" if conv.returncode == 0 else "   H.264 conversion failed")
            else:
                print("   ffmpeg not found — skipped the H.264 copy")

    print("\n" + "=" * 46)
    if done:
        # occupied/available 은 클립 전체 다수결, at end 는 클립이 끝나는 시점의 빈 칸 수
        print(f"{'video':<14} {'total':>6} {'occupied':>9} {'available':>10} {'available at end':>17}")
        for name in done:
            r = json.loads((results_dir / f"{name}.json").read_text())
            end_available = sum(not s["occupied_at_end"] for s in r["spots"])
            print(f"{name:<14} {r['total_spots']:>6} {r['occupied']:>9} {r['available']:>10} {end_available:>17}")
    if unlabeled:
        print(f"not labeled yet (no spots/<name>.json), skipped: {', '.join(unlabeled)}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
