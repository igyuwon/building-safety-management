#!/usr/bin/env python3
"""Extract the reference frame each video is labeled on and register it for label_tool.html.

For every video, writes frames/<name>_ref.jpg and adds an entry to frames/index.json.
label_tool.html fills its frame dropdown (and the video/time fields saved with the
labels) from that index, so a new video shows up in the tool as soon as this has run.

Usage:
    python3 prepare_frames.py data/new/*.mp4                    # frame at 10s for each
    python3 prepare_frames.py data/new/*.mp4 --at IMG_3279=22   # per-video override
    python3 prepare_frames.py data/new/IMG_3279.mp4 --time 30   # move one video's frame

An existing frame is kept (not re-extracted) unless its time changes or --force is given.
"""
import argparse
import json
from pathlib import Path

import cv2

from calibrate_spots import grab_frame

ROOT = Path(__file__).resolve().parent
FRAMES_DIR = ROOT / "frames"
SPOTS_DIR = ROOT / "spots"
INDEX_PATH = FRAMES_DIR / "index.json"


def rel(path: Path) -> str:
    """Path as stored in the index / spots JSON: relative to the project root."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--time", type=float, default=10.0, help="timestamp (s) of the reference frame (default: %(default)s)")
    ap.add_argument("--at", nargs="*", default=[], metavar="NAME=SEC",
                    help="per-video timestamp overrides, e.g. IMG_3279=22")
    ap.add_argument("--force", action="store_true", help="re-extract even if the frame already exists")
    args = ap.parse_args()

    overrides = {}
    for item in args.at:
        name, _, sec = item.partition("=")
        try:
            overrides[name] = float(sec)
        except ValueError:
            ap.error(f"--at expects NAME=SEC, got {item!r}")
    unknown = set(overrides) - {v.stem for v in args.videos}
    if unknown:
        ap.error(f"--at names not among the given videos: {', '.join(sorted(unknown))}")

    FRAMES_DIR.mkdir(exist_ok=True)
    index = json.loads(INDEX_PATH.read_text()) if INDEX_PATH.exists() else {"frames": []}
    entries = {e["name"]: e for e in index["frames"]}

    for video in args.videos:
        name = video.stem
        t = overrides.get(name, args.time)
        frame_path = FRAMES_DIR / f"{name}_ref.jpg"
        prev = entries.get(name)

        keep = frame_path.exists() and not args.force and (prev is None or prev["time_s"] == t)
        if keep:
            img = cv2.imread(str(frame_path))
            if img is None:
                raise SystemExit(f"could not read existing frame {frame_path}")
            action = "kept"
        else:
            img = grab_frame(video, t)
            cv2.imwrite(str(frame_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            action = "extracted"

        entries[name] = {
            "name": name,
            "video": rel(video),
            "frame": rel(frame_path),
            "time_s": t,
            "frame_size": [img.shape[1], img.shape[0]],
        }
        print(f"{name}: {action} {rel(frame_path)} (t={t:g}s, {img.shape[1]}x{img.shape[0]})")

        # 이미 그려둔 폴리곤이 다른 시점의 프레임 기준이면, 새 프레임과 어긋날 수 있다
        spots_path = SPOTS_DIR / f"{name}.json"
        if spots_path.exists():
            labeled_t = json.loads(spots_path.read_text()).get("calibration_time_s")
            if labeled_t != t:
                print(f"  WARNING: {rel(spots_path)} was labeled on the t={labeled_t}s frame, not t={t:g}s — "
                      f"check the polygons against the new frame")

    index["frames"] = sorted(entries.values(), key=lambda e: e["name"])
    INDEX_PATH.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    print(f"-> {rel(INDEX_PATH)} ({len(index['frames'])} videos)")


if __name__ == "__main__":
    main()
