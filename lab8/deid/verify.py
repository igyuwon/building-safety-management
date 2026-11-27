#!/usr/bin/env python3
"""
비식별화 결과 검증: 원본(같은 구간)과 결과 영상에 얼굴 검출기(YuNet, 원본 해상도)를 다시 돌려
검출되는 얼굴 수를 비교. 결과 영상에서는 얼굴이 거의 검출되지 않아야 한다.
검출되는 프레임은 번호와 위치를 출력하고 --dump 디렉터리에 크롭 이미지를 저장하므로 눈으로 확인.

usage:
  python verify.py <original.mp4> <deid.mp4> --start 300 --dur 60 [--step 25] [--score 0.5] [--dump dir]
  (--start/--dur 는 deid.py 에 준 값과 동일하게; 프레임 정렬을 위해 ffmpeg 파이프로 디코딩)
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deid import FaceDetector, FFReader  # noqa: E402


def scan(path, det, step, start, dur, dump=None, tag=""):
    r = FFReader(path, start, dur)
    hits, n, leaks, i = 0, 0, [], 0
    while True:
        fr = r.read()
        if fr is None:
            break
        if i % step == 0:
            b = det(fr)
            hits += len(b)
            n += 1
            if len(b):
                leaks.append((i, b.astype(int).tolist()))
                if dump:
                    for k, (x1, y1, x2, y2) in enumerate(b.astype(int)):
                        crop = fr[max(0, y1 - 60):y2 + 60, max(0, x1 - 60):x2 + 60]
                        cv2.imwrite(os.path.join(dump, f"{tag}_f{i:06d}_{k}.jpg"), crop)
        i += 1
    r.close()
    return hits, n, leaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("deid")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=None)
    ap.add_argument("--step", type=int, default=25, help="N프레임 간격으로 샘플링")
    ap.add_argument("--score", type=float, default=0.5, help="검출 임계값 (낮을수록 엄격한 검증)")
    ap.add_argument("--dump", default=None, help="결과 영상에서 검출된 얼굴 크롭 저장 디렉터리")
    a = ap.parse_args()
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)

    det = FaceDetector(score=a.score)
    ho, no, _ = scan(a.original, det, a.step, a.start, a.dur)
    hd, nd, leaks = scan(a.deid, det, a.step, 0.0, None, a.dump, "deid")
    print(f"original : {ho} faces / {no} sampled frames ({ho/max(no,1):.2f} per frame)")
    print(f"deid     : {hd} faces / {nd} sampled frames ({hd/max(nd,1):.2f} per frame)")
    print(f"reduction: {100*(1-hd/max(ho,1)):.1f}%")
    if leaks:
        print("frames with faces still detected (frame, boxes):")
        for f, b in leaks[:50]:
            print(f"  {f}  t={f/25:.1f}s  {b}")


if __name__ == "__main__":
    main()
