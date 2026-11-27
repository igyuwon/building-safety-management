#!/usr/bin/env python3
"""
CCTV 영상 비식별화 - 두 가지 결과를 한 번의 검출로 동시 출력

  mosaic : 얼굴/머리 부분만 모자이크
           - YuNet 얼굴 검출(전체 해상도) 박스를 조금 확장해 모자이크
           - 추가로 모든 사람에 대해 실루엣 상단에서 머리 폭을 재어 머리 영역을 모자이크
             (측면/뒷모습/빠르게 걷는 사람은 얼굴 검출이 자주 놓치므로 필수)
  solid  : 사람 형체(실루엣) 전체를 단색으로 채움
           - YOLOv8-seg 인스턴스 세그멘테이션 마스크를 약간 팽창시켜 채움
           - 세그멘테이션이 놓친 사람(실루엣이 얼굴 박스를 못 덮는 경우)만 얼굴 위치에 타원으로 보완

공통:
  - 검출이 잠깐 끊겨도 --hold 프레임 동안 마스크를 유지 (깜빡임 노출 방지)
  - 디코딩은 ffmpeg 파이프 (OpenCV seek 는 프레임이 어긋나 검증이 불가능)
  - 오디오는 기본 제거 (목소리도 개인정보). --keep-audio 로 유지
  - 얼굴 검출(CPU)은 비동기 스레드로 돌려 GPU 검출/인코딩과 겹침

usage:
  python deid.py <video>                              # 전체, outputs/ 에 두 버전
  python deid.py <video> --start 300 --dur 60         # 구간만
  python deid.py <video> --modes solid                # 한 버전만
  python deid.py <video> --debug                      # 검출 결과 시각화 영상 추가
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
SEG_WEIGHTS = os.path.join(MODELS, "yolov8m-seg.pt")
FACE_WEIGHTS = os.path.join(MODELS, "face_detection_yunet_2023mar.onnx")


# ----------------------------------------------------------------------------- 입출력
def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
                                   "-of", "json", path])
    s = json.loads(out)["streams"][0]
    num, den = s["avg_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den), int(s.get("nb_frames", 0))


class FFReader:
    """ffmpeg 디코딩 파이프. -ss 를 -i 앞에 두면 키프레임까지 점프 후 정확한 시각까지 디코딩해 버린다."""

    def __init__(self, path, start=0.0, dur=None):
        self.W, self.H, self.fps, _ = probe(path)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", path]
        if dur:
            cmd += ["-t", f"{dur:.3f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=self.W * self.H * 3 * 4)
        self.n = self.W * self.H * 3

    def read(self):
        buf = self.p.stdout.read(self.n)
        if len(buf) < self.n:
            return None
        return np.frombuffer(buf, np.uint8).reshape(self.H, self.W, 3).copy()

    def close(self):
        self.p.stdout.close()
        self.p.wait()


class FFWriter:
    def __init__(self, path, W, H, fps, audio_src=None, audio_start=0.0, encoder="h264_nvenc"):
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-"]
        if audio_src:
            cmd += ["-ss", f"{audio_start:.3f}", "-i", audio_src, "-map", "0:v", "-map", "1:a?",
                    "-c:a", "copy", "-shortest"]
        if encoder == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "medium", "-rc", "vbr", "-cq", "23", "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "21"]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        if self.p.poll() is not None:
            raise RuntimeError(f"ffmpeg exited with code {self.p.returncode}")
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ----------------------------------------------------------------------------- 검출
class PersonSegmenter:
    """YOLOv8-seg. 사람 박스(N,4), 점수(N,), 인스턴스별 실루엣 마스크(N,H,W uint8 0/255) 반환."""

    def __init__(self, weights=SEG_WEIGHTS, imgsz=1920, conf=0.25, device="0"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame):
        H, W = frame.shape[:2]
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=[0], device=self.device,
                               half=True, verbose=False, retina_masks=True)[0]
        empty = np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, H, W), np.uint8)
        if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
            return empty
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = r.boxes.conf.cpu().numpy().astype(np.float32)
        masks = (r.masks.data > 0.5).to("cpu").numpy().astype(np.uint8) * 255
        if masks.shape[1:] != (H, W):
            masks = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) for m in masks])
        return boxes, confs, masks


class FaceDetector:
    """OpenCV YuNet (CPU). scale 배율로 리사이즈해 검출 후 원본 좌표로 복원.
    scale=1.0 이 원본 해상도, 1.5 는 확대(가림판 뒤로 살짝 보이는 아주 작은 얼굴용)."""

    def __init__(self, weights=FACE_WEIGHTS, scale=1.0, score=0.5, nms=0.3):
        self.det = cv2.FaceDetectorYN.create(weights, "", (320, 320), score, nms, 5000)
        self.scale = scale
        self.size = None
        self.lock = threading.Lock()

    def __call__(self, frame):
        H, W = frame.shape[:2]
        s = self.scale
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        small = cv2.resize(frame, (int(W * s), int(H * s)), interpolation=interp) if s != 1 else frame
        with self.lock:   # FaceDetectorYN 은 스레드 안전하지 않음
            if self.size != small.shape[:2]:
                self.size = small.shape[:2]
                self.det.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return np.zeros((0, 5), np.float32)
        b = faces[:, :4].astype(np.float32) / s
        b[:, 2] += b[:, 0]
        b[:, 3] += b[:, 1]
        return np.concatenate([b, faces[:, -1:].astype(np.float32)], axis=1)   # x1,y1,x2,y2,score


# ----------------------------------------------------------------------------- 영역 계산
def dilate_box(box, scale, W, H, min_pad=4):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = max((x2 - x1) * scale / 2, (x2 - x1) / 2 + min_pad)
    hh = max((y2 - y1) * scale / 2, (y2 - y1) / 2 + min_pad)
    return np.array([max(0, cx - hw), max(0, cy - hh), min(W, cx + hw), min(H, cy + hh)], np.float32)


def head_from_person(box):
    """사람 박스 -> 머리 영역 (얼굴이 검출되지 않은 사람용 폴백).
    박스가 정사각형에 가까우면(머리만 보임) 전체, 길쭉하면 상단 일부. 높이는 폭의 0.8배를 넘지 않음."""
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    ratio = h / w
    if ratio <= 1.3:
        return np.array(box, np.float32)
    frac = float(np.clip(1.15 - 0.4 * ratio, 0.30, 1.0))
    hh = min(h * frac, 0.8 * w)
    return np.array([x1, y1, x2, y1 + hh], np.float32)


def head_from_mask(box, mask, W, H):
    """사람 박스 + 실루엣 마스크 -> 머리 영역.
    실루엣 맨 위에서 머리 폭(w_head)을 재고, 머리 높이 ~= 1.4 * w_head 로 잡는다.
    (앉은 뒷모습처럼 박스가 정사각형이어도 머리만 좁게 잡힘). 마스크가 없으면 박스 기반 폴백."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    sub = mask[y1:y2, x1:x2]
    rows = np.where(sub.any(axis=1))[0]
    if len(rows) < 8:
        return head_from_person(box)
    top = rows[0]
    h = rows[-1] - top + 1
    band = sub[top + int(0.05 * h): max(top + int(0.05 * h) + 1, top + int(0.18 * h))]
    widths = [np.ptp(np.where(r)[0]) + 1 for r in band if r.any()]
    if not widths:
        return head_from_person(box)
    w_head = float(np.median(widths))
    hh = float(np.clip(1.4 * w_head, 0.15 * h, h))
    cols = np.where(band.any(axis=0))[0]        # 폭은 머리 행에서만 (어깨 행 포함 금지)
    pad = 0.3 * w_head
    return np.array([x1 + max(0, cols[0] - pad), y1 + top, x1 + cols[-1] + 1 + pad, y1 + top + hh], np.float32)


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(box, boxes):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in boxes)


class FaceTracker:
    """얼굴 후보 -> 신뢰할 수 있는 얼굴 트랙.
    새 트랙 생성(엄격): 사람 박스 안 / 점수>=strong / 프레임 가장자리이면서 점수>=edge /
                      두 배율에서 동시에 검출(IoU>=0.3). 상패·화분 같은 정적 오탐은 한 배율에서만 약하게 잡혀 걸러짐.
    기존 트랙 갱신(느슨): 겹치는 후보가 하나라도 있으면 위치를 따라가며 TTL 리셋.
    hold 프레임 동안 검출이 없으면 소멸."""

    def __init__(self, hold, person_hold, W, H, strong=0.7, edge=0.4, edge_px=12):
        self.hold, self.person_hold, self.W, self.H = hold, person_hold, W, H
        self.strong, self.edge, self.edge_px = strong, edge, edge_px
        self.tracks = []    # [box(4,), ttl, orphan]  orphan=사람 박스 없이 생긴 트랙(긴 hold)

    def _is_new_ok(self, c, k, cands, pboxes):
        b, sc = c[:4], c[4]
        if center_in(b, pboxes) or sc >= self.strong:
            return True
        if sc >= self.edge and (b[0] <= self.edge_px or b[2] >= self.W - self.edge_px):
            return True
        return any(kk != k and iou(b, o[:4]) >= 0.3 for kk, arr in cands.items() for o in arr)

    def update(self, cands, pboxes):
        """cands: {scale_idx: (N,5)} 점수 임계값 이상 후보들. pboxes: 인정된 사람 박스."""
        for t in self.tracks:
            t[1] -= 1
        refreshed = [False] * len(self.tracks)
        for k, arr in cands.items():
            for c in arr:
                b = c[:4]
                in_person = center_in(b, pboxes)
                hit = False
                for j, t in enumerate(self.tracks):
                    if iou(b, t[0]) >= 0.3 or center_in(b, [t[0]]):
                        if not refreshed[j]:
                            t[0] = b.copy()
                            refreshed[j] = True
                        t[2] = t[2] and not in_person        # 사람 박스 안에서 갱신되면 사람 트랙으로 전환
                        t[1] = self.hold if t[2] else self.person_hold
                        hit = True
                        break
                if not hit and self._is_new_ok(c, k, cands, pboxes):
                    orphan = not in_person
                    self.tracks.append([b.copy(), self.hold if orphan else self.person_hold, orphan])
                    refreshed.append(True)
        self.tracks = [t for t in self.tracks if t[1] > 0]

    def boxes(self):
        return [t[0] for t in self.tracks]


class PersonGate:
    """사람 박스 인정 (이력 기반).
    conf>=strong 이면 인정. 그보다 약한 박스는 (a) 안에 확실한 얼굴이 있거나 (b) 최근 ttl 프레임 안에
    인정된 박스와 같은 자리(IoU>=0.4)일 때 인정. 뒷모습으로 앉은 사람은 점수가 0.15~0.45 를 오가므로
    한 번 인정되면 약해져도 유지되어 실루엣이 깜빡이지 않는다."""

    def __init__(self, strong, ttl=15, face_score=0.5):
        self.strong, self.ttl, self.face_score = strong, ttl, face_score
        self.recent = []    # [box, ttl]

    def filter(self, boxes, confs, face_cands):
        for r in self.recent:
            r[1] -= 1
        self.recent = [r for r in self.recent if r[1] > 0]
        keep = []
        for j, (b, c) in enumerate(zip(boxes, confs)):
            ok = (c >= self.strong
                  or any(center_in(f, [b]) and f[4] >= self.face_score for f in face_cands)
                  or any(iou(b, r[0]) >= 0.4 for r in self.recent))
            if ok:
                keep.append(j)
        for j in keep:
            b = boxes[j]
            for r in self.recent:
                if iou(b, r[0]) >= 0.4:
                    r[0], r[1] = b.copy(), self.ttl
                    break
            else:
                self.recent.append([b.copy(), self.ttl])
        return keep


class BoxHold:
    """박스 + TTL. 검출이 끊겨도 hold 프레임 동안 유지."""

    def __init__(self, hold):
        self.hold = hold
        self.items = []

    def update(self, boxes):
        for it in self.items:
            it[1] -= 1
        self.items = [it for it in self.items if it[1] > 0]
        for b in boxes:
            self.items.append([np.asarray(b, np.float32).copy(), self.hold])

    def boxes(self):
        return [it[0] for it in self.items]


class MaskHold:
    """픽셀별 TTL 맵. 실루엣 마스크용. mask() 는 uint8 0/255."""

    def __init__(self, shape, hold):
        self.ttl = np.zeros(shape, np.uint8)
        self.hold = hold

    def update(self, mask):
        self.ttl = np.where(mask > 0, np.uint8(self.hold), np.maximum(self.ttl, 1) - 1)

    def mask(self):
        return (self.ttl > 0).astype(np.uint8) * 255


# ----------------------------------------------------------------------------- 마스킹
def apply_mosaic(img, box, blocks=4, min_block=12):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 2:
        return
    block = max(min_block, min(w, h) // blocks)
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_solid_box(img, box, color):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if x2 - x1 < 1 or y2 - y1 < 1:
        return
    img[y1:y2, x1:x2] = color


def apply_solid_mask(img, mask, color):
    img[mask] = color


# ----------------------------------------------------------------------------- 메인
def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--modes", default="mosaic,solid", help="mosaic,solid 중 쉼표 구분")
    ap.add_argument("--start", type=float, default=0.0, help="시작 초")
    ap.add_argument("--dur", type=float, default=None, help="처리 길이(초). 없으면 끝까지")
    ap.add_argument("--hold", type=int, default=30, help="사람 박스 없이 잡힌 얼굴(가림판 뒤 등) 유지 프레임 수 (15fps 기준 2초)")
    ap.add_argument("--person-hold", type=int, default=8, help="사람 박스에서 나온 얼굴/머리 영역 유지 프레임 수 (잔상 방지)")
    ap.add_argument("--sil-hold", type=int, default=8, help="실루엣 유지 프레임 수 (짧게: 움직이는 사람 잔상 방지)")
    ap.add_argument("--face-dilate", type=float, default=1.6, help="얼굴 박스 확장 배율 (머리카락/귀 포함)")
    ap.add_argument("--head-dilate", type=float, default=1.10, help="폴백 머리 영역 확장 배율")
    ap.add_argument("--mask-grow", type=int, default=24, help="실루엣 마스크 팽창 픽셀 (경계 노출 방지)")
    ap.add_argument("--solid-color", default="154,166,38", help="단색 채우기 BGR (기본: 청록 #26A69A)")
    ap.add_argument("--face-cover", type=float, default=0.5,
                    help="solid: 얼굴 박스가 실루엣에 이 비율 이상 덮여 있으면 추가로 칠하지 않음")
    ap.add_argument("--imgsz", type=int, default=1920, help="YOLO-seg 입력 크기")
    ap.add_argument("--person-conf", type=float, default=0.25, help="이 점수 이상이면 바로 사람으로 인정")
    ap.add_argument("--person-conf-weak", type=float, default=0.12,
                    help="이 점수 이상의 약한 박스는 안에 점수>=--face-strong-weak 얼굴이 있거나, 최근 인정된 사람과 같은 자리일 때 인정")
    ap.add_argument("--face-strong-weak", type=float, default=0.5)
    ap.add_argument("--person-ttl", type=int, default=15, help="약한 박스를 이어서 인정해 주는 이력 프레임 수")
    ap.add_argument("--face-strong", type=float, default=0.7, help="사람 박스 밖이어도 단독으로 얼굴로 인정하는 점수")
    ap.add_argument("--face-score", type=float, default=0.3)
    ap.add_argument("--face-scales", default="1.0,1.5",
                    help="얼굴 검출 입력 배율 목록. 1.0=원본 해상도. 1.5 는 아주 작은 얼굴 보강 (2배 주기로 실행)")
    ap.add_argument("--face-every", type=int, default=3, help="얼굴 검출을 N프레임마다 (hold 가 빈틈을 메움)")
    ap.add_argument("--face-workers", type=int, default=3, help="얼굴 검출 스레드 수")
    ap.add_argument("--device", default="0")
    ap.add_argument("--encoder", default="h264_nvenc", choices=["h264_nvenc", "libx264"])
    ap.add_argument("--keep-audio", action="store_true", help="오디오 유지 (기본: 제거)")
    ap.add_argument("--debug", action="store_true", help="검출 결과 시각화 영상 추가 출력")
    ap.add_argument("--no-cache", action="store_true", help="박스 jsonl 저장 안 함")
    return ap.parse_args()


def detect_worker(reader, n_frames, seg, faces, face_every, face_pool, q):
    """디코딩 + GPU 세그멘테이션 + 얼굴 검출(비동기) 스레드.
    faces: 배율별 FaceDetector 목록. 첫 번째(원본 배율)는 face_every 프레임마다, 나머지(확대)는 그 2배 주기로
    제출하고, 배율별 최신 완료 결과를 합쳐 사용한다 (1~2프레임 지연은 hold 가 흡수)."""
    latest = {k: np.zeros((0, 5), np.float32) for k in range(len(faces))}
    pending = []                                    # [(scale_idx, future)]
    i = 0

    def collect(block=False):
        while pending and (block or pending[0][1].done()):
            k, f = pending.pop(0)
            latest[k] = f.result()

    while n_frames is None or i < n_frames:
        frame = reader.read()
        if frame is None:
            break
        for k, det in enumerate(faces):
            if i % (face_every * (1 if k == 0 else 2)) == 0:
                pending.append((k, face_pool.submit(det, frame)))
        collect(block=(i == 0 or len(pending) >= 2 * len(faces)))   # 첫 프레임/과부하 시 동기 대기
        pboxes, pconf, pmasks = seg(frame)
        q.put((i, frame, pboxes, pconf, pmasks, dict(latest)))
        i += 1
    collect(block=True)
    q.put(None)


def main():
    a = build_args()
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("mosaic", "solid"):
            sys.exit(f"unknown mode: {m}")
    os.makedirs(a.out_dir, exist_ok=True)
    color = tuple(int(v) for v in a.solid_color.split(","))

    reader = FFReader(a.video, a.start, a.dur)
    W, H, fps = reader.W, reader.H, reader.fps
    _, _, _, total = probe(a.video)
    n_frames = int(round(a.dur * fps)) if a.dur else (total - int(round(a.start * fps)) if total else None)

    stem = os.path.splitext(os.path.basename(a.video))[0]
    tag = f"_{int(a.start)}s_{int(a.dur)}s" if a.dur else ""
    audio = a.video if a.keep_audio else None
    writers = {m: FFWriter(os.path.join(a.out_dir, f"{stem}{tag}_{m}.mp4"), W, H, fps, audio, a.start, a.encoder)
               for m in modes}
    if a.debug:
        writers["debug"] = FFWriter(os.path.join(a.out_dir, f"{stem}{tag}_debug.mp4"), W, H, fps, None, 0, a.encoder)
    cache = None if a.no_cache else open(os.path.join(a.out_dir, f"{stem}{tag}_boxes.jsonl"), "w")

    seg = PersonSegmenter(imgsz=a.imgsz, conf=a.person_conf_weak, device=a.device)
    faces_det = [FaceDetector(scale=float(v), score=a.face_score) for v in a.face_scales.split(",") if v.strip()]
    face_pool = ThreadPoolExecutor(max_workers=a.face_workers)
    face_tr, head_hold = FaceTracker(a.hold, a.person_hold, W, H, strong=a.face_strong), BoxHold(a.person_hold)
    gate = PersonGate(a.person_conf, a.person_ttl, a.face_strong_weak)
    sil_hold = MaskHold((H, W), a.sil_hold)
    gk = max(1, a.mask_grow // 4)
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk * 2 + 1, gk * 2 + 1))

    def grow(mask):   # 1/4 해상도에서 팽창 (풀해상도 대비 30배 빠름)
        if a.mask_grow <= 0:
            return mask
        small = cv2.resize(mask, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(cv2.dilate(small, grow_k), (W, H), interpolation=cv2.INTER_NEAREST)
    solid_img = np.full((H, W, 3), color, np.uint8)

    q = queue.Queue(maxsize=6)
    th = threading.Thread(target=detect_worker, args=(reader, n_frames, seg, faces_det, a.face_every, face_pool, q),
                          daemon=True)
    th.start()

    def render(mode, frame, ctx):
        out = frame.copy()
        if mode == "mosaic":
            for b in ctx["face_boxes"] + ctx["head_boxes"]:
                apply_mosaic(out, b)
        elif mode == "solid":
            cv2.copyTo(solid_img, ctx["solid_mask"], out)
        else:   # debug
            cnts, _ = cv2.findContours(ctx["sil"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (255, 200, 0), 2)
            for b in ctx["pboxes_all"]:          # 회색: 기각된 사람 후보
                cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (128, 128, 128), 1)
            for b in ctx["pboxes"]:
                cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
            for c in ctx["cands"]:               # 자홍 얇은선: 얼굴 후보 (점수 표시)
                cv2.rectangle(out, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), (255, 0, 255), 1)
                cv2.putText(out, f"{c[4]:.2f}", (int(c[0]), int(c[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            for b in ctx["face_boxes"]:          # 빨강: 인정된 얼굴 트랙
                cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
            for b in ctx["head_boxes"]:
                cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 2)
        writers[mode].write(out)

    pool = ThreadPoolExecutor(max_workers=len(writers))
    t0 = time.time()
    i = 0
    while True:
        item = q.get()
        if item is None:
            break
        i, frame, pboxes_all, pconf, pmasks, cands = item

        # 사람 인정: 강한 박스는 그대로, 약한 박스는 확실한 얼굴이 있거나 최근 인정된 자리일 때 (이력)
        allc = np.concatenate(list(cands.values())) if cands else np.zeros((0, 5), np.float32)
        keep = gate.filter(pboxes_all, pconf, allc)
        pboxes = pboxes_all[keep] if keep else np.zeros((0, 4), np.float32)
        pmask = pmasks[keep].max(0) if keep else np.zeros((H, W), np.uint8)

        face_tr.update(cands, pboxes)
        faces = [dilate_box(b, a.face_dilate, W, H) for b in face_tr.boxes()]
        # 모든 사람에 실루엣 기반 머리 영역 적용 (얼굴 검출은 측면/빠른 이동에서 자주 놓침)
        heads = [dilate_box(head_from_mask(p, pmask, W, H), a.head_dilate, W, H) for p in pboxes]
        head_hold.update(heads)
        if "solid" in writers or "debug" in writers:
            sil_hold.update(grow(pmask))
        sil = sil_hold.mask()
        solid_mask = sil
        if "solid" in writers:
            # 실루엣이 이미 덮은 얼굴은 그대로 두고, 세그멘테이션이 놓친 사람(가림판 뒤 등)의 얼굴만
            # 머리 모양에 가까운 타원으로 보완한다 (사각형 안 그림)
            solid_mask = sil.copy()
            for b in faces:
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                roi = sil[max(0, y1):y2, max(0, x1):x2]
                if roi.size and (roi > 0).mean() < a.face_cover:
                    cv2.ellipse(solid_mask, ((x1 + x2) // 2, (y1 + y2) // 2),
                                (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 255, -1)
        ctx = {"face_boxes": faces, "head_boxes": head_hold.boxes(), "solid_mask": solid_mask,
               "sil": sil, "pboxes": pboxes, "cands": allc, "pboxes_all": pboxes_all}

        futs = [pool.submit(render, m, frame, ctx) for m in writers]
        for f in futs:
            f.result()
        if cache:
            cache.write(json.dumps({"frame": i, "person": np.round(pboxes, 1).tolist(),
                                    "face": np.round(np.array(face_tr.boxes()).reshape(-1, 4), 1).tolist(),
                                    "face_cand": np.round(allc, 2).tolist()}) + "\n")

        i += 1
        if i % 500 == 0 or (n_frames and i == n_frames):
            el = time.time() - t0
            eta = f"eta={(n_frames - i) / max(i / el, 1e-6) / 60:.1f} min" if n_frames else ""
            print(f"[{i}/{n_frames or '?'}] {i/el:.1f} fps  persons={len(pboxes)} faces={len(faces)} {eta}",
                  flush=True)

    th.join()
    reader.close()
    pool.shutdown()
    face_pool.shutdown()
    for w in writers.values():
        w.close()
    if cache:
        cache.close()
    print(f"done: {i} frames in {(time.time()-t0)/60:.1f} min -> {a.out_dir}")


if __name__ == "__main__":
    main()
