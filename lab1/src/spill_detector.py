"""
SAM 3 기반 액체 유출(spill) 감지 파이프라인

설계 원칙
---------
1. SAM 3 단독으로는 액체를 신뢰성 있게 못 잡는다. 액체는 고유 텍스처가 없고
   배경을 반사/왜곡해서 보이므로, 그림자·광택 반사·검은 매트가 전부 오탐이 된다.
   -> 하드 네거티브 프롬프트를 같이 던져서 상쇄시킨다.
2. 벽/천장/집기에서 나오는 오탐은 바닥 ROI 마스크로 통째로 제거한다.
3. 유출은 "나타나서 머문다". 그림자는 움직이고 사람은 지나간다.
   -> 시간적 지속성(persistence) 확인이 오탐 억제의 가장 큰 레버.

사용
----
    python spill_detector.py --source rtsp://... --floor-once
    python spill_detector.py --source sample.mp4 --save-vis out.mp4
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import cv2
import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------

@dataclass
class SpillConfig:
    # --- 프롬프트 ---------------------------------------------------------
    # SAM 3는 짧은 명사구에 최적화되어 있다. 문장형으로 쓰면 성능이 떨어진다.
    positive_prompts: list[str] = field(default_factory=lambda: [
        "puddle of liquid on the floor",
        "spilled water on the floor",
        "wet patch on the floor",
    ])
    # 하드 네거티브. 여기 걸리는 영역은 포지티브에서 뺀다.
    # 현장 오탐 로그를 보면서 이 리스트를 늘려가는 게 튜닝의 90%다.
    negative_prompts: list[str] = field(default_factory=lambda: [
        "shadow on the floor",
        "floor mat",
        "carpet",
        "reflection of light on the floor",
        "person",
        "dark tile",
    ])
    floor_prompt: str = "floor"

    # --- 임계값 -----------------------------------------------------------
    pos_score_thr: float = 0.35      # 포지티브 detection 신뢰도 하한
    neg_score_thr: float = 0.30      # 네거티브는 조금 더 관대하게(적극 억제)
    floor_score_thr: float = 0.40
    neg_overlap_thr: float = 0.45    # 네거티브와 이만큼 겹치면 폐기
    floor_inside_thr: float = 0.70   # 마스크의 70% 이상이 바닥 안에 있어야 함
    min_area_px: int = 2_500         # 최소 면적. 카메라 화각에 맞춰 반드시 조정

    # --- 시간적 확인 ------------------------------------------------------
    sample_interval_s: float = 2.0   # 추론 주기. 유출은 급하지 않다
    persist_seconds: float = 30.0    # 이 시간 이상 유지돼야 알림
    track_iou_thr: float = 0.30      # 프레임 간 동일 객체 판정 IoU
    max_missed: int = 2              # 연속 미검출 허용 횟수
    area_stability_tol: float = 0.40 # 면적 변동률 허용치(그림자 이동 배제)

    device: str = "cuda"


# ----------------------------------------------------------------------------
# 유틸
# ----------------------------------------------------------------------------

def _to_numpy_masks(masks) -> np.ndarray:
    """SAM 3 출력 마스크를 (N, H, W) bool ndarray로 정규화."""
    if masks is None:
        return np.zeros((0, 1, 1), dtype=bool)
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().float().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 4:          # (N, 1, H, W)
        masks = masks[:, 0]
    elif masks.ndim == 2:        # (H, W)
        masks = masks[None]
    return masks > 0.5


def _to_numpy_scores(scores) -> np.ndarray:
    if scores is None:
        return np.zeros((0,), dtype=np.float32)
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    return np.asarray(scores).reshape(-1)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return float(inter) / float(np.logical_or(a, b).sum())


def contained_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """a 중 b 안에 들어있는 비율."""
    area = a.sum()
    return float(np.logical_and(a, b).sum()) / float(area) if area else 0.0


# ----------------------------------------------------------------------------
# 시간적 지속성 트래커
# ----------------------------------------------------------------------------

@dataclass
class SpillTrack:
    track_id: int
    mask: np.ndarray
    first_seen: float
    last_seen: float
    area_history: list[int] = field(default_factory=list)
    missed: int = 0
    alerted: bool = False

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen

    def is_stable(self, tol: float) -> bool:
        """면적이 안정화됐는지. 그림자처럼 계속 변하는 건 거른다."""
        if len(self.area_history) < 3:
            return False
        recent = self.area_history[-3:]
        med = float(np.median(recent))
        if med <= 0:
            return False
        return max(abs(a - med) / med for a in recent) <= tol


class PersistenceTracker:
    """IoU 매칭으로 프레임 간 후보를 이어붙이고, 오래 머문 것만 승격시킨다."""

    def __init__(self, cfg: SpillConfig):
        self.cfg = cfg
        self.tracks: list[SpillTrack] = []
        self._next_id = 0

    def update(self, masks: list[np.ndarray], now: float) -> list[SpillTrack]:
        matched_track_idx: set[int] = set()

        for m in masks:
            best_i, best_iou = -1, 0.0
            for i, tr in enumerate(self.tracks):
                if i in matched_track_idx:
                    continue
                iou = mask_iou(m, tr.mask)
                if iou > best_iou:
                    best_i, best_iou = i, iou

            if best_iou >= self.cfg.track_iou_thr:
                tr = self.tracks[best_i]
                tr.mask = np.logical_or(tr.mask, m)  # 유출은 번지므로 누적
                tr.last_seen = now
                tr.missed = 0
                tr.area_history.append(int(m.sum()))
                matched_track_idx.add(best_i)
            else:
                self.tracks.append(SpillTrack(
                    track_id=self._next_id, mask=m,
                    first_seen=now, last_seen=now,
                    area_history=[int(m.sum())],
                ))
                self._next_id += 1

        # 미검출 처리
        survivors = []
        for i, tr in enumerate(self.tracks):
            if i not in matched_track_idx and tr.last_seen != now:
                tr.missed += 1
                if tr.missed > self.cfg.max_missed:
                    continue
            survivors.append(tr)
        self.tracks = survivors

        # 승격 조건: 충분히 오래 + 면적 안정 + 아직 미알림
        confirmed = [
            tr for tr in self.tracks
            if not tr.alerted
            and tr.age >= self.cfg.persist_seconds
            and tr.is_stable(self.cfg.area_stability_tol)
        ]
        for tr in confirmed:
            tr.alerted = True
        return confirmed


# ----------------------------------------------------------------------------
# 감지기 본체
# ----------------------------------------------------------------------------

class SpillDetector:
    def __init__(self, cfg: SpillConfig | None = None):
        self.cfg = cfg or SpillConfig()
        model = build_sam3_image_model()
        model = model.to(self.cfg.device).eval()
        self.processor = Sam3Processor(model)
        self.tracker = PersistenceTracker(self.cfg)
        self.floor_mask: np.ndarray | None = None

    # -- 내부: 하나의 state에 여러 프롬프트를 던진다(인코더는 1회만 실행) ----
    def _query(self, state, prompts: Iterable[str], score_thr: float
               ) -> list[tuple[np.ndarray, float]]:
        out: list[tuple[np.ndarray, float]] = []
        for p in prompts:
            res = self.processor.set_text_prompt(state=state, prompt=p)
            masks = _to_numpy_masks(res.get("masks"))
            scores = _to_numpy_scores(res.get("scores"))
            for m, s in zip(masks, scores):
                if s >= score_thr:
                    out.append((m, float(s)))
        return out

    # -- Stage 0: 바닥 ROI. 카메라 설치 시 1회만 -----------------------------
    def calibrate_floor(self, frame: np.ndarray) -> np.ndarray:
        state = self.processor.set_image(Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        hits = self._query(state, [self.cfg.floor_prompt], self.cfg.floor_score_thr)
        if not hits:
            # 폴백: 화면 하단 60%를 바닥으로 간주
            h, w = frame.shape[:2]
            fm = np.zeros((h, w), dtype=bool)
            fm[int(h * 0.4):, :] = True
        else:
            fm = np.zeros_like(hits[0][0], dtype=bool)
            for m, _ in hits:
                fm |= m
            # 경계 노이즈 정리
            fm = cv2.morphologyEx(fm.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((15, 15), np.uint8)).astype(bool)
        self.floor_mask = fm
        return fm

    # -- Stage 1~2: 프레임 단위 후보 추출 ------------------------------------
    @torch.inference_mode()
    def detect_frame(self, frame: np.ndarray) -> list[np.ndarray]:
        if self.floor_mask is None:
            self.calibrate_floor(frame)

        state = self.processor.set_image(Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

        positives = self._query(state, self.cfg.positive_prompts,
                                self.cfg.pos_score_thr)
        if not positives:
            return []

        negatives = [m for m, _ in self._query(
            state, self.cfg.negative_prompts, self.cfg.neg_score_thr)]

        kept: list[np.ndarray] = []
        for m, _score in positives:
            if m.sum() < self.cfg.min_area_px:
                continue
            if contained_ratio(m, self.floor_mask) < self.cfg.floor_inside_thr:
                continue
            if any(contained_ratio(m, n) >= self.cfg.neg_overlap_thr
                   for n in negatives):
                continue
            kept.append(m & self.floor_mask)

        return _merge_overlapping(kept, iou_thr=0.5)

    # -- Stage 3: 스트림 처리 ------------------------------------------------
    def run_stream(self, source: str | int,
                   on_alert: Callable[[SpillTrack, np.ndarray], None] | None = None,
                   save_vis: str | None = None) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"영상 소스를 열 수 없습니다: {source}")

        writer = None
        last_infer = 0.0
        current: list[np.ndarray] = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                now = time.time()
                if now - last_infer >= self.cfg.sample_interval_s:
                    last_infer = now
                    current = self.detect_frame(frame)
                    for tr in self.tracker.update(current, now):
                        msg = (f"[ALERT] 유출 감지 id={tr.track_id} "
                               f"면적={int(tr.mask.sum())}px "
                               f"지속={tr.age:.0f}s")
                        print(msg, flush=True)
                        if on_alert:
                            on_alert(tr, frame)

                vis = self._draw(frame, current)
                if save_vis:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(
                            save_vis, cv2.VideoWriter_fourcc(*"mp4v"),
                            cap.get(cv2.CAP_PROP_FPS) or 15.0, (w, h))
                    writer.write(vis)
                else:
                    cv2.imshow("spill", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

    def _draw(self, frame: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
        vis = frame.copy()
        if self.floor_mask is not None:
            edge = cv2.Canny(self.floor_mask.astype(np.uint8) * 255, 50, 150)
            vis[edge > 0] = (120, 120, 120)
        for m in masks:
            overlay = vis.copy()
            overlay[m] = (0, 165, 255)
            vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)
            ys, xs = np.where(m)
            if len(xs):
                cv2.rectangle(vis, (xs.min(), ys.min()), (xs.max(), ys.max()),
                              (0, 165, 255), 2)
        for tr in self.tracker.tracks:
            if tr.alerted:
                ys, xs = np.where(tr.mask)
                if len(xs):
                    cv2.putText(vis, f"SPILL #{tr.track_id} {tr.age:.0f}s",
                                (int(xs.min()), max(20, int(ys.min()) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return vis


def _merge_overlapping(masks: list[np.ndarray], iou_thr: float) -> list[np.ndarray]:
    """서로 다른 포지티브 프롬프트가 같은 웅덩이를 잡은 경우 병합."""
    merged: list[np.ndarray] = []
    for m in sorted(masks, key=lambda x: -x.sum()):
        for i, mm in enumerate(merged):
            if mask_iou(m, mm) >= iou_thr:
                merged[i] = np.logical_or(mm, m)
                break
        else:
            merged.append(m)
    return merged


# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="영상 파일 경로 또는 RTSP URL")
    ap.add_argument("--save-vis", default=None, help="시각화 결과 mp4 저장 경로")
    ap.add_argument("--min-area", type=int, default=2500)
    ap.add_argument("--persist", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    cfg = SpillConfig(
        min_area_px=args.min_area,
        persist_seconds=args.persist,
        sample_interval_s=args.interval,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    SpillDetector(cfg).run_stream(args.source, save_vis=args.save_vis)


if __name__ == "__main__":
    main()
