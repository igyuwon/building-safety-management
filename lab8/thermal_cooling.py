#!/usr/bin/env python3
"""
실제 열화상(LWIR) 영상 -> 사람의 움직임 감지 -> 냉방장치 제어

pesudo_thermal.py 가 다루던 NIR 영상과 달리 heat_video_*.mp4 는 진짜 방사계 열화상이다.
화면 우측 컬러바가 그 프레임의 MIN~MAX 온도 구간에 그대로 대응하므로, 컬러바를 역으로
찾아보면 픽셀 색 -> 실제 온도(°C)를 복원할 수 있다. MIN/MAX 값 자체는 하단 OSD 텍스트에만
있어서 비트맵 폰트 템플릿 매칭으로 읽는다. (검증: 복원한 장면 최저/최고가 OSD MIN/MAX와 일치)

따라서 여기서는 가상 온도가 아니라 측정 온도로 판단한다.
  - 사람  : 체온대(기본 30°C 이상) + 최근에 움직인 이력이 있는 영역
  - 실내온도 : 사람/천장조명/OSD를 제외한 배경 픽셀의 중앙값 온도
  - 냉방   : 실내온도 오차 + 재실 인원으로 가동률을 계산하고, 비재실이 이어지면 setback

usage:
  python thermal_cooling.py heat_video_1.mp4 --mode preview          # 검출 상태 점검용 이미지
  python thermal_cooling.py heat_video_1.mp4 --mode run              # 영상+CSV+그래프
  python thermal_cooling.py heat_video_2.mp4 --mode run --setpoint 25 --start 600 --dur 300
"""
import argparse
import csv
import math
import os
from collections import deque

import cv2
import numpy as np

# ---------------------------------------------------------------- 화면 레이아웃
# 240x320 원본 기준 고정 좌표 (카메라 OSD 위치는 두 영상 모두 동일)
BAR_X = (235, 238)          # 우측 컬러바 (위=고온)
BAR_Y = (49, 273)
OSD_TOP = 36                # 상단 중심온도/e=0.95/배터리
OSD_BOTTOM = 288            # 하단 MAX/MIN/시각
OSD_RIGHT = 232             # 컬러바 포함 우측 여백
CROSSHAIR = (108, 150, 134, 176)   # x0,y0,x1,y1 중앙 십자선
OCR_ROW = (291, 304)
OCR_SLOTS = {"max": [(37, 45), (45, 54), (56, 66)],
             "min": [(122, 132), (131, 142), (142, 153)]}
GLYPH_CANVAS = (11, 9)

# 하단 OSD 비트맵 폰트 템플릿. 육안으로 판독한 프레임에서 잘라낸 글리프들이며
# 같은 숫자라도 h264 압축 잔상 때문에 모양이 조금씩 달라 여러 벌을 함께 둔다.
DIGIT_TEMPLATES = [
    ("0", ".....#......#####....#...#....#...#...##...##..##...##..##...##..##...##...#...#.#..#####.#....#..."),
    ("1", "...##.......##......###....##.##.......##.......##.......##.......##.......##.......##...#...##...#"),
    ("2", ".....#......#####....#...###.##...###......#........#.......#.......#.......#....#..#######..##...."),
    ("2", "..#......#####....#...##...#...##.......#........#.......#.......#.......#.......######..#.#####..#"),
    ("2", ".....###.....####....#....##.......#.......#.......##......#.......##.......##...#...#####........."),
    ("2", "....####.....####....#....##..#....#.......#.......##......#.......##.......#....#..#######..###..."),
    ("2", ".####.....####.........#........#.......#.......##......#.......##.......#.......######............"),
    ("2", "...###......####..#......#........#.......#.......##......#.......##.......#........#####.........."),
    ("2", ".....##.....#####....#...###..#...###......#........#.......#.......#.......#....#..#######.#######"),
    ("2", ".....##.....#####....#...###..#...###......#.......##.......#.......#.......#....#..#######.#######"),
    ("2", ".....##.....#####....#...###..#...###......#.......##......##......##.......#....#..#######.#######"),
    ("3", "..##.....#####....#...##.......#.......##......###........##.......##...#...#....#####......#......"),
    ("3", ".....#......#####....#...##.......#.......##......###........#....#...##...#...#.#..#####.#....#..."),
    ("3", "..##.....#####....#...##.......#.......##......###........#....#...##...#...#....#####......#......"),
    ("3", "###......####.........................##.......##.........#........#....#..#.....####.............."),
    ("3", "..##.....#####....#...##.......#.......##......###........#........##...#...#....#####......#......"),
    ("3", "....###......####........##.......#.......##......###........##.......##...#...#.#..#####.....###.."),
    ("3", "..##.....#####....#...##.......##......##......###........#........##...#...#....#####......#......"),
    ("4", "....##.......##......###.......##.....#.##.......##....#..##...#######..#######......##.......##..."),
    ("4", "......##.......##......###......###.....#.##.......##....#..##...#######..########.....##.#.....##."),
    ("5", "....#####....#####..............##........##........#........##...#...##...#...#.#..#####.....###.."),
    ("5", "######...######...#........#.#......#####....#...#........##...#...##...#...#....#####......#......"),
    ("5", "...######...######...#........#.#......#####....#...#........##...#...##...#...#.#..#####.#....#..."),
    ("6", "...##.....#####....#...#....#.......##.##....######...##...##..##...##...#...#....#####......#....."),
    ("6", "...##.....#####....#...#....#.......##.##....######...##...##...#...##...#...#.....####......#....."),
    ("6", ".....##......####....#...#....#.......##.##....######...##...##...#...##...#...#.#...####.#....#..."),
    ("6", "...##......####....#...#....#.......##.##....######...##...##..##...##...#...#....#####......#....."),
    ("6", ".....##......####....#...#....#.......##.##....######...##...##...#...##...#...#.#..#####.#....#..."),
    ("6", ".....##......####....#...#....#.......##.##....######...##...##..##...##...#...#.#..#####.#....#..."),
    ("7", "..#######..#######......##.......#.......#........#.......##.......#........#....#...#........#...."),
    ("7", "..#######..#######......#........#.......#........#.......##.......#........#....#...#....#..##...."),
    ("7", "..#######..#######......##.......#.......#........#.......##.......#........#....#...#....#..##...."),
    ("8", "....###......####.......................####.....####....#...#...##...##...#...#.#..#####.#....#..."),
    ("8", "....###......####....#...#....#...#.....####.....####....#...#...##...##.......#.#...####.#........"),
    ("9", ".....#......####.....#...#...##...#...##...##..#######.....#..#.......#....#...#.#..####..#...##..."),
]

PANEL_W = 300
MODE_COLOR = {"COOLING": (255, 140, 0), "STANDBY": (120, 190, 120), "OFF": (150, 150, 150)}


# ---------------------------------------------------------------- 온도 복원
class PaletteMapper:
    """컬러바를 LUT으로 삼아 픽셀 색 -> 팔레트 위치(0~1)를 역으로 찾는다.

    매 픽셀마다 224개 LUT과 거리를 재면 너무 느려서, BGR을 채널당 6비트로 양자화한
    64^3 조회 큐브를 한 번만 만들어 두고 이후에는 인덱싱만 한다.
    """

    def __init__(self, frame, bits=6):
        bar = np.median(frame[BAR_Y[0]:BAR_Y[1], BAR_X[0]:BAR_X[1]].astype(np.float32), axis=1)
        self.lut = bar[::-1]                      # index 0 = 가장 차가운 색
        self.bits = bits
        self.cube = self._build_cube()

    def _build_cube(self):
        n = 1 << self.bits
        step = 256 >> self.bits
        grid = (np.arange(n) * step + step // 2).astype(np.float32)
        bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
        pts = np.stack([bb, gg, rr], -1).reshape(-1, 3)
        out = np.empty(len(pts), np.float32)
        for i in range(0, len(pts), 20000):
            d = ((pts[i:i + 20000, None, :] - self.lut[None, :, :]) ** 2).sum(-1)
            out[i:i + 20000] = d.argmin(1) / (len(self.lut) - 1)
        return out.reshape(n, n, n)

    def index(self, frame):
        q = (frame >> (8 - self.bits)).astype(np.int32)
        return self.cube[q[:, :, 0], q[:, :, 1], q[:, :, 2]]


class OsdReader:
    """하단 'MAX:36.3°C  MIN:22.9°C' 를 템플릿 매칭으로 읽는다.

    텍스트가 고온(흰색) 영역 위에 겹치면 글자와 배경이 한 덩어리로 붙어버린다. 그래서
    글리프의 경계상자를 잘라내는 대신, 슬롯 창 안에서 템플릿을 한 픽셀씩 밀어보며 IoU가
    가장 높은 숫자를 고른다(겹침 구간에서도 성공률 93%). 그래도 실패하면 값 범위와 직전
    값 대비 변화량으로 걸러내고 마지막 정상값을 유지한다.
    """

    INK_MIN = 165      # 흰 글자는 세 채널 모두 밝고
    INK_CHROMA = 90    # 채도가 낮다 (배경 팔레트 색은 채도가 높음)

    def __init__(self, min_iou=0.70, max_jump=3.0):
        self.tpl = [(d, np.array([1 if ch == "#" else 0 for ch in s], np.uint8).reshape(GLYPH_CANVAS))
                    for d, s in DIGIT_TEMPLATES]
        self.min_iou = min_iou
        self.max_jump = max_jump
        self.last = None
        self.ok_count = 0
        self.fail_count = 0

    @classmethod
    def _ink(cls, frame):
        band = frame[OCR_ROW[0]:OCR_ROW[1]].astype(np.int16)
        mn = band.min(axis=2)
        chroma = band.max(axis=2) - mn
        return ((mn > cls.INK_MIN) & (chroma < cls.INK_CHROMA)).astype(np.uint8)

    def _digit(self, mask, x0, x1):
        win = mask[:, max(0, x0 - 2):x1 + 2]
        H, W = win.shape
        best, score = None, 0.0
        for d, t in self.tpl:
            th, tw = t.shape
            for dy in range(max(1, H - th + 1)):
                for dx in range(max(1, W - tw + 1)):
                    sub = win[dy:dy + th, dx:dx + tw]
                    if sub.shape != t.shape:
                        continue
                    union = int(np.logical_or(sub, t).sum())
                    if not union:
                        continue
                    iou = int(np.logical_and(sub, t).sum()) / union
                    if iou > score:
                        best, score = d, iou
        return best if score >= self.min_iou else None

    def _field(self, mask, field):
        digits = ""
        for x0, x1 in OCR_SLOTS[field]:
            d = self._digit(mask, x0, x1)
            if d is None:
                return None
            digits += d
        return int(digits[:2]) + int(digits[2]) / 10.0

    def read(self, frame):
        """(tmin, tmax) 반환. 읽기에 실패하면 직전 값을 그대로 돌려준다."""
        mask = self._ink(frame)
        hi, lo = self._field(mask, "max"), self._field(mask, "min")
        good = (hi is not None and lo is not None and 0.5 < hi - lo < 60.0
                and 5.0 < lo < 45.0 and 10.0 < hi < 90.0)
        if good and self.last is not None:
            good = abs(hi - self.last[1]) <= self.max_jump and abs(lo - self.last[0]) <= self.max_jump
        if good:
            self.last = (lo, hi)
            self.ok_count += 1
        else:
            self.fail_count += 1
        return self.last


# ---------------------------------------------------------------- 검출
def static_masks(shape):
    """OSD 텍스트/컬러바처럼 장면이 아닌 영역 (항상 제외)."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    m[:OSD_TOP] = 1
    m[OSD_BOTTOM:] = 1
    m[:, OSD_RIGHT:] = 1
    x0, y0, x1, y1 = CROSSHAIR
    m[y0:y1, x0:x1] = 1
    return m


def graphic_mask(frame):
    """카메라가 그려 넣은 순수 초록/청록 스폿 마커. 팔레트에 없는 색이라 색으로 구분된다."""
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    marker = ((g > 210) & (b < 90) & (r < 90)) | ((g > 200) & (r > 200) & (b < 90))
    return cv2.dilate(marker.astype(np.uint8), np.ones((3, 3), np.uint8))


class MotionPersonDetector:
    """체온대 + '최근에 움직인 이력' 으로 사람을 찾는다.

    천장 조명이나 장비처럼 사람만큼 뜨겁지만 가만히 있는 물체가 많아서 온도만으로는
    구분되지 않는다. 그래서 느리게 갱신되는 배경 모델과의 차이로 움직임을 잡고, 그
    움직임 이력을 픽셀마다 지수 감쇠시켜 둔다(hold_sec). 앉아서 잠시 멈춘 사람은 이력이
    남아 유지되고, 한 번도 움직인 적 없는 고정 발열체는 끝까지 사람으로 세지 않는다.
    """

    def __init__(self, shape, body_temp=30.0, motion_thresh=0.06, bg_sec=20.0,
                 hold_sec=45.0, min_area=300, person_area=4000):
        self.bg = None
        self.evid = np.zeros(shape, np.float32)
        self.body_temp = body_temp
        self.motion_thresh = motion_thresh
        self.bg_sec = bg_sec
        self.hold_sec = hold_sec
        self.min_area = min_area
        self.person_area = person_area
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def update(self, idx, temp, valid, dt):
        # 센서/압축 노이즈가 팔레트 한두 칸씩 흔들려서, 움직임 판정에는 약하게 흐린 맵을 쓴다
        smooth = cv2.GaussianBlur(idx, (3, 3), 0)
        if self.bg is None:
            self.bg = smooth.copy()
        moving = (np.abs(smooth - self.bg) > self.motion_thresh) & valid
        a = 1.0 - math.exp(-dt / max(self.bg_sec, 1e-3))
        self.bg += a * (smooth - self.bg)

        decay = 0.5 ** (dt / max(self.hold_sec, 1e-3))
        self.evid *= decay
        np.maximum(self.evid, moving.astype(np.float32), out=self.evid)

        warm = (temp >= self.body_temp) & valid
        person = (warm & (self.evid > 0.25)).astype(np.uint8)
        person = cv2.morphologyEx(person, cv2.MORPH_OPEN, self.k_open)
        person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, self.k_close)

        n, lab, stats, _ = cv2.connectedComponentsWithStats(person, 8)
        boxes, count = [], 0
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                person[lab == i] = 0
                continue
            # 여러 명이 한 덩어리로 붙으면 면적으로 인원을 나눠 추정한다
            est = max(1, int(round(area / self.person_area)))
            boxes.append((x, y, w, h, est))
            count += est
        activity = float(moving.sum()) / max(int(valid.sum()), 1)
        return person.astype(bool), boxes, count, activity, warm


def room_temperature(temp, valid, warm):
    """사람/발열체를 뺀 배경 픽셀의 중앙값 = 실내(벽/공기) 온도."""
    sel = valid & ~warm
    if sel.sum() < 200:
        sel = valid
    return float(np.median(temp[sel]))


# ---------------------------------------------------------------- 제어
class CoolingController:
    """측정된 실내온도와 재실 인원으로 냉방 가동률을 계산한다.

    영상 속 실내온도는 우리가 바꿀 수 없으므로(이미 녹화된 장면) 이 값은 '이 순간
    냉방기가 이렇게 돌아야 한다'는 제어 출력이다. 비재실이 vacant_sec 이상 이어지면
    목표온도를 setback 만큼 올려 잡아 과냉방을 막는다.
    """

    def __init__(self, setpoint=24.0, band=3.0, deadband=0.4, setback=2.0,
                 vacant_sec=300.0, occ_gain=0.35, capacity=10):
        self.setpoint = setpoint
        self.band = band
        self.deadband = deadband
        self.setback = setback
        self.vacant_sec = vacant_sec
        self.occ_gain = occ_gain
        self.capacity = capacity
        self.vacant_for = 0.0

    def update(self, room_temp, count, dt):
        self.vacant_for = self.vacant_for + dt if count == 0 else 0.0
        occupied = self.vacant_for < self.vacant_sec
        target = self.setpoint if occupied else self.setpoint + self.setback

        error = room_temp - target
        if error > self.deadband:
            power = min(100.0, error / max(self.band, 1e-6) * 100.0)
            # 재실 인원이 많을수록 같은 온도 오차라도 더 세게 (인체 발열 보상)
            power = min(100.0, power * (1.0 + self.occ_gain * min(count, self.capacity) / self.capacity))
            mode = "COOLING"
        else:
            power, mode = 0.0, ("OFF" if occupied else "STANDBY")
        return mode, power, target


# ---------------------------------------------------------------- 렌더
def draw_panel(panel, count, capacity, room_temp, target, mode, power, activity, t_sec, hist, trange):
    panel[:] = (24, 24, 24)
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = MODE_COLOR[mode]
    mm, ss = divmod(int(t_sec), 60)

    cv2.putText(panel, f"{mm:02d}:{ss:02d}", (16, 34), font, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(panel, "재실인원", (16, 84), font, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(panel, f"{count}/{capacity}", (16, 132), font, 1.5, (0, 255, 80), 3, cv2.LINE_AA)

    cv2.putText(panel, "실내온도(측정)", (16, 182), font, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(panel, f"{room_temp:.1f}C", (16, 224), font, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(panel, f"목표 {target:.1f}C", (170, 224), font, 0.6, (170, 170, 170), 2, cv2.LINE_AA)

    cv2.putText(panel, "냉방 출력", (16, 274), font, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    label = mode if power <= 0 else f"{mode} {power:.0f}%"
    cv2.putText(panel, label, (16, 316), font, 1.0, color, 3, cv2.LINE_AA)
    bx, by, bw, bh = 16, 332, PANEL_W - 32, 26
    cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (90, 90, 90), 2)
    if power > 0:
        cv2.rectangle(panel, (bx, by), (bx + int(bw * power / 100.0), by + bh), color, -1)

    cv2.putText(panel, f"활동량 {activity * 100:.1f}%", (16, 388), font, 0.6, (170, 170, 170), 2, cv2.LINE_AA)
    cv2.putText(panel, f"측정범위 {trange[0]:.1f}~{trange[1]:.1f}C", (16, 410), font, 0.5,
                (140, 140, 140), 1, cv2.LINE_AA)

    # 최근 구간 추이 (재실률 / 냉방 출력)
    gx, gy, gw, gh = 16, 420, PANEL_W - 32, 120
    cv2.rectangle(panel, (gx, gy), (gx + gw, gy + gh), (70, 70, 70), 1)
    if len(hist) > 1:
        recent = hist[-gw:]
        for i in range(1, len(recent)):
            x0 = gx + gw - len(recent) + i - 1
            x1 = x0 + 1
            for series, col in ((0, (0, 255, 80)), (1, color)):
                y0 = gy + gh - int(recent[i - 1][series] / 100.0 * gh)
                y1 = gy + gh - int(recent[i][series] / 100.0 * gh)
                cv2.line(panel, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
    cv2.putText(panel, "재실률", (gx + 4, gy + gh + 20), font, 0.45, (0, 255, 80), 1, cv2.LINE_AA)
    cv2.putText(panel, "냉방출력", (gx + 90, gy + gh + 20), font, 0.45, color, 1, cv2.LINE_AA)

    cv2.putText(panel, "LWIR 실측 온도 기반", (16, panel.shape[0] - 18), font, 0.5,
                (0, 200, 255), 1, cv2.LINE_AA)
    return panel


def compose(frame, person, boxes, scale, count, capacity, room_temp, target,
            mode, power, activity, t_sec, hist, trange):
    vis = cv2.resize(frame, (frame.shape[1] * scale, frame.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)
    if person is not None:
        edge = cv2.dilate(person.astype(np.uint8), np.ones((3, 3), np.uint8)) - person.astype(np.uint8)
        edge = cv2.resize(edge, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST)
        vis[edge > 0] = (255, 255, 255)
    for (x, y, w, h, est) in boxes:
        p0, p1 = (x * scale, y * scale), ((x + w) * scale, (y + h) * scale)
        cv2.rectangle(vis, p0, p1, (0, 255, 80), 2)
        if est > 1:
            cv2.putText(vis, f"x{est}", (p0[0] + 4, p0[1] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 80), 2, cv2.LINE_AA)
    panel = np.zeros((vis.shape[0], PANEL_W, 3), np.uint8)
    draw_panel(panel, count, capacity, room_temp, target, mode, power, activity, t_sec, hist, trange)
    return np.hstack([vis, panel])


def save_graph(rows, path, setpoint):
    gw, gh = 1280, 560
    px0, py0, px1, py1 = 70, 40, gw - 70, gh - 55
    font = cv2.FONT_HERSHEY_SIMPLEX
    g = np.full((gh, gw, 3), 255, np.uint8)
    cv2.rectangle(g, (px0, py0), (px1, py1), (150, 150, 150), 1)
    if not rows:
        cv2.imwrite(path, g)
        return
    tmax = max(r[0] for r in rows) or 1.0
    temps = [r[3] for r in rows] + [setpoint]
    t_lo, t_hi = min(temps) - 0.5, max(temps) + 0.5

    for pct in (0, 25, 50, 75, 100):
        y = int(py1 - pct / 100.0 * (py1 - py0))
        cv2.line(g, (px0, y), (px1, y), (228, 228, 228), 1, cv2.LINE_AA)
        cv2.putText(g, f"{pct}%", (16, y + 5), font, 0.45, (70, 70, 70), 1, cv2.LINE_AA)
        tv = t_lo + (t_hi - t_lo) * pct / 100.0
        cv2.putText(g, f"{tv:.1f}C", (px1 + 8, y + 5), font, 0.45, (40, 40, 190), 1, cv2.LINE_AA)
    for i in range(7):
        t = tmax * i / 6
        x = int(px0 + t / tmax * (px1 - px0))
        cv2.line(g, (x, py0), (x, py1), (228, 228, 228), 1, cv2.LINE_AA)
        mm, ss = divmod(int(t), 60)
        cv2.putText(g, f"{mm}:{ss:02d}", (x - 18, py1 + 22), font, 0.45, (70, 70, 70), 1, cv2.LINE_AA)

    def xy(t, v, lo=0.0, hi=100.0):
        x = int(px0 + t / tmax * (px1 - px0))
        y = int(py1 - (v - lo) / max(hi - lo, 1e-6) * (py1 - py0))
        return x, max(py0, min(py1, y))

    series = [([xy(r[0], r[2]) for r in rows], (40, 170, 40), 2),          # 재실률
              ([xy(r[0], r[5]) for r in rows], (255, 140, 0), 2),          # 냉방 출력
              ([xy(r[0], r[3], t_lo, t_hi) for r in rows], (40, 40, 190), 2),   # 실내온도
              ([xy(r[0], setpoint, t_lo, t_hi) for r in rows], (150, 150, 150), 1)]  # 목표
    for pts, col, th in series:
        for i in range(1, len(pts)):
            cv2.line(g, pts[i - 1], pts[i], col, th, cv2.LINE_AA)

    cv2.putText(g, "Occupancy / cooling power (left %) vs room temp (right C)", (px0, 24),
                font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for i, (name, col) in enumerate([("occupancy", (40, 170, 40)), ("cooling power", (255, 140, 0)),
                                     ("room temp", (40, 40, 190)), ("setpoint", (150, 150, 150))]):
        cv2.putText(g, name, (px0 + 200 * i, gh - 16), font, 0.5, col, 2, cv2.LINE_AA)
    cv2.imwrite(path, g)


# ---------------------------------------------------------------- 실행
def build_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["run", "preview"], default="run")
    ap.add_argument("--out", default="./outputs_thermal")
    ap.add_argument("--start", type=float, default=0.0, help="처리 시작 시각(초)")
    ap.add_argument("--dur", type=float, default=0.0, help="처리 길이(초), 0이면 끝까지")
    ap.add_argument("--step", type=int, default=2, help="N프레임마다 1회 처리")
    ap.add_argument("--scale", type=int, default=2, help="출력 확대 배율")
    ap.add_argument("--capacity", type=int, default=10, help="수용 인원 (재실률 계산용)")
    # 검출
    ap.add_argument("--body-temp", type=float, default=30.0, help="사람으로 볼 최저 온도(°C)")
    ap.add_argument("--motion-thresh", type=float, default=0.06, help="움직임 판정 임계 (팔레트 0~1)")
    ap.add_argument("--bg-sec", type=float, default=20.0, help="배경 모델 갱신 시간상수(초)")
    ap.add_argument("--hold-sec", type=float, default=45.0, help="움직임 이력 반감기(초)")
    ap.add_argument("--min-area", type=int, default=300, help="사람으로 인정할 최소 면적(px, 240x320 기준)")
    ap.add_argument("--person-area", type=int, default=4000,
                    help="1인당 대표 면적(px). 덩어리 인원 추정에 사용. 실측 분포상 한 사람 덩어리가 "
                         "3000~6000px 라서 이보다 작게 잡으면 한 명이 2~3명으로 쪼개진다")
    # 온도 복원
    ap.add_argument("--no-ocr", action="store_true", help="OSD 숫자 인식을 끄고 --tmin/--tmax 고정 사용")
    ap.add_argument("--tmin", type=float, default=None, help="OCR 실패 시 사용할 컬러바 하단 온도")
    ap.add_argument("--tmax", type=float, default=None, help="OCR 실패 시 사용할 컬러바 상단 온도")
    ap.add_argument("--ocr-step", type=int, default=25, help="N프레임마다 1회 OSD 재판독")
    # 제어
    ap.add_argument("--setpoint", type=float, default=24.0, help="냉방 목표 온도(°C)")
    ap.add_argument("--band", type=float, default=3.0, help="이 온도차(°C)에서 가동률 100%%")
    ap.add_argument("--deadband", type=float, default=0.4, help="목표 대비 이 범위(°C) 안이면 정지")
    ap.add_argument("--setback", type=float, default=2.0, help="비재실 시 목표온도를 올릴 폭(°C)")
    ap.add_argument("--vacant-sec", type=float, default=300.0, help="이 시간 이상 비재실이면 setback 적용")
    ap.add_argument("--occ-gain", type=float, default=0.35, help="만석 시 가동률 가산 비율")
    ap.add_argument("--temp-tau", type=float, default=30.0, help="실내온도 평활 시간상수(초)")
    ap.add_argument("--count-window", type=float, default=10.0, help="재실 인원 중앙값 평활 구간(초)")
    return ap.parse_args()


def main():
    args = build_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    first = int(args.start * fps)
    last = total if args.dur <= 0 else min(total, first + int(args.dur * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, f0 = cap.read()
    if not ok:
        raise SystemExit("시작 프레임을 읽지 못했습니다.")

    mapper = PaletteMapper(f0)
    reader = OsdReader()
    fixed_range = None
    if args.no_ocr or (args.tmin is not None and args.tmax is not None and args.no_ocr):
        if args.tmin is None or args.tmax is None:
            raise SystemExit("--no-ocr 를 쓰려면 --tmin 과 --tmax 를 함께 지정하세요.")
        fixed_range = (args.tmin, args.tmax)
    elif args.tmin is not None and args.tmax is not None:
        reader.last = (args.tmin, args.tmax)     # OCR이 첫 프레임부터 실패할 때의 초기값

    base_mask = static_masks((H, W))
    detector = MotionPersonDetector((H, W), args.body_temp, args.motion_thresh, args.bg_sec,
                                    args.hold_sec, args.min_area, args.person_area)
    control = CoolingController(args.setpoint, args.band, args.deadband, args.setback,
                                args.vacant_sec, args.occ_gain, args.capacity)

    step = max(1, args.step)
    dt = step / fps
    preview_at = set()
    if args.mode == "preview":
        span = last - first
        preview_at = {first + int(span * k / 6) for k in range(1, 6)}

    writer = None
    if args.mode == "run":
        out_size = (W * args.scale + PANEL_W, H * args.scale)
        writer = cv2.VideoWriter(f"{args.out}/cooling_control.mp4",
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps / step, out_size)

    rows = []          # (t, count, occ_pct, room_temp, target, power, mode, activity)
    hist = []          # 패널 미니 그래프용 (occ_pct, power)
    tiles = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    fi = first
    cached_range = fixed_range
    room_ema = None
    count_buf = deque(maxlen=max(1, int(args.count_window / dt)))
    while fi < last:
        ok, f = cap.read()
        if not ok:
            break
        if (fi - first) % step == 0:
            if fixed_range is None and (fi - first) % max(args.ocr_step, 1) == 0:
                got = reader.read(f)
                if got is not None:
                    cached_range = got
            if cached_range is None:
                fi += 1
                continue                      # 아직 온도 범위를 못 읽음 -> 건너뜀
            lo, hi = cached_range

            idx = mapper.index(f)
            temp = lo + idx * (hi - lo)
            valid = ~(np.maximum(base_mask, graphic_mask(f)).astype(bool))

            person, boxes, count, activity, warm = detector.update(idx, temp, valid, dt)
            raw_room = room_temperature(temp, valid, warm)

            # 프레임 단위 값을 그대로 제어에 넣으면 출력이 덜덜 떨린다. 온도는 시간상수
            # temp_tau 의 지수평활, 인원은 최근 count_window 초의 중앙값으로 안정화한다.
            if room_ema is None:
                room_ema = raw_room
            else:
                w = 1.0 - math.exp(-dt / max(args.temp_tau, 1e-3))
                room_ema += w * (raw_room - room_ema)
            room = room_ema
            count_buf.append(count)
            count = int(np.median(count_buf))

            mode, power, target = control.update(room, count, dt)
            occ_pct = min(count, args.capacity) / args.capacity * 100.0
            t_sec = fi / fps

            rows.append((t_sec, count, occ_pct, room, target, power, mode, activity))
            hist.append((occ_pct, power))
            if writer is not None:
                writer.write(compose(f, person, boxes, args.scale, count, args.capacity,
                                     room, target, mode, power, activity, t_sec, hist, (lo, hi)))
            elif fi in preview_at or (args.mode == "preview" and len(tiles) < 5 and fi + step >= last):
                tiles.append(compose(f, person, boxes, args.scale, count, args.capacity,
                                     room, target, mode, power, activity, t_sec, hist, (lo, hi)))
                print(f"  t={t_sec:7.1f}s  인원={count}  실내={room:.1f}C  범위={lo:.1f}~{hi:.1f}C  "
                      f"활동량={activity * 100:.2f}%  {mode} {power:.0f}%")
        fi += 1
    cap.release()
    if writer is not None:
        writer.release()

    if args.mode == "preview":
        if tiles:
            cv2.imwrite(f"{args.out}/preview.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"-> {args.out}/preview.jpg")
        print(f"OSD 판독 성공 {reader.ok_count} / 실패 {reader.fail_count}")
        return

    csv_path = f"{args.out}/cooling_timeseries.csv"
    with open(csv_path, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["time_sec", "count", "occupancy_pct", "room_temp_c", "target_temp_c",
                    "cooling_power_pct", "mode", "activity_ratio"])
        for t, c, p, room, target, power, mode, act in rows:
            w.writerow([f"{t:.2f}", c, f"{p:.1f}", f"{room:.2f}", f"{target:.2f}",
                        f"{power:.1f}", mode, f"{act:.5f}"])
    save_graph(rows, f"{args.out}/cooling_graph.jpg", args.setpoint)

    if rows:
        counts = [r[1] for r in rows]
        powers = [r[5] for r in rows]
        temps = [r[3] for r in rows]
        vacant = sum(1 for r in rows if r[1] == 0) / len(rows) * 100.0
        # setback 없이 항상 목표온도를 지킬 때와 비교한 절감량
        # 재실 정보를 전혀 안 쓰는 순수 온도 제어(= setback도 인체 발열 보상도 없음) 대비
        base_power = [min(100.0, max(0.0, (r[3] - args.setpoint)) / max(args.band, 1e-6) * 100.0)
                      for r in rows]
        delta = (1 - sum(powers) / max(sum(base_power), 1e-6)) * 100.0
        print(f"평균 인원 {sum(counts) / len(counts):.1f}명 (최대 {max(counts)}명) / 비재실 시간 {vacant:.0f}%")
        print(f"실내온도 {min(temps):.1f}~{max(temps):.1f}°C (평균 {sum(temps) / len(temps):.1f}°C)")
        verdict = f"{delta:.1f}% 절감" if delta >= 0 else f"{-delta:.1f}% 추가 가동(인체 발열 보상)"
        print(f"평균 냉방 가동률 {sum(powers) / len(powers):.1f}% / 재실 무시 온도제어 대비 {verdict}")
        print(f"OSD 판독 성공 {reader.ok_count} / 실패 {reader.fail_count}")
    print(f"-> {args.out}/cooling_control.mp4")
    print(f"-> {csv_path}")
    print(f"-> {args.out}/cooling_graph.jpg")


if __name__ == "__main__":
    main()
