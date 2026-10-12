#!/usr/bin/env python3
"""
NIR 모노크롬 CCTV -> (1) 의사 열화상(pseudo-thermal) 렌더링  (2) 재실 밀도 히트맵

주의: 이 영상은 NIR(근적외선) 반사광 기반 8bit 모노 영상이며 radiometric 데이터가
아닙니다. 아래 (1)은 밝기 -> 컬러맵 매핑일 뿐 온도와 무관합니다. 온도 정보가 필요하면
LWIR(8~14um) 방사계 카메라가 필요합니다.

usage:
  python pseudo_thermal.py <video> --mode compare        # 컬러맵 비교 프레임
  python pseudo_thermal.py <video> --mode clip --start 170 --dur 12
  python pseudo_thermal.py <video> --mode heatmap        # 재실/활동 밀도 (누적, 실제 정보)
  python pseudo_thermal.py <video> --mode occupancy --capacity 15   # 프레임별 재실 인원/재실률 추정
"""
import argparse, os, csv
import cv2
import numpy as np

CMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo":   cv2.COLORMAP_TURBO,
    "jet":     cv2.COLORMAP_JET,
    "hot":     cv2.COLORMAP_HOT,
    "ironbow": None,   # 커스텀 (FLIR ironbow 근사)
}

# FLIR ironbow 근사 LUT (black -> purple -> red -> orange -> yellow -> white)
_IRON_ANCHORS = [(0, (0, 0, 0)), (32, (30, 0, 60)), (64, (90, 0, 110)), (96, (160, 10, 100)),
                 (128, (210, 40, 60)), (160, (245, 90, 20)), (192, (255, 150, 0)),
                 (224, (255, 215, 60)), (255, (255, 255, 255))]


def ironbow_lut():
    lut = np.zeros((256, 1, 3), np.uint8)
    xs = [a[0] for a in _IRON_ANCHORS]
    for ch, idx in enumerate([2, 1, 0]):          # RGB -> BGR
        ys = [a[1][ch] for a in _IRON_ANCHORS]
        lut[:, 0, idx] = np.interp(np.arange(256), xs, ys).astype(np.uint8)
    return lut


IRON = ironbow_lut()


def pseudo_thermal(gray, cmap="ironbow", clahe_clip=1.2, tile=8, invert=False,
                   blur=3, p_ambient=55.0, p_hot=95.0,
                   t_ambient=26.0, t_hot=32.0, t_min=20.0, t_max=36.0):
    """모노 -> 의사 열화상. 온도 아님, 밝기 기반 false color.

    기존에는 프레임의 1~99.5 백분위를 0~255 전체로 늘려 썼기 때문에 화면 대부분이
    팔레트의 뜨거운(주황/노랑) 쪽까지 밀려 올라가 "전체가 다 뜨거워 보이는" 문제가 있었다.
    대신 p_ambient(주변부 대표 밝기) -> t_ambient(가상 26도), p_hot(창문/모니터/사람 등
    밝은 영역 대표 밝기) -> t_hot(가상 32도)로 두 점을 고정 매핑해서, 실제로 밝은 영역만
    주황~빨강 계열로 튀고 나머지는 저채도 cool 톤을 유지하도록 보정한다.
    """
    g = gray
    if blur:
        g = cv2.bilateralFilter(g, blur * 2 + 1, 40, 40)   # 노이즈만 죽이고 엣지 보존

    lo_val, hi_val = np.percentile(g, [p_ambient, p_hot])
    idx_lo = (t_ambient - t_min) / (t_max - t_min) * 255.0
    idx_hi = (t_hot - t_min) / (t_max - t_min) * 255.0
    scale = (idx_hi - idx_lo) / max(hi_val - lo_val, 1e-6)
    g = np.clip(idx_lo + (g.astype(np.float32) - lo_val) * scale, 0, 255).astype(np.uint8)

    if clahe_clip:
        g = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile, tile)).apply(g)
    if invert:
        g = 255 - g
    if cmap == "ironbow":
        return cv2.LUT(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), IRON)
    return cv2.applyColorMap(g, CMAPS[cmap])


def draw_temp_legend(img, cmap="ironbow", t_min=20.0, t_max=36.0, ticks=(26, 32)):
    """화면 우하단에 가상 온도 색상 범례(colorbar) 표시. 실측 온도가 아님을 계속 명시."""
    h, w = img.shape[:2]
    bar_w, bar_h = 220, 14
    x0, y0 = w - bar_w - 16, h - 34 + 10
    grad = np.tile(np.linspace(0, 255, bar_w, dtype=np.uint8), (bar_h, 1))
    grad_bgr = cv2.LUT(cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR), IRON) if cmap == "ironbow" \
        else cv2.applyColorMap(grad, CMAPS[cmap])
    img[y0:y0 + bar_h, x0:x0 + bar_w] = grad_bgr
    for t in ticks:
        tx = x0 + int((t - t_min) / (t_max - t_min) * bar_w)
        tx = min(max(tx, x0), x0 + bar_w - 1)
        cv2.line(img, (tx, y0), (tx, y0 + bar_h), (255, 255, 255), 1)
        cv2.putText(img, f"{t}", (tx - 8, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_count_label(img, count, capacity, occ_pct):
    """주차장 계수 영상처럼 좌상단에 큼직한 카운트 한 줄만 표시.
    기존에는 흰색 굵은 글씨 위에 검은 얇은 글씨를 겹쳐 그리는 외곽선 효과를 썼는데,
    영상 압축(mp4v) 과정에서 두 겹이 어긋나 두 개의 글자가 겹쳐 보이는 문제가 있었다.
    배경 사각형 하나 + 텍스트 한 번만 그려서 압축에도 깨지지 않게 한다."""
    text = f"재실인원 {count}/{capacity}  ({occ_pct:.0f}%)"
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x0, y0 = 16, 16
    cv2.rectangle(img, (x0 - 10, y0 - 10), (x0 + tw + 10, y0 + th + 20), (0, 0, 0), -1)
    cv2.putText(img, text, (x0, y0 + th + 5), font, scale, (0, 255, 80), thick, cv2.LINE_AA)
    return img


def draw_hvac_panel(img, room_temp, setpoint, mode, power_pct):
    """우상단에 모의 실내온도 + 냉/난방 가동률 게이지를 표시 (hvac 모드)."""
    h, w = img.shape[:2]
    panel_w, panel_h = 460, 150
    x0, y0 = w - panel_w - 20, 20
    color = {"COOLING": (255, 120, 0), "HEATING": (0, 90, 255), "OFF": (150, 150, 150)}[mode]

    cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), color, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"SIM ROOM {room_temp:.1f}C (set {setpoint:.1f}C)", (x0 + 18, y0 + 42),
                font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    label = "OFF" if mode == "OFF" else f"{mode} {power_pct:.0f}%"
    cv2.putText(img, label, (x0 + 18, y0 + 90), font, 1.25, color, 3, cv2.LINE_AA)

    bar_x0, bar_y0, bar_w, bar_h = x0 + 18, y0 + 112, panel_w - 36, 24
    cv2.rectangle(img, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (90, 90, 90), 2)
    fill_w = int(bar_w * power_pct / 100.0)
    if fill_w > 0:
        cv2.rectangle(img, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + bar_h), color, -1)
    return img


def add_fake_scale_warning(img, text="NIR pseudo-color / NOT radiometric"):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h - 34), (w, h), (0, 0, 0), -1)
    cv2.putText(img, text, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (0, 200, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="./outputs")
    ap.add_argument("--mode", choices=["compare", "clip", "heatmap", "occupancy", "privacy", "hvac"], default="compare")
    ap.add_argument("--cmap", default="ironbow", choices=list(CMAPS))
    ap.add_argument("--t", type=float, default=180.0)
    ap.add_argument("--start", type=float, default=170.0)
    ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--capacity", type=int, default=15, help="수용 인원 (occupancy 모드)")
    ap.add_argument("--detector", choices=["yolo", "motion"], default="yolo",
                    help="occupancy 모드 검출 방식: yolo(사람 인식, 오탐 적음, 기본) / motion(배경차분 blob-count, 구형)")
    ap.add_argument("--yolo-model", default="yolov8n.pt", help="YOLO 가중치 경로/이름 (--detector yolo)")
    ap.add_argument("--yolo-conf", type=float, default=0.35, help="YOLO 사람 검출 최소 신뢰도 (--detector yolo)")
    ap.add_argument("--min-area", type=int, default=3500,
                    help="사람으로 인정할 최소 blob 면적(px^2), --width 기본값(1440) 기준 (--detector motion)")
    ap.add_argument("--sample-step", type=int, default=3, help="N프레임마다 1회 검출 (occupancy 모드)")
    ap.add_argument("--max-fg-ratio", type=float, default=0.35,
                    help="전경 비율이 이 값을 넘으면 조명 변화/글레어로 보고 해당 프레임을 건너뜀")
    ap.add_argument("--window-sec", type=float, default=6.0,
                    help="최근 N초간 움직임을 누적해서 재실 판정 (정지 상태 흡수 완화)")
    ap.add_argument("--temp-ambient", type=float, default=26.0,
                    help="나머지(벽/바닥/가구 등) 영역에 대응할 가상 온도(°C)")
    ap.add_argument("--temp-hot", type=float, default=32.0,
                    help="창문/모니터/사람 등 밝은 영역에 대응할 가상 온도(°C), 주황~빨강 계열로 표시")
    ap.add_argument("--privacy-width", type=int, default=220,
                    help="비식별화용 다운샘플 폭(px, --width 기본값 1440 기준). "
                         "낮을수록 얼굴이 더 안 보이지만 장면도 더 흐려짐 (privacy 모드)")
    ap.add_argument("--occupancy-csv", default=None,
                    help="재실률 시계열 CSV 경로 (hvac 모드). 기본값 <out>/occupancy_timeseries.csv")
    ap.add_argument("--setpoint", type=float, default=24.0, help="냉방 목표 온도(°C) (hvac 모드)")
    ap.add_argument("--hvac-max-rise", type=float, default=8.0,
                    help="수용인원 100%% 재실 시 냉방이 전혀 없다면 실내온도가 설정온도보다 최대 몇 도(°C) 오르는가 (hvac 모드)")
    ap.add_argument("--hvac-baseline-drop", type=float, default=2.5,
                    help="재실 인원 0명일 때 난방이 전혀 없다면 실내온도가 설정온도보다 최대 몇 도(°C) 내려가는가 (hvac 모드)")
    ap.add_argument("--hvac-band", type=float, default=6.0,
                    help="이 온도차(°C)에서 냉/난방 가동률이 100%%에 도달 (hvac 모드)")
    ap.add_argument("--hvac-tau", type=float, default=120.0,
                    help="실내 열관성 시간상수(초). 클수록 온도 변화가 느리고 완만함 (hvac 모드)")
    ap.add_argument("--hvac-deadband", type=float, default=0.5,
                    help="설정온도 기준 이 범위(°C) 안이면 냉/난방 OFF 유지 (hvac 모드)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ow = args.width; oh = int(H * ow / W)

    if args.mode == "compare":
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.t * fps))
        ok, f = cap.read(); assert ok
        gray = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (ow, oh))
        panels = [("original (NIR mono)", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))]
        for c in ["ironbow", "inferno", "turbo", "jet", "hot"]:
            panels.append((c, pseudo_thermal(gray, c, t_ambient=args.temp_ambient, t_hot=args.temp_hot)))
        for name, im in panels:
            cv2.putText(im, name, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(im, name, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
        rows = [np.hstack([p[1] for p in panels[i:i + 3]]) for i in (0, 3)]
        grid = np.vstack(rows)
        grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
        add_fake_scale_warning(grid)
        cv2.imwrite(f"{args.out}/thermal_compare.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"-> {args.out}/thermal_compare.jpg")

    elif args.mode == "clip":
        vw = cv2.VideoWriter(f"{args.out}/pseudo_thermal.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
        n = int(args.dur * fps)
        for _ in range(n):
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (ow, oh))
            vis = pseudo_thermal(g, args.cmap, t_ambient=args.temp_ambient, t_hot=args.temp_hot)
            add_fake_scale_warning(vis)
            draw_temp_legend(vis, args.cmap, ticks=(args.temp_ambient, args.temp_hot))
            vw.write(vis)
        vw.release()
        print(f"-> {args.out}/pseudo_thermal.mp4")

    elif args.mode == "heatmap":  # 실제 정보가 담긴 결과물
        bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
        acc = np.zeros((oh, ow), np.float32)
        last = None; fi = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if fi % 3 == 0:
                g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (ow, oh))
                fgm = bg.apply(g)
                if fi > 300:                       # 배경모델 워밍업 구간 제외
                    acc += (fgm > 0).astype(np.float32)
                last = g
            fi += 1
        cap.release()
        acc = cv2.GaussianBlur(acc, (0, 0), 9)
        if acc.max() > 0:
            acc = acc / np.percentile(acc, 99.7)
        hm = np.clip(acc, 0, 1)
        hm8 = (hm * 255).astype(np.uint8)
        color = cv2.applyColorMap(hm8, cv2.COLORMAP_TURBO)
        base = cv2.cvtColor(last, cv2.COLOR_GRAY2BGR)
        alpha = (hm[..., None] ** 0.6) * 0.85
        out = (base * (1 - alpha) + color * alpha).astype(np.uint8)
        cv2.putText(out, "Activity density (accumulated motion)", (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, "Activity density (accumulated motion)", (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(f"{args.out}/activity_heatmap.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        np.save(f"{args.out}/activity_heatmap.npy", hm)
        print(f"-> {args.out}/activity_heatmap.jpg")

    elif args.mode == "occupancy":  # 프레임별 재실 인원 추정. --detector yolo(기본, 사람 인식 기반) / motion(배경차분 blob-count)
        step = max(1, args.sample_step)
        out_fps = max(1.0, fps / step)
        vw = cv2.VideoWriter(f"{args.out}/occupancy.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (ow, oh))
        rows = []  # (t_sec, count, occupancy_pct)
        fi = 0

        if args.detector == "yolo":
            # 움직임이 아니라 실제 '사람 형태'를 인식하므로, 모니터 화면 변화/조명 플리커/반사 같은
            # 오탐이 사라지고 가만히 앉아있는 사람도 놓치지 않는다 (motion 방식의 두 가지 약점을 동시에 해결).
            try:
                from ultralytics import YOLO
            except ImportError:
                raise SystemExit("ultralytics가 설치되어 있지 않습니다: pip install ultralytics 로 설치하거나 --detector motion 을 사용하세요.")
            model = YOLO(args.yolo_model)
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if fi % step == 0:
                    frame = cv2.resize(f, (ow, oh))
                    det = model.predict(frame, classes=[0], conf=args.yolo_conf, verbose=False)[0]
                    boxes = [tuple(map(int, b.xyxy[0])) for b in det.boxes]
                    count = len(boxes)
                    occ_pct = min(count, args.capacity) / args.capacity * 100.0
                    rows.append((fi / fps, count, occ_pct))

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    vis = pseudo_thermal(gray, args.cmap, t_ambient=args.temp_ambient, t_hot=args.temp_hot)
                    for (x0, y0, x1, y1) in boxes:
                        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    draw_count_label(vis, count, args.capacity, occ_pct)
                    add_fake_scale_warning(vis, f"YOLO person-detection occupancy (conf>={args.yolo_conf})")
                    draw_temp_legend(vis, args.cmap, ticks=(args.temp_ambient, args.temp_hot))
                    vw.write(vis)
                fi += 1

        else:  # motion : 배경차분 기반 blob-count (구형, --detector motion 으로 명시했을 때만)
            from collections import deque

            bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            kernel_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))  # 한 사람 실루엣 파편을 하나로 합침
            warmup = 300  # MOG2 배경 모델 워밍업 구간 제외
            window_frames = max(1, round(args.window_sec * fps / step))
            fg_hist = deque(maxlen=window_frames)

            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if fi % step == 0 and fi > warmup:
                    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (ow, oh))
                    fgm = bg.apply(g)
                    fgm = cv2.threshold(fgm, 200, 255, cv2.THRESH_BINARY)[1]  # 그림자(127) 제거, 순수 전경만

                    fg_ratio = float(np.count_nonzero(fgm)) / fgm.size
                    if fg_ratio > args.max_fg_ratio:
                        # IR 조명 플리커/글레어로 프레임 전체가 흔들리는 경우: 사람 수로 볼 수 없어 건너뜀
                        fi += 1
                        continue

                    fg_hist.append(fgm)
                    union = fg_hist[0]
                    for m in list(fg_hist)[1:]:
                        union = cv2.bitwise_or(union, m)

                    union = cv2.morphologyEx(union, cv2.MORPH_OPEN, kernel_open)   # 잡음 제거
                    union = cv2.dilate(union, kernel_merge, iterations=2)          # 파편 병합

                    contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= args.min_area]
                    count = len(boxes)
                    occ_pct = min(count, args.capacity) / args.capacity * 100.0
                    rows.append((fi / fps, count, occ_pct))

                    vis = pseudo_thermal(g, args.cmap, t_ambient=args.temp_ambient, t_hot=args.temp_hot)
                    for (x, y, w, h) in boxes:
                        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    draw_count_label(vis, count, args.capacity, occ_pct)
                    add_fake_scale_warning(vis, f"Blob-count occupancy ({args.window_sec:.0f}s motion window, NIR)")
                    draw_temp_legend(vis, args.cmap, ticks=(args.temp_ambient, args.temp_hot))
                    vw.write(vis)
                fi += 1
        cap.release()
        vw.release()

        csv_path = f"{args.out}/occupancy_timeseries.csv"
        with open(csv_path, "w", newline="") as fp:
            w_ = csv.writer(fp)
            w_.writerow(["time_sec", "count", "occupancy_pct"])
            w_.writerows([(f"{t:.2f}", c, f"{p:.1f}") for t, c, p in rows])

        # 시간에 따른 재실률 그래프 (matplotlib 없이 OpenCV로 직접 렌더, x/y 눈금+격자선 포함)
        gw, gh = 1200, 420
        px0, py0, px1, py1 = 55, 40, gw - 20, gh - 45   # 플롯 영역
        font = cv2.FONT_HERSHEY_SIMPLEX
        graph = np.full((gh, gw, 3), 255, np.uint8)
        cv2.rectangle(graph, (px0, py0), (px1, py1), (150, 150, 150), 1)

        if rows:
            tmax = max(r[0] for r in rows) or 1.0

            for pct in (0, 20, 40, 60, 80, 100):   # y축 눈금(재실률 %) + 가로 격자선
                y = int(py1 - (pct / 100.0) * (py1 - py0))
                cv2.line(graph, (px0, y), (px1, y), (225, 225, 225), 1, cv2.LINE_AA)
                cv2.putText(graph, f"{pct}%", (8, y + 5), font, 0.45, (70, 70, 70), 1, cv2.LINE_AA)

            n_xticks = 6                            # x축 눈금(시간 mm:ss) + 세로 격자선
            for i in range(n_xticks + 1):
                t = tmax * i / n_xticks
                x = int(px0 + (t / tmax) * (px1 - px0))
                cv2.line(graph, (x, py0), (x, py1), (225, 225, 225), 1, cv2.LINE_AA)
                mm, ss = divmod(int(t), 60)
                cv2.putText(graph, f"{mm}:{ss:02d}", (x - 18, py1 + 20), font, 0.42, (70, 70, 70), 1, cv2.LINE_AA)

            pts = []
            for t, c, p in rows:
                x = int(px0 + (t / tmax) * (px1 - px0))
                y = int(py1 - (p / 100.0) * (py1 - py0))
                pts.append((x, y))
            for i in range(1, len(pts)):
                cv2.line(graph, pts[i - 1], pts[i], (40, 120, 255), 2, cv2.LINE_AA)

        cv2.putText(graph, f"Occupancy rate over time ({args.detector} detector)", (px0, 22),
                    font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(graph, "time (mm:ss)", (px0 + (px1 - px0) // 2 - 45, gh - 8),
                    font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(f"{args.out}/occupancy_graph.jpg", graph)

        counts = [c for _, c, _ in rows]
        pcts = [p for _, _, p in rows]
        if rows:
            avg_c, peak_c = sum(counts) / len(counts), max(counts)
            avg_p, peak_p = sum(pcts) / len(pcts), max(pcts)
            print(f"평균 인원: {avg_c:.1f}명 (평균 재실률 {avg_p:.1f}%) / 최대 인원: {peak_c}명 (최대 재실률 {peak_p:.0f}%)")
        print(f"-> {args.out}/occupancy.mp4")
        print(f"-> {csv_path}")
        print(f"-> {args.out}/occupancy_graph.jpg")

    elif args.mode == "privacy":  # 적당히 다운샘플+블러로 얼굴만 못 알아보게 하고, YOLO로 검출한 사람 박스+카운트만 얹음
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("ultralytics가 설치되어 있지 않습니다: pip install ultralytics 로 설치하세요.")
        model = YOLO(args.yolo_model)

        down_w = max(16, args.privacy_width)
        down_h = max(9, int(oh * down_w / ow))
        vw = cv2.VideoWriter(f"{args.out}/privacy_thermal.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frame = cv2.resize(f, (ow, oh))
            # 박스는 블러 전의 원본 해상도 프레임에서 검출해야 정확도가 나온다 (블러된 프레임은 검출 불가/부정확).
            # 검출 결과(좌표)만 사용하고, 실제로 화면에 나가는 픽셀은 아래에서 항상 블러된 버전이라 신원은 그대로 보호됨.
            det = model.predict(frame, classes=[0], conf=args.yolo_conf, verbose=False)[0]
            boxes = [tuple(map(int, b.xyxy[0])) for b in det.boxes]
            count = len(boxes)
            occ_pct = min(count, args.capacity) / args.capacity * 100.0

            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(g, (down_w, down_h), interpolation=cv2.INTER_AREA)  # 얼굴 디테일이 여기서 소실됨
            up = cv2.resize(small, (ow, oh), interpolation=cv2.INTER_CUBIC)
            up = cv2.GaussianBlur(up, (0, 0), 2.5)
            vis = pseudo_thermal(up, args.cmap, t_ambient=args.temp_ambient, t_hot=args.temp_hot)
            for (x0, y0, x1, y1) in boxes:
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            draw_count_label(vis, count, args.capacity, occ_pct)
            add_fake_scale_warning(vis, f"De-identified ({down_w}px) pseudo-thermal / NOT radiometric")
            draw_temp_legend(vis, args.cmap, ticks=(args.temp_ambient, args.temp_hot))
            vw.write(vis)
        vw.release()
        cap.release()
        print(f"-> {args.out}/privacy_thermal.mp4")

    else:  # hvac : 기존 렌더링된 영상(예: privacy_thermal.mp4) 위에 재실률 기반 냉/난방 모의 제어를 오버레이
        csv_path = args.occupancy_csv or os.path.join(args.out, "occupancy_timeseries.csv")
        ts, occs = [], []
        with open(csv_path, newline="") as fp:
            reader = csv.reader(fp)
            next(reader)  # header
            for row in reader:
                ts.append(float(row[0]))
                occs.append(float(row[2]))
        ts = np.array(ts, dtype=np.float64)
        occs = np.array(occs, dtype=np.float64)

        vw = cv2.VideoWriter(f"{args.out}/hvac_simulation.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))

        setpoint = args.setpoint
        max_rise = args.hvac_max_rise
        baseline_drop = args.hvac_baseline_drop
        band = args.hvac_band
        tau = args.hvac_tau
        deadband = args.hvac_deadband
        dt = 1.0 / fps
        alpha = dt / (tau + dt)   # 실내 열관성(1차 지연) 스무딩 계수

        # 폐루프 시뮬레이션: 재실률이 높을수록 "냉방이 없다면 도달할 평형온도"가 올라가고,
        # 낮을수록(특히 0명) 평형온도가 설정온도 아래로 내려간다 (외기로 인한 열손실 가정).
        # 실제 실내온도는 이 평형온도를 향해 서서히(tau) 움직이되, 냉/난방 가동률만큼 설정온도 쪽으로 당겨진다.
        room_temp = setpoint
        fi = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = fi / fps
            occ_pct = float(np.interp(t, ts, occs)) if len(ts) else 0.0

            equilibrium = (setpoint - baseline_drop) + (occ_pct / 100.0) * (max_rise + baseline_drop)
            error = room_temp - setpoint
            if error > deadband:
                mode_, power = "COOLING", min(100.0, error / band * 100.0)
            elif error < -deadband:
                mode_, power = "HEATING", min(100.0, -error / band * 100.0)
            else:
                mode_, power = "OFF", 0.0

            target = equilibrium - (power / 100.0) * (equilibrium - setpoint)
            room_temp += alpha * (target - room_temp)

            vis = f if (f.shape[1], f.shape[0]) == (ow, oh) else cv2.resize(f, (ow, oh))
            draw_hvac_panel(vis, room_temp, setpoint, mode_, power)
            vw.write(vis)
            fi += 1
        cap.release()
        vw.release()
        print(f"-> {args.out}/hvac_simulation.mp4")


if __name__ == "__main__":
    main()