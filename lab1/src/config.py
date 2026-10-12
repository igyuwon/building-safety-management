# config.py — 모든 스크립트가 공유하는 설정
import os

# ---------- 경로 ----------
VIDEO      = "/home/kevin/naver/20260818_095038.mp4"   # 원본 영상 (시각+음향)
WORKDIR    = "/home/kevin/naver/exp_av"
FRAMES_DIR = os.path.join(WORKDIR, "frames")
LABELS_DIR = os.path.join(WORKDIR, "labels")
DATASET    = os.path.join(WORKDIR, "dataset")
AUDIO_WAV  = os.path.join(WORKDIR, "audio.wav")
GT_CSV     = os.path.join(WORKDIR, "gt.csv")
AUDIO_MODEL= os.path.join(WORKDIR, "audio_clf.pkl")

# ---------- 프레임/세그먼트 ----------
FPS = 2                 # 프레임 추출 fps (ffmpeg와 일치해야 함)
SEG = 1.0               # 평가 세그먼트 길이(초)

# ---------- 기계별 LED 위치 ----------
# click_positions.py 실행 후 출력을 여기에 붙여넣기.
# 기계당 좌표 1개(단일 RGB LED) 또는 여러 개(색별 LED) 모두 지원.
MACHINE_LED = {
    1: [(377, 762)],
    2: [(327, 810)],
    3: [(425, 867)],
}

# 밝기 샘플링 반경 / YOLO bbox 크기 (px) — 기계별 (원근 보정)
R   = {1: 12, 2: 12, 3: 12}
BOX = {1: 30, 2: 30, 3: 30}

# ---------- 상태/클래스 ----------
# 상태: normal(녹색/소등=탐지없음), blue(중지), yellow(이상), red(심각)
ANOM = ["blue", "yellow", "red"]            # YOLO 클래스 & 음향 소리1/2/3 순서
CLASSES = {c: i for i, c in enumerate(ANOM)}
STATUS_KO = {"normal": "정상 동작", "blue": "중지", "yellow": "이상 발생", "red": "심각한 문제"}

# HSV hue 범위 (OpenCV H: 0~179) — GT 색 판별용
HUE_RANGE = {
    "red":    [(0, 10), (170, 179)],
    "yellow": [(15, 40)],
    "green":  [(45, 90)],
    "blue":   [(95, 135)],
}
V_ON = 180      # 점등 판정 명도 임계값 (히스토그램 보고 조정)
S_MIN = 60      # 채도 하한 (백색광 반사 배제)

# ---------- 분할 ----------
SPLIT = {"train": 0.7, "val": 0.2, "test": 0.1}   # 시간순
