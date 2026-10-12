#!/usr/bin/env bash
# 사용법: ./run_all.sh data/raw/IMG_1298.mp4
set -euo pipefail
cd "$(dirname "$0")"

SRC="$1"
STEM=$(basename "${SRC%.*}")
WAV="data/${STEM}_16k.wav"

python src/00_prepare.py "$SRC"
# → out/frames/zones_overlay.jpg 를 먼저 눈으로 확인할 것

python src/01_video_baseline.py "$SRC"      # 이상 없는 클립으로 1회만
python src/02_video_audit.py "$SRC"

python src/03_enhance_audio.py "$WAV"       # 팬 소음 제거 + 발화 구간 추출
python src/04_audio_events.py "$WAV"        # 이상 소음은 원본 기준으로 검출

python src/05_stt.py "data/${STEM}_16k_enh.wav" --mode segment --ab
python src/06_slot_fill.py out/json/stt.json
DATE="$(date +%Y%m%d)"
python src/07_render_report.py --date "$DATE"
python src/08_eval_stt.py                   # config/script.yaml 을 먼저 실제 발화에 맞출 것
python src/09_notify.py --report "out/reports/서버실점검일지_${DATE}.html" --label "$STEM"
