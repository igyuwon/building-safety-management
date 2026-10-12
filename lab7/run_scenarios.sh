#!/usr/bin/env bash
# S1~S5 시나리오를 각각 00번부터 08번까지 전부 돌려 out/scenarios/<name>/ 에
# 결과를 남긴다.
#
# 카메라 리그는 IMG_1298 촬영과 동일하다(zones_overlay.jpg 로 확인 완료) — 랙
# 4개가 화면에 다 잡히긴 하지만, 이 배치에서는 랙 1~3 만 감사 대상으로 쓴다
# (4번 랙은 out/frames 크롭·오버레이에도 만들지 않는다). 그래서 영상 쪽도
# config/zones_3rack.json(랙 3개)을 쓴다 — 음성 체크리스트(checklist_schema_3rack.yaml)
# 와 짝을 맞춘 것.
#
# 영상 베이스라인(01)은 여기서 재학습하지 않는다 — "이상 없는 클립으로 1회만"
# 학습하는 게 원칙이라, IMG_1298 로 학습된 config/zones.json 의 rack_1~3 값을
# 그대로 가져와 zones_3rack.json 에 옮겨 쓴다.
#
# 사용법: ./run_scenarios.sh [S1 S2 S3 ...]   (인자 없으면 S1~S5 전부)
set -euo pipefail
cd "$(dirname "$0")"

SCHEMA=config/checklist_schema_3rack.yaml
ZONES=config/zones_3rack.json
if [ $# -gt 0 ]; then SCENARIOS=("$@"); else SCENARIOS=(S1 S2 S3 S4 S5); fi

# script.yaml 은 루프 중 시나리오별로 임시 교체된다. 스크립트가 어떻게
# 끝나든(성공/실패/Ctrl-C) IMG_1298 대본으로 되돌려 놓는다 — 안 그러면
# run_all.sh 를 다시 돌릴 때 엉뚱한 대본으로 채점하게 된다.
trap 'cp config/scenarios/IMG_1298.yaml config/script.yaml' EXIT

for name in "${SCENARIOS[@]}"; do
    echo "==================== $name ===================="
    cp "config/scenarios/${name}.yaml" config/script.yaml

    python src/00_prepare.py "data/raw/${name}.mp4" --zones "$ZONES"
    python src/02_video_audit.py "data/raw/${name}.mp4" --zones "$ZONES"
    python src/03_enhance_audio.py "data/${name}_16k.wav"
    python src/04_audio_events.py "data/${name}_16k.wav"
    python src/05_stt.py "data/${name}_16k_enh.wav" --mode segment --ab
    python src/06_slot_fill.py out/json/stt.json --schema "$SCHEMA"
    REPORT="out/reports/서버실점검일지_$(date +%Y%m%d)_${name}.html"
    python src/07_render_report.py --date "$(date +%Y%m%d)_${name}" --schema "$SCHEMA"
    python src/08_eval_stt.py --schema "$SCHEMA"
    python src/09_notify.py --report "$REPORT" --label "$name"

    mkdir -p "out/scenarios/${name}/frames"
    cp out/json/stt.json out/json/stt_raw.json out/json/slots.json out/json/eval.json \
       out/json/audio_enhance.json out/json/audio_events.json out/json/video_audit.json \
       "out/scenarios/${name}/" 2>/dev/null || true
    cp out/reports/*"_${name}.html" "out/scenarios/${name}/" 2>/dev/null || true
    cp out/frames/reference.jpg out/frames/zones_overlay.jpg "out/scenarios/${name}/frames/" 2>/dev/null || true
    # 02가 남긴 이상 이벤트 크롭(rack_*_<초>s.jpg)은 이 시나리오 몫만 옮기고 원본은 비운다
    find out/frames -maxdepth 1 -name 'rack_*_*s.jpg' -exec mv {} "out/scenarios/${name}/frames/" \; 2>/dev/null || true
    echo
done
