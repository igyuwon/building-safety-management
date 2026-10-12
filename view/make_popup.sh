#!/usr/bin/env bash
# 팝업(클로즈업)용 중간 화질 프록시 생성.
#
#   원본:  data/origin/<촬영장소>.mp4      4K 12~56Mbps. 탐지/보관용 마스터
#   popup: data/popup/<촬영장소>.mp4      1080p 30fps ~2.5Mbps. 팝업 재생용
#   thumb: data/thumb/<촬영장소>_thumb.mp4  480p. 그리드 타일용
#
# 팝업은 원본을 그대로 틀었는데, 0923 촬영본이 한 편에 75~849MB(최대 56Mbps)라
# SSH 포트포워딩(VS Code Remote)처럼 대역폭이 좁은 경로에서는 "불러오는 중"에서
# 넘어가지 못한다. 재생 구간은 탐지 시각 ±2초뿐이므로 화질을 1080p로 낮추면
# 같은 4초를 28MB가 아니라 1~2MB만 받으면 된다.
#
# 타임라인(길이/시각)은 원본과 동일하게 유지한다 — 탐지 시각으로 seek 해야 하므로.
# +faststart로 moov를 앞에 둬서 첫 탐색에 파일 끝을 먼저 읽지 않게 한다.
# 이미 있는 파일은 건너뛴다.
#
#   ./make_popup.sh            # 전체
#   ./make_popup.sh 2층계단.mp4 옥상우측휴식공간.mp4   # 일부만
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p data/popup

if [ "$#" -gt 0 ]; then
  srcs=()
  for name in "$@"; do srcs+=("data/origin/$name"); done
else
  shopt -s nullglob
  srcs=(data/origin/*.mp4)
fi

for src in "${srcs[@]}"; do
  dst="data/popup/$(basename "$src")"
  if [ -f "$dst" ]; then
    echo "건너뜀 (이미 있음): $dst"
    continue
  fi
  echo "생성 중: $dst"
  ffmpeg -v error -y -i "$src" \
    -vf "scale='min(1920,iw)':-2:flags=bicubic,fps=30" \
    -c:v libx264 -crf 26 -preset veryfast -maxrate 3M -bufsize 6M \
    -c:a aac -b:a 96k \
    -movflags +faststart "$dst"
done

echo "완료."
