#!/usr/bin/env bash
# 그리드용 저해상도 프록시 생성.
#
# 파일 배치 규칙 (항상):
#   원본:  data/origin/<촬영장소>.mp4        (문제 영상은 <촬영장소>_<현상>.mp4)
#   thumb: data/thumb/<촬영장소>_thumb.mp4
#
# 25칸이 전부 원본(4K)을 디코딩하면 브라우저가 버티지 못하므로, 그리드 타일은
# 480p 프록시를 재생하고 팝업 클로즈업에서만 원본을 쓴다.
# 이미 있는 thumb은 건너뛴다.
#
#   ./make_thumbs.sh
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p data/thumb

shopt -s nullglob
for src in data/origin/*.mp4; do
  name="$(basename "$src" .mp4)"
  dst="data/thumb/${name}_thumb.mp4"
  if [ -f "$dst" ]; then
    echo "건너뜀 (이미 있음): $dst"
    continue
  fi
  echo "생성 중: $dst"
  ffmpeg -v error -y -i "$src" -vf scale=480:-2 -an \
    -c:v libx264 -crf 28 -preset veryfast -movflags +faststart "$dst"
done

echo "완료."
