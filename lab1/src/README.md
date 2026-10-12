# 시각 / 시각+음향 이상 감지 비교 실험

## 환경

```bash
conda activate naver-yolo
pip install librosa scikit-learn   # 추가 의존성
```

## 실행 순서

### 1. 프레임 + 오디오 추출

```bash
mkdir -p /home/kevin/naver/exp_av/frames
ffmpeg -i /home/kevin/naver/20260818_095038.mp4 -vf fps=2 /home/kevin/naver/exp_av/frames/frame_%05d.jpg
ffmpeg -i /home/kevin/naver/20260818_095038.mp4 -ac 1 -ar 16000 /home/kevin/naver/exp_av/audio.wav
```

### 2. LED 좌표 클릭 (로컬 맥)

```bash
python click_positions.py frame_00050.jpg   # 켜진 프레임 아무거나
# 출력을 config.py의 MACHINE_LED에 붙여넣기
```

### 3. GT + YOLO 라벨 생성 → 검수

```bash
python make_gt.py
# → gt.csv (초 단위 정답), labels/, verify/ (눈검수 20장)
# verify에서 bbox 위치·색이 맞는지 확인. 색이 틀리면 config의 HUE_RANGE/V_ON 조정 후 재실행
```

### 4. YOLO 학습 (시각 모델)

```bash
python split_dataset.py     # gt.csv의 split과 동일하게 분할 + data.yaml 생성
tmux new -s yolo
yolo detect train data=/home/kevin/naver/exp_av/dataset/data.yaml model=yolo11n.pt \
  epochs=100 imgsz=960 hsv_h=0.0 fliplr=0.0 project=/home/kevin/naver/exp_av/runs name=led_av
```

### 5. 음향 분류기 학습

```bash
python audio_train.py
# LED별 val F1 출력 확인. "양성 샘플 부족" 경고가 나오면 해당 소리 데이터 추가 수집 필요
```

### 6. 평가

```bash
BEST=/home/kevin/naver/exp_av/runs/led_av/weights/best.pt

# 실험 1: 시각 단독
python eval_vision.py $BEST --split test

# 실험 2: 시각+음향 융합 (val에서 가중치 자동 탐색 → test 평가, 시각 단독과 비교 출력)
python eval_fusion.py $BEST
```

## 결과 해석

- 두 실험 모두 같은 GT(gt.csv), 같은 test 구간에서 평가되므로 숫자 직접 비교 가능
- 지표: 세그먼트(1초)×기계 단위의 상태 정확도, macro-F1(normal/blue/yellow/red), 기계별 정확도
- eval_fusion.py 마지막에 시각 단독 vs 융합이 나란히 출력됨

## 주의

- GT가 룰베이스(hue) 초안이므로 verify 눈검수 필수. GT가 틀리면 두 실험 모두 평가가 왜곡됨
- 시각 조건이 좋은 구간에서는 융합 이득이 거의 없는 게 정상.
  융합의 가치는 열화 조건(LED 가림, 조명 변화)에서 드러나므로,
  열화 구간을 포함해 촬영하면 비교가 훨씬 의미 있어짐
- 음향은 기계를 특정할 수 없어 P_aud가 3대에 동일하게 적용됨 (eval_fusion.py 주석 참고)
