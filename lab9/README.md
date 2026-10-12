# 주차가능수 교정 실험

주차장 표지판에 표시되는 "주차가능대수"(예: B4 구역 14대)가 실제와 맞는지, 영상만으로
검증/교정하기 위한 파이프라인. LED 표시등에는 의존하지 않고, 바닥에 그려진 주차구획선과
실제 차량을 각각 감지해서 빈 자리를 판정한다.

## 직접 라벨링 (브라우저 도구)

`label_tool.html`을 더블클릭하거나 브라우저로 열어서 사용한다 (서버/설치 불필요, 로컬 파일로 동작).

1. "이미지 파일" 입력에서 `frames/data1_ref.jpg` 등 라벨링할 영상의 기준 프레임을 선택
   (모든 영상의 10초 지점 프레임을 `frames/<name>_ref.jpg`로 미리 뽑아둠)
2. `video`/`time(s)` 필드를 실제 값에 맞게 수정
3. 캔버스에서 칸 하나의 모서리 4점을 순서대로 클릭 → **다음 칸(Enter)** 으로 확정 → 다음 칸 반복
   - `U` 마지막 점(또는 칸) 취소, `R` 진행 중인 칸 리셋
   - 아래 목록에서 각 칸의 라벨(id) 텍스트를 원하는 이름으로 수정 가능 (예: `12-B4`)
4. **JSON 내보내기(S)** 를 누르면 `<video명>_spots.json`이 다운로드됨 → 그 파일을 `spots/`
   폴더에 넣고 이름을 `<video명>.json`으로 정리
5. 분석 실행:
   ```
   python3 analyze_occupancy.py data/data5.mp4 --spots spots/data5.json \
       --annotate results/data5_annotated.mp4
   ```

## 발표용 데모 (완성)

`data/data5.mp4`를 대상으로, 빈 칸("12-B4")과 차량이 주차된 칸("11-B4")이 뚜렷하게 대비되는
구간을 골라 구획 폴리곤을 좌표로 직접 하드코딩(`spots/data5_demo.json`)하고 파이프라인을
실행한 결과:

```
results/data5_demo_annotated.mp4   -- 78초 전체 데모 영상 (녹색=공석, 빨강=점유, 좌상단에
                                       실제 표지판처럼 "B4 주차가능대수 1 / 2" 실시간 표시)
results/data5.json                 -- 판정 결과 (occupied_fraction: 빈 칸 0.0, 차량 칸 1.0 — 235개 샘플 프레임 전부 일관됨)
```

재실행:
```
python3 analyze_occupancy.py data/data5.mp4 --spots spots/data5_demo.json \
    --annotate results/data5_demo_annotated.mp4 --target-fps 3
```

## 전제

`data/data1.mp4` ~ `data8.mp4`를 확인해보니 카메라가 팬(pan) 없이 고정된 채로 약 1~1.5분간
같은 구역을 촬영한다. 따라서 구획선 좌표는 영상 하나당 한 번만 잡아두면 전체 클립에서
그대로 재사용할 수 있다 (PKLot류 고정 CCTV 주차 점유 감지와 동일한 세팅). 발표/데모 목적으로는
`calibrate_spots.py`로 직접 클릭하는 대신, 기준 프레임을 눈으로 보고 폴리곤 좌표를 코드에
하드코딩해도 된다 (위 데모 참고).

## 파이프라인

1. **`calibrate_spots.py`** — 영상 하나당 한 번, 기준 프레임 위에서 각 주차칸의 네 꼭짓점을
   마우스로 클릭해 구획 폴리곤을 만든다. **디스플레이(X11/모니터)가 있는 로컬 환경에서
   직접 실행해야 한다** — 이 세션은 헤드리스라 GUI를 띄울 수 없어서 실제 클릭은 대신 해줄 수
   없었다.

   ```
   python3 calibrate_spots.py data/data1.mp4 --time 5.0 --out spots/data1.json
   ```
   - 좌클릭으로 칸 하나의 모서리 4점을 순서대로 찍고 SPACE로 확정, 다음 칸으로 이동
   - `u` 마지막 점(또는 마지막 칸) 취소, `r` 진행 중인 칸 리셋, `s` 저장 후 종료, `q`/ESC 취소
   - 차량이 이미 주차되어 있어도 차체 아래로 대략 구획선 위치를 가늠해서 찍으면 된다

2. **`analyze_occupancy.py`** — YOLOv8n(사전학습, COCO의 car/motorcycle/bus/truck 클래스)으로
   차량을 감지하고, 각 프레임에서 차량 박스가 구획 폴리곤을 얼마나 덮는지(면적 비율 ≥ 60%)로
   점유 여부를 판정한다. 클립 전체 샘플링 프레임에 대해 다수결(과반)로 최종 점유/공석을 정한다.

   ```
   python3 analyze_occupancy.py data/data1.mp4 --spots spots/data1.json \
       --annotate results/data1_annotated.mp4
   ```
   - `--annotate`로 검증용 오버레이 영상을 저장할 수 있음 (녹색=공석, 빨강=점유, 하늘색=YOLO 차량 박스)
   - 결과는 `results/data1.json`에 저장 (기본값; `--out`으로 변경 가능)

3. **`compare_counts.py`** — 여러 영상의 결과를 합산해 표지판 표시값과 비교, 보정값을 계산한다.

   ```
   python3 compare_counts.py --displayed 14 results/data1.json results/data2.json ...
   ```
   `IMG_1466.JPG`에 B4 구역 표지판이 "14"를 표시한 것을 확인함 — 이 값이 `--displayed` 기본
   비교 대상이 된다. 여러 영상이 B4의 서로 다른 구역을 촬영했다는 전제 하에 합산하며, 영상 간
   촬영 구역이 겹치면 중복 카운트될 수 있으니 주의.

## 정확도에 영향을 주는 요인 / 한계

- **차량 겹침으로 인한 폴리곤 오차**: 이미 주차된 차량 때문에 구획선이 안 보이는 구간이 많아,
  캘리브레이션 시 눈대중으로 경계를 추정해야 하는 칸이 있다. 이 오차가 점유 판정의 주 오차 요인.
- **겹침 임계값(`--overlap-thresh`, 기본 0.60)**: 차량 박스 하나는 가장 많이 덮는 칸 하나에만
  점유를 준다 (주차 도중 비스듬한 차의 박스가 옆 칸을 80~90% 덮는 경우가 있어 임계값만으로는
  옆 칸 오탐을 못 막음). 화면 표시는 `--enter-sec`(기본 1.0초) 동안 연속으로 잡혀야 점유로 바뀐다.
  현재는 몸통을 보면 값을 낮게/높게 튜닝해야 할 수 있음. `--annotate` 영상으로 프레임별 박스와
  칸 겹침을 직접 눈으로 확인하고 튜닝할 것.
  - **data1.mp4 확인 결과**: 프레임 안에 보이는 모든 칸에 이미 차량이 있어(만차 구간), 이 영상
  단독으로는 "공석" 사례를 테스트할 수 없었다. 다른 영상(data2~8) 중 빈 칸이 보이는 것으로
  캘리브레이션/검증할 것.

## 디렉터리

```
lab9/
  data/                 원본 영상·사진
  models/yolov8n.pt     사전학습 차량 감지 모델 (최초 실행 시 자동 다운로드)
  spots/<name>.json      calibrate_spots.py 산출물 (칸 폴리곤)
  results/<name>.json    analyze_occupancy.py 산출물 (칸별 점유 판정)
  results/<name>_annotated.mp4  검증용 오버레이 영상 (선택)
```
