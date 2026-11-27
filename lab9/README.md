# 주차가능수 교정 실험

주차장 표지판에 표시되는 "주차가능대수"(예: B4 구역 14대)가 실제와 맞는지, 영상만으로
검증/교정하기 위한 파이프라인. LED 표시등에는 의존하지 않고, 바닥에 그려진 주차구획선과
실제 차량을 각각 감지해서 빈 자리를 판정한다.

## 새 영상 추가 → 라벨링 → 인식 (data/new, B5 구역)

```
# 1) 기준 프레임 추출 + 라벨 도구 목록에 등록 (frames/<name>_ref.jpg, frames/index.json)
python3 prepare_frames.py data/new/*.mp4 --at IMG_3278=50 IMG_3279=22 IMG_3280=60 IMG_3281=54

# 2) 라벨 서버 실행 후 브라우저에서 http://<서버>:8766/label_tool.html
python3 label_server.py 8766
#    "서버 프레임"에서 영상 선택 → 칸마다 4점 클릭 → Enter → "서버에 저장(S)"
#    → spots/<name>.json 으로 저장됨. 이미 저장한 영상을 다시 고르면 기존 라벨을 불러와 이어서 수정한다.

# 3) 라벨이 저장된 영상만 골라 한 번에 분석
python3 run_batch.py
#    → results/<name>.json, results/<name>_annotated.mp4, results/<name>_annotated_h264.mp4
```

- 포트는 인자로 정한다(인자를 안 주면 8765). 이 서버에서는 예전에 띄운 프로세스가 8765를 잡은 채
  모든 주소에 404를 돌려주므로 8766을 쓴다.
- 기준 프레임 시점을 바꾸려면 `prepare_frames.py <영상> --time <초>` 로 다시 뽑는다. 폴리곤은
  그 프레임 위에 그린 것이므로, 라벨링 후에 시점을 바꾸면 다시 그려야 한다(경고가 출력됨).
- `run_batch.py` 는 `yolo11x`(1280px) + `--stabilize` 로 `analyze_occupancy.py` 를 실행한다.
  - **모델**: 이 영상들은 어두워서 기본 `yolov8n`(640px)이 차량 대부분을 놓친다
    (IMG_3281: 보이는 차 4대 중 프레임당 0~1대 검출). `yolo11x`@1280 은 4대 모두 검출.
  - **카메라 흔들림 보정(`--stabilize`)**: IMG_3279 는 카메라가 움직여 기준 프레임 대비
    평균 46px(최대 98px) 어긋난다. 보정하면 평균 1.2px(최대 4.1px). 나머지 3개는 고정(수 px).
- 결과의 `occupied` 는 클립 전체 다수결, `occupied_at_end` 는 클립이 끝나는 시점의 상태다.
  새 영상은 입·출차 장면이라 둘이 다를 수 있다 (예: 후반에 주차하면 다수결은 공석, 끝 상태는 점유).

## 시연용 관제 페이지 (monitor.html)

`data/final/` 의 시연 영상 4개를 CCTV 4분할로 띄우고, 상단에 구역별 주차가능대수를 보여준다.

```
python3 build_monitor.py          # monitor_data.js 생성 (영상·칸 위치·구역 면수) + 테두리 판독 검증
python3 label_server.py 8766      # 같은 서버로 연다 → http://<서버>:8766/monitor.html
```

- 주차가능대수 = 구역 전체 면수(`build_monitor.py` 의 `ZONE_CAPACITY`, B4·B5 각 40) − 그 구역 영상에서
  빨강(점유)인 칸 수. 페이지가 **재생 중인 화면에서 칸 테두리 색을 직접 읽어** 정하므로 숫자는 항상
  화면의 박스와 일치한다.
- 영상을 바꾸거나 추가하면 `build_monitor.py` 의 `CAMERAS`(영상 ↔ 라벨 파일 ↔ 구역)를 맞추고 다시 실행한다.
  영상은 원본 화면 전체를 유지해야 한다(화면을 잘라내거나 크기를 바꾸면 테두리 위치가 어긋난다).
  같은 영상을 시간만 다시 자른 경우에는 다시 실행할 필요가 없다.
- 파일을 직접 열면(file://) 화면을 읽을 수 없으니 반드시 서버 주소로 연다.

### 평면도 버전 (monitor_map.html)

같은 영상·같은 판독 방식으로, 층 요약 패널 + 주차장 평면도 + CCTV 4분할을 한 화면에 보여주는 시뮬레이션 화면.
`http://<서버>:8766/monitor_map.html` 로 연다 (`monitor_data.js` 는 위 `build_monitor.py` 가 만든 것을 그대로 쓴다).

- 전체 40면 중 영상으로 감시하는 5칸(C14·C15·C16·C18·C19)만 실제 상태를 따르고, 나머지 35면은 '주차 중'으로 고정.
  주차 가능 대수 = 감시 칸 중 초록인 칸 수.
- 평면도는 실제 도면이 아니라 예시 배치다. 층 이름·전체 면수(`FLOOR`), CAM 순서(`FEEDS`), 감시 칸의 지도상 자리(`LIVE_AT`),
  자리 배치(`ROWS`)는 `monitor_map.html` 스크립트 맨 위에서 바꾼다.
- 네 영상은 가장 짧은 영상 길이에 맞춰 함께 처음으로 돌아가 반복된다.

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
  data/                 원본 영상·사진 (data/new/ = B5 구역 추가 영상)
  frames/<name>_ref.jpg  라벨링 기준 프레임, frames/index.json = 라벨 도구용 목록 (prepare_frames.py 산출물)
  models/yolov8n.pt     사전학습 차량 감지 모델 (최초 실행 시 자동 다운로드)
  models/yolo11x.pt     어두운 영상용 대형 모델 (run_batch.py 기본값)
  spots/<name>.json      calibrate_spots.py 산출물 (칸 폴리곤)
  results/<name>.json    analyze_occupancy.py 산출물 (칸별 점유 판정)
  results/<name>_annotated.mp4  검증용 오버레이 영상 (선택)
```
