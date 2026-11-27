// Camera / detection configuration.
//
// 파일 배치 규칙 (항상):
//   원본:  data/origin/<촬영장소>.mp4
//   thumb: data/thumb/<촬영장소>_thumb.mp4
// 파일명이 곧 촬영장소이고, 문제가 발생한 영상은 <촬영장소>_<현상>.mp4 로
// 표시된다 (예: 2층긴복도_박스떨굼.mp4 → 장소 "2층긴복도", 현상 "박스떨굼").
//
// 영상 목록과 해상도/길이는 build_manifest.py 가 만든 videos.json 에서
// 읽는다. 영상을 추가·교체하면 build_manifest.py 와 make_thumbs.sh 를
// 다시 돌리면 되고, 이 파일은 건드릴 필요가 없다.

// 팝업은 원본(4K 12~56Mbps)이 아니라 make_popup.sh가 만든 1080p 프록시를 쓴다.
// 원본을 그대로 틀면 SSH 포트포워딩처럼 좁은 경로에서 "불러오는 중"에서 넘어가지
// 못한다(0923 촬영본은 한 편에 최대 849MB). 프록시는 길이/시각이 원본과 같아
// 탐지 시각으로 그대로 seek 된다. 원본은 탐지·보관용으로 data/origin에 남는다.
const VIDEO_DIR = 'data/popup';
const THUMB_DIR = 'data/thumb';

const fullPath = (file) => `${VIDEO_DIR}/${encodeURIComponent(file)}`;
const thumbPath = (file) =>
  `${THUMB_DIR}/${encodeURIComponent(file.replace(/\.mp4$/, '_thumb.mp4'))}`;

const GRID_COLS = 5;
const GRID_ROWS = 4;
const CELL_COUNT = GRID_COLS * GRID_ROWS; // 0923 촬영분: 20개 전부 벽에 건다 (여유분 없음)

// --- Real SAM3 detection results (from lab6) -------------------------------
//
// lab6/detect_dumping.py 가 SAM3 텍스트 프롬프트로 영상을 훑어 물체를
// "<label>(<confidence>)" + 픽셀 bbox 로 기록하고, sync_lab6_events.py 가
// 그 결과를 lab6_events.json 으로 옮겨온다.
//
// CONF_THRESHOLD 이상인 탐지에만 바운딩박스를 그린다 — SAM3 자체는 훨씬
// 낮은 문턱(0.3)으로 돌아서 애매한 추측까지 다 보고하기 때문에, 그대로
// 쓰면 알림이 너무 시끄러워진다.
const CONF_THRESHOLD = 0.8;

// Default width of the on-screen alert window after a detection, in
// seconds, used when lab6 didn't also log a matching CLEANED_UP time for
// the same event_id. 탐지 시각보다 앞당겨 켜지 않는다 — bbox는 바닥에
// 놓인 위치라서, 앞당기면 물건이 떨어지기 전에 박스가 먼저 뜬다.
const DEFAULT_WINDOW_AFTER = 5;

// 시연용 반응 지연(초). 쓰러지거나 물건을 버린 순간 곧바로 박스가 뜨면
// 미리 알고 있던 것처럼 보여서, 실제 탐지기처럼 1~2초 뒤에 알림·박스를
// 띄운다. 팝업 클립과 "영상 내 시각"은 실제 발생 시각 기준 그대로 둔다.
// 테스트할 때는 URL 뒤에 ?delay=<초>를 붙여 바꿀 수 있다 (예: ?delay=0).
const DETECTION_DELAY = (() => {
  const override = parseFloat(new URLSearchParams(location.search).get('delay'));
  return Number.isFinite(override) ? override : 1.5;
})();

// 팝업에서 되돌려 보는 구간. 무단투기는 버려지는 순간만 확인하면 끝이지만,
// 쓰러짐은 이후 상황(다른 사람이 와서 부축하는지)까지 보고 조치완료를
// 판단해야 하므로 영상 끝까지 재생한다.
const REPLAY_BEFORE = 2;
const REPLAY_AFTER = { litter: 2 }; // 값이 없는 종류는 영상 끝까지

// After "조치완료" is pressed, the same detection stays silenced for this
// long. If it's still being detected once the cooldown expires, it alerts
// again — i.e. the situation was never actually cleared. Tune between
// 10 and 15 minutes; append ?realert=<seconds> to the URL to shorten it
// for testing (e.g. index.html?realert=20).
const RE_ALERT_MS = (() => {
  const override = parseFloat(new URLSearchParams(location.search).get('realert'));
  return Number.isFinite(override) ? override * 1000 : 10 * 60 * 1000;
})();

// 알림 종류별 화면 표기. 배지(칸 위)는 물체 종류와 무관하게 종류별로 통일하고,
// 구체적인 물체는 팝업의 "탐지 물체"에서 확인한다.
const KIND_DISPLAY = {
  litter: { badge: '쓰레기 발생', type: '쓰레기 무단투기' },
  fall: { badge: '이상행동 발생', type: '쓰러짐 감지' },
  violence: { badge: '이상행동 발생', type: '폭력 감지' },
};
const DEFAULT_KIND = 'litter'; // kind가 없는 lab6 결과는 전부 무단투기 탐지다

// Short Korean label for known SAM3 prompt classes, for display only.
const LABEL_KO = {
  'person': '사람',
  'tissue': '휴지',
  'snack bag': '과자봉지',
  'can': '캔',
  'plastic bottle': '페트병',
  'paper cup': '종이컵',
  'box': '박스',
  'cardboard box': '박스',
  'card': '카드',
  'id card': '카드',
  // 4K 프레임에서 카드처럼 작은 물체는 구체적 클래스명으로는 안 잡히고
  // 타일 분할 + "small object" 프롬프트로만 잡힌다 (lab6 --tiles 참고).
  'small object': '소형 물체',
  // lab10 폭력 감지. 물체가 아니라 행위라서 "탐지 물체" 칸에 행위명이 들어간다.
  'assault': '폭행(가해자·피해자)',
};

let CAMERAS = [];

async function loadJSON(path, fallback) {
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn(`${path} 로드 실패:`, err);
    return fallback;
  }
}

// CELL_COUNT칸을 고른다. 문제 영상은 반드시 벽에 올라가야 하므로 먼저 확보하고,
// 나머지를 매니페스트 순서대로 채운다 (매니페스트가 CELL_COUNT보다 많으면 남는 건 여유분).
// 배치 자체는 매니페스트(파일명) 순서를 유지해 어느 칸이 어디인지 찾기 쉽게 한다.
function selectGridVideos(manifest) {
  const chosen = new Set(manifest.filter((v) => v.issue));
  for (const v of manifest) {
    if (chosen.size >= CELL_COUNT) break;
    chosen.add(v);
  }
  const grid = manifest.filter((v) => chosen.has(v)).slice(0, CELL_COUNT);
  const spare = manifest.filter((v) => !grid.includes(v));
  if (spare.length) {
    console.info('여유분(벽에 걸지 않은 영상):', spare.map((v) => v.location).join(', '));
  }
  return grid;
}

async function loadCameras() {
  const manifest = await loadJSON('videos.json', []);
  if (!manifest.length) {
    console.error('videos.json 이 비어 있습니다. build_manifest.py 를 먼저 실행하세요.');
  }
  CAMERAS = selectGridVideos(manifest).map((v, i) => ({
    id: i,
    camId: `CAM-${String(i + 1).padStart(2, '0')}`,
    location: v.location,
    // 화면 표기는 "촬영장소(CAM-XX)"
    name: `${v.location}(CAM-${String(i + 1).padStart(2, '0')})`,
    issue: v.issue, // 파일명이 알려주는 현상. 정상 영상이면 null
    file: v.file,   // lab6 결과의 `video` 필드와 매칭되는 순수 파일명
    thumbSrc: thumbPath(v.file),
    fullSrc: fullPath(v.file),
    nativeWidth: v.width,
    nativeHeight: v.height,
    duration: v.duration,
  }));
  return CAMERAS;
}

async function loadDetectionEvents() {
  // lab6_events.json = SAM3 파이프라인 결과, manual_events.json = 탐지기를 아직
  // 돌리지 않은 촬영본에 손으로 넣은 이벤트(0923 배치), lab10_events.json =
  // pose 기반 폭력 감지 결과(sync_lab10_events.py). 셋을 합쳐서 쓴다.
  const raw = [
    ...await loadJSON('lab6_events.json', []),
    ...await loadJSON('manual_events.json', []),
    ...await loadJSON('lab10_events.json', []),
  ];

  // 파일명이 한글이라 자모 분리(NFD)/완성형(NFC)이 섞이면 문자열 비교가 조용히
  // 어긋난다. 0923 촬영본은 NFD로 저장돼 있어서 양쪽 다 NFC로 맞춰 대조한다.
  const fileKey = (name) => name.normalize('NFC');

  const byVideo = new Map();
  for (const e of raw) {
    const k = fileKey(e.video);
    if (!byVideo.has(k)) byVideo.set(k, []);
    byVideo.get(k).push(e);
  }

  const eventsByCamera = {};
  const unresolved = [];
  for (const camera of CAMERAS) {
    const records = byVideo.get(fileKey(camera.file)) || [];

    // 물건이 치워진 시각. lab6는 같은 물체의 DUMPED/CLEANED_UP에 같은
    // event_id를 붙이므로 그걸로 짝을 짓는다.
    //
    // 여기엔 CONF_THRESHOLD를 적용하지 않는다. 임계치는 "알릴 만한
    // 탐지인가"를 가리는 기준이지 "물건이 사라졌는가"를 판단하는 기준이
    // 아니다. 게다가 치워지기 직전 마지막 관측은 물체가 가려지거나 멀어져
    // 점수가 낮게 잡히는 게 보통이라(옥상정원 0.64), 임계치로 거르면
    // 정작 해제가 안 된다.
    const clearedAtById = new Map();
    for (const r of records) {
      if (r.status !== 'CLEANED_UP') continue;
      const prev = clearedAtById.get(r.event_id);
      if (prev == null || r.time_sec < prev) clearedAtById.set(r.event_id, r.time_sec);
    }

    // CLEANED_UP은 "상황이 끝났다"는 기록이므로 알림을 만들지 않는다.
    // 나머지(DUMPED, FALLEN 등)가 알림을 띄우는 탐지다.
    const detections = records.filter(
      (r) => r.status !== 'CLEANED_UP' && r.confidence >= CONF_THRESHOLD);

    if (detections.length) {
      eventsByCamera[camera.id] = detections.map((e) => {
        // lab6의 time_sec은 트랙이 처음 보인 시각(보통 손에 들린 상태)이고,
        // 물건이 실제로 bbox 자리에 놓인 시각은 sync_lab6_events.py가
        // landed_sec으로 따로 계산해 둔다. 없으면 time_sec으로 대신한다.
        const detectedAt = e.landed_sec != null ? e.landed_sec : e.time_sec;
        const alertAt = detectedAt + DETECTION_DELAY;
        const kind = KIND_DISPLAY[e.kind] ? e.kind : DEFAULT_KIND;
        const display = KIND_DISPLAY[kind];
        const replayAfter = REPLAY_AFTER[kind];
        return {
          clip: {
            start: Math.max(0, detectedAt - REPLAY_BEFORE),
            end: replayAfter != null ? detectedAt + replayAfter : camera.duration,
          },
          start: alertAt,
          end: alertAt + DEFAULT_WINDOW_AFTER,
          detectedAt, // 물건이 놓인 시각. 팝업 클립 기준점
          alertAt,    // 알림·박스가 실제로 뜨는 시각 (detectedAt + DETECTION_DELAY)
          // 물건이 사라진 시각. 짝이 되는 CLEANED_UP이 없으면 null (끝까지 남아 있는 경우)
          clearedAt: clearedAtById.has(e.event_id) ? clearedAtById.get(e.event_id) : null,
          // 영상 안에서 상황이 해소되는 시각(쓰레기를 줍거나 쓰러진 사람을
          // 부축해 일으키는 순간). 이 뒤로는 그 자리에 아무것도 없으므로 박스를
          // 지운다 — 알림 자체는 관리자가 조치완료를 눌러야 내려간다.
          bboxUntil: e.resolved_sec != null ? e.resolved_sec
            : (clearedAtById.has(e.event_id) ? clearedAtById.get(e.event_id) : null),
          type: display.type,
          badgeText: display.badge,
          label: e.label,
          labelKo: LABEL_KO[e.label] || e.label,
          confidence: e.confidence,
          bbox: e.bbox, // [x1, y1, x2, y2] in the source video's native pixel coordinates
          // 물체가 움직이는 경우의 키프레임 [[t, x1, y1, x2, y2], ...] (같은 좌표계).
          // 뷰어가 시각에 맞춰 보간하고, 마지막 키프레임 뒤로는 그 자리에 고정한다.
          // 없으면 bbox 하나를 끝까지 쓴다.
          track: Array.isArray(e.track) && e.track.length ? e.track : null,
        };
      });
    } else if (camera.issue) {
      // 파일명은 문제가 있다고 하는데 임계치를 넘는 탐지가 없는 경우.
      // 발생 시각을 모르니 알림을 만들지 않는다 — 영상 시작부터 깜빡이게 하면
      // "문제가 발생한 시점에 알린다"가 아니라 항상 켜져 있는 경고가 된다.
      unresolved.push(`${camera.name} (${camera.issue})`);
    }
  }
  if (unresolved.length) {
    console.warn('탐지 결과가 없어 알림을 걸지 못한 칸:', unresolved.join(', '));
  }
  return eventsByCamera;
}
