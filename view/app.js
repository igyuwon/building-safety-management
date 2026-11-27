(function () {
  const grid = document.getElementById('grid');
  const modal = document.getElementById('modal');
  const modalVideo = document.getElementById('modal-video');
  const modalVideoPane = document.querySelector('.modal-video-pane');
  const modalClose = document.getElementById('modal-close');
  const resolveBtn = document.getElementById('resolve-btn');
  const modalLoading = document.getElementById('modal-loading');

  const infoCamera = document.getElementById('info-camera');
  const infoType = document.getElementById('info-type');
  const infoObject = document.getElementById('info-object');
  const infoConfidence = document.getElementById('info-confidence');
  const infoTime = document.getElementById('info-time');
  const infoVideotime = document.getElementById('info-videotime');
  const infoDescription = document.getElementById('info-description');

  let EVENTS_BY_CAMERA = {};

  // camera.id -> { cell, video, bboxEl } for cells that have events, so
  // window resizes can reposition whatever bounding box is currently shown.
  const trackedCells = new Map();

  // Tracks, per camera id, the event currently active (or null) so a click
  // handler can look up what to show without re-scanning on every click.
  const activeEventByCamera = new Map();

  // camera.id -> function that clears that cell's pending alert, called by
  // the popup's "조치완료" button.
  const resolveHandlers = new Map();

  let currentModalCamera = null;
  let currentModalEvent = null;
  let currentModalClip = null; // { start, end } — the trimmed replay range
  let loopingBack = false;     // 클립 끝에서 되감는 중 (로딩 표시를 건너뛴다)

  function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  function findActiveEvent(cameraId, currentTime) {
    const events = EVENTS_BY_CAMERA[cameraId];
    if (!events) return null;
    return events.find((e) => currentTime >= e.start && currentTime <= e.end) || null;
  }

  // Maps a SAM3 bbox (in the source video's native pixel coordinates) onto
  // the pixel rect it occupies inside a container of size
  // containerW x containerH, given how the <video> is fit into it.
  function computeBboxRect(containerW, containerH, nativeW, nativeH, bbox, fit) {
    const scale = fit === 'cover'
      ? Math.max(containerW / nativeW, containerH / nativeH)
      : Math.min(containerW / nativeW, containerH / nativeH);
    const dispW = nativeW * scale;
    const dispH = nativeH * scale;
    const offsetX = fit === 'cover' ? (dispW - containerW) / 2 : (containerW - dispW) / 2;
    const offsetY = fit === 'cover' ? (dispH - containerH) / 2 : (containerH - dispH) / 2;
    const sign = fit === 'cover' ? -1 : 1;
    const [x1, y1, x2, y2] = bbox;
    return {
      left: x1 * scale + sign * offsetX,
      top: y1 * scale + sign * offsetY,
      width: (x2 - x1) * scale,
      height: (y2 - y1) * scale,
    };
  }

  // 탐지된 물체가 그 시각에 실제로 화면에 있는지. 탐지 전이거나(되감겨
  // 재생 중), 치워진 뒤(bboxUntil)에는 박스를 그리지 않는다. 시작은
  // 발생 시각이 아니라 반응 지연을 더한 alertAt 기준이다.
  function objectOnScreen(event, t) {
    if (t < event.alertAt) return false;
    return event.bboxUntil == null || t < event.bboxUntil;
  }

  // 시각 t에 그릴 bbox. track(키프레임)이 있으면 앞뒤 키프레임 사이를 선형
  // 보간하고, 첫 키프레임 전이나 마지막 키프레임 뒤에는 양 끝 값을 그대로
  // 쓴다 — 바닥에 떨어진 병이 굴러가다 멈추는 경우처럼 물체가 움직여도
  // 박스가 따라가게 한다. track이 없으면 고정 bbox.
  function bboxAt(event, t) {
    const track = event.track;
    if (!track) return event.bbox;
    if (t <= track[0][0]) return track[0].slice(1);
    const last = track[track.length - 1];
    if (t >= last[0]) return last.slice(1);
    let i = 1;
    while (track[i][0] < t) i++;
    const [t0, ...a] = track[i - 1];
    const [t1, ...b] = track[i];
    const r = (t - t0) / (t1 - t0);
    return a.map((v, k) => v + (b[k] - v) * r);
  }

  function applyRect(el, rect) {
    el.style.left = `${rect.left}px`;
    el.style.top = `${rect.top}px`;
    el.style.width = `${rect.width}px`;
    el.style.height = `${rect.height}px`;
  }

  function buildCell(camera) {
    const cell = document.createElement('div');
    cell.className = 'cell';
    cell.dataset.cameraId = String(camera.id);

    const video = document.createElement('video');
    video.src = camera.thumbSrc;
    video.autoplay = true;
    video.loop = true;
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';

    // 모든 칸을 처음부터 재생한다. 사건 직전으로 미리 감아두면 알림이 뜨는
    // 순간이 아니라 화면을 켜자마자 빨간 박스가 떠 있게 되어, "재생 중 문제가
    // 발생한 시점에 알린다"는 동작이 아니게 된다.
    video.addEventListener('loadedmetadata', () => {
      video.currentTime = 0;
      video.play().catch(() => {});
    });

    const label = document.createElement('div');
    label.className = 'cell-label';
    label.textContent = camera.name;

    // 문구는 알림이 켜질 때 그 이벤트 종류에 맞춰 채운다 (쓰레기 발생 / 쓰러짐 발생).
    // 물체 종류(박스·카드·페트병)까지는 구분하지 않고, 세부는 팝업에서 본다.
    const badge = document.createElement('div');
    badge.className = 'alert-badge';

    const bboxEl = document.createElement('div');
    bboxEl.className = 'bbox-box';
    const bboxLabel = document.createElement('div');
    bboxLabel.className = 'bbox-label';
    bboxEl.appendChild(bboxLabel);

    const emergencyIcon = document.createElement('img');
    emergencyIcon.className = 'emergency-icon';
    emergencyIcon.src = 'emergency.png';
    emergencyIcon.alt = '';

    cell.appendChild(video);
    cell.appendChild(label);
    cell.appendChild(badge);
    cell.appendChild(bboxEl);
    cell.appendChild(emergencyIcon);
    grid.appendChild(cell);

    if (EVENTS_BY_CAMERA[camera.id]) {
      trackedCells.set(camera.id, { cell, video, bboxEl });

      // Once an event's time window is entered, the alert latches on and
      // keeps blinking even after the video plays past it (or loops) —
      // opening the popup does not clear it. It comes down two ways:
      //   1) 물건이 사라지면 (clearedAt 통과) 자동으로 내려간다. 상황이
      //      스스로 해소된 것이므로 재알림 쿨다운도 걸지 않는다.
      //   2) "조치완료" 를 누르면 내려가되, RE_ALERT_MS 동안만 잠잠하고
      //      그 뒤에도 같은 탐지가 계속되면 다시 알린다 (`_resolvedAt`,
      //      이벤트 객체에 찍어 카메라별·탐지별로 따로 관리한다).
      let pendingEvent = null;
      // 자동 해제된 이벤트. 해제 시점이 알림 구간 안이면 곧바로 다시
      // 잡히므로, 구간을 벗어날 때까지 재알림을 막는다.
      let autoClearedEvent = null;

      video.addEventListener('timeupdate', () => {
        const t = video.currentTime;
        const windowEvent = findActiveEvent(camera.id, t);

        // 물건이 사라진 시점을 지나면 알림을 내린다.
        if (pendingEvent && pendingEvent.clearedAt != null && t >= pendingEvent.clearedAt) {
          autoClearedEvent = pendingEvent;
          pendingEvent = null;
        }
        if (!windowEvent) autoClearedEvent = null; // 구간을 벗어났으니 다음 바퀴엔 다시 알린다

        if (windowEvent && !pendingEvent && windowEvent !== autoClearedEvent) {
          const resolvedAt = windowEvent._resolvedAt;
          if (!resolvedAt || Date.now() - resolvedAt >= RE_ALERT_MS) {
            windowEvent._resolvedAt = null;
            pendingEvent = windowEvent;
          }
        }

        const wasActive = cell.classList.contains('alert-active');
        const isActive = !!pendingEvent;
        if (isActive !== wasActive) {
          cell.classList.toggle('alert-active', isActive);
          if (isActive) {
            badge.textContent = `⚠ ${pendingEvent.badgeText}`;
            bboxLabel.textContent = pendingEvent.type;
          }
        }
        activeEventByCamera.set(camera.id, pendingEvent);

        // 알림은 조치완료를 누를 때까지 붙잡아 두지만, 박스는 그 물체(혹은
        // 쓰러진 사람)가 실제로 화면에 있는 동안만 그린다. 안 그러면 쓰레기를
        // 줍거나 부축해 일으킨 뒤에도 빈 바닥에 박스가 남는다.
        if (pendingEvent && pendingEvent.bbox && objectOnScreen(pendingEvent, t)) {
          applyRect(bboxEl, computeBboxRect(
            cell.clientWidth, cell.clientHeight,
            camera.nativeWidth, camera.nativeHeight,
            bboxAt(pendingEvent, t), 'cover',
          ));
          bboxEl.classList.add('visible');
        } else {
          bboxEl.classList.remove('visible');
        }
      });

      // Clearing the alert is the "조치완료" button's job, not the click
      // that opens the popup — closing the popup without acting leaves
      // the cell blinking.
      resolveHandlers.set(camera.id, () => {
        if (!pendingEvent) return;
        pendingEvent._resolvedAt = Date.now();
        pendingEvent = null;
        cell.classList.remove('alert-active');
        bboxEl.classList.remove('visible');
        activeEventByCamera.delete(camera.id);
      });

      cell.addEventListener('click', () => {
        if (!pendingEvent) return;
        openModal(camera, pendingEvent);
      });
    }

    return cell;
  }

  function updateModalBbox() {
    if (!currentModalEvent || !currentModalEvent.bbox) return;
    const bboxEl = modalVideoPane.querySelector('.bbox-box');
    // 아직 프레임이 안 나온 상태에서 박스만 떠 있으면 "영상이 멈춘 채
    // 박스만 보이는" 상태가 되므로, 실제로 그려질 프레임이 있을 때만 띄운다.
    if (modalVideo.readyState < 2) {
      bboxEl.classList.remove('visible');
      return;
    }
    // 클립은 탐지 시각 몇 초 전부터 보여주지만, 박스는 물체가 실제로 그 자리에
    // 있는 동안(탐지 ~ 치워짐)만 그린다.
    if (!objectOnScreen(currentModalEvent, modalVideo.currentTime)) {
      bboxEl.classList.remove('visible');
      return;
    }
    bboxEl.querySelector('.bbox-label').textContent = currentModalEvent.type;
    applyRect(bboxEl, computeBboxRect(
      modalVideoPane.clientWidth, modalVideoPane.clientHeight,
      currentModalCamera.nativeWidth, currentModalCamera.nativeHeight,
      bboxAt(currentModalEvent, modalVideo.currentTime), 'contain',
    ));
    bboxEl.classList.add('visible');
  }

  function setLoading(on) {
    modalLoading.classList.toggle('hidden', !on);
  }

  function startClip() {
    if (!currentModalClip) return;
    try {
      modalVideo.currentTime = currentModalClip.start;
    } catch (err) {
      console.warn('클립 시작 지점으로 이동 실패:', err);
    }
    modalVideo.play().catch((err) => {
      // 소리가 켜진 상태의 자동재생이 막히면 여기로 온다. 조용히 삼키면
      // "영상이 멈춰 있다"로만 보이므로 남긴다.
      console.warn('재생 실패:', err);
      setLoading(false);
    });
  }

  // Keeps modal playback confined to the trimmed clip range: loops back to
  // the start once it reaches the end, and snaps back if the user scrubs
  // outside the range (native <video controls> otherwise allow seeking
  // anywhere in the full source file).
  function clampModalToClip() {
    if (!currentModalClip || modalVideo.seeking || modalVideo.readyState < 1) return;
    const { start, end } = currentModalClip;
    if (modalVideo.currentTime < start - 0.25 || modalVideo.currentTime >= end) {
      // 이 되감기는 우리가 거는 것이므로 "불러오는 중"을 띄우지 않는다. 짧은
      // 클립은 몇 초마다 한 바퀴를 돌아서, 그때마다 표시가 깜빡이면 영상이
      // 계속 로딩에 걸린 것처럼 보인다.
      loopingBack = true;
      modalVideo.currentTime = start;
    }
  }

  function openModal(camera, event) {
    currentModalCamera = camera;
    currentModalEvent = event;
    currentModalClip = event.clip;

    modalVideo.muted = false;
    modalVideo.controls = true;

    // currentTime은 메타데이터가 로드된 뒤에야 확실하게 먹는다. src를 넣자마자
    // seek하면 브라우저/서버 상황에 따라 무시되고 첫 프레임에서 멈춘 것처럼
    // 보인다. 같은 영상을 다시 여는 경우엔 재로딩 없이 seek만 한다.
    //
    // 주소 끝의 #t=<초>(미디어 프래그먼트)는 "여기부터 필요하다"를 브라우저에
    // 미리 알려준다. 이게 없으면 0바이트부터 순차로 받다가 뒤늦게 해당 지점을
    // 다시 요청해서, 회선이 좁으면 재생 시작이 한참 늦다(8Mbps 기준 13초 → 3초).
    const wantSrc = new URL(`${camera.fullSrc}#t=${currentModalClip.start}`, location.href).href;
    if (modalVideo.src !== wantSrc) {
      setLoading(true);
      modalVideo.src = wantSrc;
      modalVideo.addEventListener('loadedmetadata', startClip, { once: true });
    } else {
      startClip();
    }

    infoCamera.textContent = camera.name;
    infoType.textContent = event.type;
    infoObject.textContent = event.labelKo || '-';
    infoConfidence.textContent = event.confidence != null
      ? `${Math.round(event.confidence * 100)}%`
      : '-';
    infoTime.textContent = new Date().toLocaleString('ko-KR');
    infoVideotime.textContent = formatTime(event.detectedAt);
    // 물체 위치까지 특정된 알림인지, 칸 단위로만 잡힌 알림인지 구분해준다.
    infoDescription.textContent = event.bbox ? '탐지 위치 표시됨' : '탐지 위치 미확인';

    modal.classList.remove('hidden');
    updateModalBbox();
  }

  function closeModal() {
    modal.classList.add('hidden');
    modalVideo.pause();
    // src는 남겨둔다 — 같은 카메라를 다시 열 때 4K 파일을 처음부터 다시
    // 받지 않고 바로 seek할 수 있다.
    setLoading(false);
    currentModalCamera = null;
    currentModalEvent = null;
    currentModalClip = null;
    modalVideoPane.querySelector('.bbox-box').classList.remove('visible');
  }

  resolveBtn.addEventListener('click', () => {
    if (currentModalCamera) {
      const resolve = resolveHandlers.get(currentModalCamera.id);
      if (resolve) resolve();
    }
    closeModal();
  });

  modalClose.addEventListener('click', closeModal);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !modal.classList.contains('hidden')) closeModal();
  });
  modalVideo.addEventListener('timeupdate', () => {
    clampModalToClip();
    updateModalBbox();
  });
  modalVideo.addEventListener('waiting', () => { if (!loopingBack) setLoading(true); });
  modalVideo.addEventListener('playing', () => { setLoading(false); updateModalBbox(); });
  modalVideo.addEventListener('seeked', () => {
    loopingBack = false;
    setLoading(false);
    updateModalBbox();
  });
  modalVideo.addEventListener('error', () => {
    setLoading(false);
    console.error('영상 로드 실패:', modalVideo.currentSrc, modalVideo.error);
  });

  window.addEventListener('resize', () => {
    for (const [cameraId, { cell, video, bboxEl }] of trackedCells) {
      const event = activeEventByCamera.get(cameraId);
      const camera = CAMERAS[cameraId];
      if (event && event.bbox && bboxEl.classList.contains('visible')) {
        applyRect(bboxEl, computeBboxRect(
          cell.clientWidth, cell.clientHeight,
          camera.nativeWidth, camera.nativeHeight,
          bboxAt(event, video.currentTime), 'cover',
        ));
      }
    }
    if (!modal.classList.contains('hidden')) updateModalBbox();
  });

  // track이 있는 이벤트는 timeupdate(초당 4번쯤)만으로는 박스가 툭툭 끊겨
  // 움직이므로, 물체가 아직 움직이는 동안(마지막 키프레임 전)에는 매 화면
  // 프레임마다 위치를 다시 잡는다. 멈춘 뒤에는 timeupdate 경로로 충분하다.
  function stillMoving(event, t) {
    return event && event.track && t < event.track[event.track.length - 1][0];
  }
  function refreshTrackedBoxes() {
    for (const [cameraId, { cell, video, bboxEl }] of trackedCells) {
      const event = activeEventByCamera.get(cameraId);
      if (video.paused || !bboxEl.classList.contains('visible')) continue;
      if (!stillMoving(event, video.currentTime)) continue;
      const camera = CAMERAS[cameraId];
      applyRect(bboxEl, computeBboxRect(
        cell.clientWidth, cell.clientHeight,
        camera.nativeWidth, camera.nativeHeight,
        bboxAt(event, video.currentTime), 'cover',
      ));
    }
    if (!modal.classList.contains('hidden') && !modalVideo.paused
        && stillMoving(currentModalEvent, modalVideo.currentTime)) {
      updateModalBbox();
    }
    requestAnimationFrame(refreshTrackedBoxes);
  }
  // test_alerts.js의 가짜 DOM에는 requestAnimationFrame이 없다.
  if (typeof requestAnimationFrame === 'function') requestAnimationFrame(refreshTrackedBoxes);

  // Keep the hint honest when RE_ALERT_MS is shortened via ?realert=<초>.
  const resolveHint = document.querySelector('.resolve-hint');
  const reAlertMinutes = RE_ALERT_MS / 60000;
  resolveHint.textContent = reAlertMinutes >= 1
    ? `현장출동요망 후에도 동일 상황이 ${reAlertMinutes}분 이상 지속되면 다시 알림이 발생합니다.`
    : `현장출동요망 후에도 동일 상황이 ${RE_ALERT_MS / 1000}초 이상 지속되면 다시 알림이 발생합니다.`;

  const modalBboxEl = document.createElement('div');
  modalBboxEl.className = 'bbox-box modal-bbox';
  modalBboxEl.appendChild(Object.assign(document.createElement('div'), { className: 'bbox-label' }));
  modalVideoPane.appendChild(modalBboxEl);

  // videos.json(영상 목록) → lab6_events.json(탐지 결과) 순으로 읽고 벽을 그린다.
  loadCameras()
    .then(loadDetectionEvents)
    .then((events) => {
      EVENTS_BY_CAMERA = events;
      CAMERAS.forEach((camera) => buildCell(camera));
    });
})();
