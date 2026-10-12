// 알림 상태 기계 검증기.  실행: node test_alerts.js
//
// 브라우저 없이 detections.js / app.js 를 그대로 돌려서, 재생 시간이 흐를 때
// 알림이 언제 켜지고 꺼지는지 확인한다. 최소한의 가짜 DOM만 세워 두고
// <video>의 currentTime을 직접 밀면서 timeupdate를 발생시킨다.
//
// 확인하는 것:
//   1) 물건이 버려진 시각에 알림+박스가 켜진다
//   2) 물건이 사라진 시각(CLEANED_UP)에 저절로 꺼진다
//   3) 루프해서 같은 지점에 오면 다시 켜진다
//   4) 칸을 클릭해 팝업만 열면 알림이 유지되고, "조치완료"를 눌러야 꺼진다
//   5) 조치완료 후에는 재알림 쿨다운(RE_ALERT_MS) 동안 다시 켜지지 않는다
const fs = require('fs');
const DIR = __dirname;

class Cls {
  constructor() { this.s = new Set(); }
  add(...c) { c.forEach((x) => this.s.add(x)); }
  remove(...c) { c.forEach((x) => this.s.delete(x)); }
  contains(c) { return this.s.has(c); }
  toggle(c, on) { if (on === undefined) on = !this.s.has(c); on ? this.s.add(c) : this.s.delete(c); }
}

class El {
  constructor(tag) {
    this.tagName = tag; this.children = []; this.listeners = {};
    this.classList = new Cls(); this.style = {}; this.dataset = {};
    this._className = ''; this.textContent = '';
    this.clientWidth = 384; this.clientHeight = 216;
    this.currentTime = 0; this.duration = 100; this.readyState = 4; this.seeking = false;
  }
  set className(v) { this._className = v; this.classList.s = new Set(v.split(' ').filter(Boolean)); }
  get className() { return this._className; }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(t, fn) { (this.listeners[t] = this.listeners[t] || []).push(fn); }
  removeAttribute() {} load() {} pause() {} play() { return Promise.resolve(); }
  querySelector(sel) {
    const cls = sel.replace('.', '');
    const walk = (n) => {
      for (const c of n.children) { if (c.classList.contains(cls)) return c; const r = walk(c); if (r) return r; }
      return null;
    };
    return walk(this);
  }
  fire(type) { (this.listeners[type] || []).forEach((fn) => fn({ target: this })); }
}

function boot(search) {
  const ids = {};
  for (const id of ['grid', 'modal', 'modal-video', 'modal-close', 'resolve-btn', 'modal-loading',
                    'info-camera', 'info-type', 'info-object', 'info-confidence', 'info-time',
                    'info-videotime', 'info-description']) ids[id] = new El('div');
  const pane = new El('div'); pane.classList.add('modal-video-pane');
  const hint = new El('p'); hint.classList.add('resolve-hint');

  global.document = {
    getElementById: (id) => ids[id],
    querySelector: (s) => (s === '.modal-video-pane' ? pane : s === '.resolve-hint' ? hint : null),
    createElement: (t) => new El(t),
    addEventListener: () => {},
  };
  global.window = { addEventListener: () => {} };
  global.location = { search: search || '', href: 'http://localhost/' };
  global.URL = require('url').URL;
  global.URLSearchParams = require('url').URLSearchParams;

  const manifest = JSON.parse(fs.readFileSync(`${DIR}/videos.json`, 'utf8'));
  const events = JSON.parse(fs.readFileSync(`${DIR}/lab6_events.json`, 'utf8'));
  global.fetch = async (p) => ({ ok: true, json: async () => (p === 'videos.json' ? manifest : events) });

  const warnings = [];
  const realConsole = console;
  global.console = Object.assign({}, realConsole, {
    warn: (...a) => warnings.push(a.join(' ')), info: () => {}, error: (...a) => warnings.push(a.join(' ')),
  });

  eval(fs.readFileSync(`${DIR}/detections.js`, 'utf8') + '\n' + fs.readFileSync(`${DIR}/app.js`, 'utf8'));
  return { ids, warnings, log: realConsole.log };
}

let failures = 0;
function check(label, actual, expected) {
  const ok = actual === expected;
  if (!ok) failures++;
  console.log(`   ${ok ? 'PASS' : 'FAIL'}  ${label}  (기대 ${expected}, 실제 ${actual})`);
}

function alertCells(ids) {
  return ids['grid'].children.filter((c) => {
    const v = c.children.find((x) => x.tagName === 'video');
    return v && v.listeners['timeupdate'];
  });
}
const nameOf = (cell) => cell.children.find((x) => x.classList.contains('cell-label')).textContent;

// --- 1) 시간 흐름에 따른 켜짐/꺼짐 -----------------------------------------
function testTimeline(env) {
  const { ids, log } = env;
  const events = JSON.parse(fs.readFileSync(`${DIR}/lab6_events.json`, 'utf8'));
  log('\n[1] 재생 시간에 따른 알림 켜짐/꺼짐');
  for (const cell of alertCells(ids)) {
    const video = cell.children.find((x) => x.tagName === 'video');
    const bbox = cell.children.find((x) => x.classList.contains('bbox-box'));
    const transitions = [];
    let prev = null;
    for (let t = 0; t <= video.duration; t += 0.5) {
      video.currentTime = t; video.fire('timeupdate');
      const state = cell.classList.contains('alert-active');
      if (state !== prev) { transitions.push([t, state]); prev = state; }
    }
    log(`  ${nameOf(cell)}: ` + transitions.map(([t, s]) => `${t.toFixed(1)}초 ${s ? '켜짐' : '꺼짐'}`).join(' → '));
    check('버려진 시각에 켜짐', transitions.length >= 2 && transitions[1][1], true);
    const ev = events.find((e) => e.video && nameOf(cell).startsWith(e.video.split('_')[0])
                                  && e.status === 'DUMPED' && e.landed_sec != null);
    if (ev) check('물건이 놓이기 전엔 안 켜짐', transitions[1][0] >= ev.landed_sec, true);
    check('사라진 시각에 꺼짐', transitions.length >= 3 && !transitions[2][1], true);
    check('박스도 함께 내려감', bbox.classList.contains('visible'), false);

    // 루프: 되감으면 다시 켜져야 한다
    const onAt = transitions[1][0];
    video.currentTime = 0; video.fire('timeupdate');
    video.currentTime = onAt; video.fire('timeupdate');
    check('루프 후 같은 지점에서 재알림', cell.classList.contains('alert-active'), true);
  }
}

// --- 2) 팝업 열기 vs 조치완료 ----------------------------------------------
function testResolve(search, expectReAlert) {
  const env = boot(search);
  const { ids, log } = env;
  return new Promise((done) => setTimeout(() => {
    log(`\n[2] 조치완료 동작 (쿨다운 ${search || '기본 10분'})`);
    const cell = alertCells(ids)[0];
    const video = cell.children.find((x) => x.tagName === 'video');
    const on = () => cell.classList.contains('alert-active');
    const step = (t) => { video.currentTime = t; video.fire('timeupdate'); };

    let onAt = null;
    for (let t = 0; t <= video.duration && onAt === null; t += 0.5) { step(t); if (on()) onAt = t; }
    check('알림 발생', on(), true);
    cell.listeners['click'].forEach((f) => f({}));
    check('칸 클릭(팝업만)으로는 안 꺼짐', on(), true);
    ids['resolve-btn'].listeners['click'].forEach((f) => f({}));
    check('조치완료로 꺼짐', on(), false);
    step(0); step(onAt);
    check(expectReAlert ? '쿨다운 만료 후 재알림' : '쿨다운 중에는 재알림 없음', on(), expectReAlert);
    done();
  }, 50));
}

const env = boot('');
setTimeout(async () => {
  testTimeline(env);
  await testResolve('?realert=0', true);   // 쿨다운 0 → 즉시 재알림
  await testResolve('', false);            // 기본 10분 → 재알림 없음
  console.log(`\n${failures === 0 ? '전체 통과' : failures + '건 실패'}`);
  if (env.warnings.length) env.warnings.forEach((w) => console.log('경고:', w));
  process.exit(failures === 0 ? 0 : 1);
}, 50);
