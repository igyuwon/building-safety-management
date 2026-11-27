#!/usr/bin/env python3
""""서버 모니터링"과 "음성보고서"를 버튼으로 나눠 따로 시연하는 화면.

10_live_report.py 는 한 화면에 세 축(음성 점검 보고 / 24시간 영상·음향 감시 /
출입 감지 기록)을 함께 띄우고, 11_final_report.py 도 세 축을 한 문서에 담는다.
이 서비스의 기능은 사실 두 개다 —
  ① 서버 모니터링 : 지난 24시간의 이상행동(영상) · 이상소음(음향) 감지를 요약
  ② 음성보고서   : 현장 음성 점검 보고를 인식해 점검표를 채우고 보고서를 생성
— 그래서 이 단계는 둘을 화면째 갈라 각각 보여준다.

  out/demo/<영상 이름>/index.html    메인. "서버 모니터링" / "음성보고서" 버튼 두 개
  out/demo/<영상 이름>/monitor.html  ① 24시간 시각표 + 감지 요약(확인 클립 재생). 음성 점검 내용 없음
  out/demo/<영상 이름>/voice.html    ② 점검 영상 + 실시간으로 채워지는 점검표. 24시간 감시 내용 없음
                                     "점검 완료" 버튼은 13_voice_report.py 로 음성 전용 보고서를 만든다

기존 10/11단계 파일은 고치지 않는다 — 세 축을 합친 화면으로 되돌릴 수 있어야
해서다. 데이터는 10단계 build_payload() 를 그대로 불러 쓰므로(STT 이벤트 · 자막
타이밍 · 확인 클립) 합친 화면과 내용이 어긋나지 않고, 화면 템플릿만 이 파일에
따로 둔다. 10단계 화면에서 감시 패널을 걷어낸 것이 voice.html, 감시 패널만
키운 것이 monitor.html 이다.

10단계와 같은 전제가 그대로 적용된다 —
- 실시간 STT 가 아니라 03~06단계 결과를 영상 재생 위치에 맞춰 재생한다.
- 24시간 감시 데이터는 EVIDENCE_CLIPS 에 등록한 확인 클립뿐이다. 없는 감지
  이력을 지어내지 않고, 표시가 없는 시간대를 "이상 없음"이라고 쓰지도 않는다.

사용법:
    python src/12_split_demo.py                          # data/raw/server_check_1001.mp4 기본값
    python src/12_split_demo.py data/raw/S4.mp4 --port 8899
    python src/12_split_demo.py --no-open                # 브라우저 자동 실행 안 함
"""
import argparse
import html
import importlib.util
import json
import webbrowser
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "out/demo"
DEFAULT_PORT = 8879   # 10단계 기본값(8877)과 달라 두 화면을 동시에 띄워 둘 수 있다


def load_module(name: str, rel: str):
    """10/11/13단계 파일은 숫자로 시작해 일반 import 가 안 되므로 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


live = load_module("live_report_10", "src/10_live_report.py")


def build_monitor_data(payload: dict) -> dict:
    """서버 모니터링 화면에 넘길 데이터 — 24시간 창과 감지 기록만 담는다.
    감지 종류별 표기(출입 감지/이상 소음)와 권고 조치 문구는 11단계 보고서가
    쓰던 것(watch_events)을 그대로 가져와, 합친 보고서와 같은 말로 적는다."""
    final = load_module("final_report_11", "src/11_final_report.py")
    window_end = datetime.fromisoformat(payload["day_window"]["window_end_iso"])
    window_start = window_end - timedelta(days=1)

    def stamp(d: datetime) -> str:
        return f"{d:%m/%d} ({final.WEEKDAYS[d.weekday()]}) {d:%H:%M}"

    keep = ("kind", "event", "label", "time_label", "pct", "src", "still", "length",
            "text", "cls", "action", "when_label")
    return {
        "window_label": f"{stamp(window_start)} ~ {stamp(window_end)}",
        "start_hour": payload["day_window"]["start_hour"],
        # watch_events 가 감지 시각순으로 정렬해 준다
        "clips": [{k: row.get(k) for k in keep}
                  for row in final.watch_events(payload, window_end)],
    }


def build_voice_data(payload: dict) -> dict:
    """음성보고서 화면에 넘길 데이터 — 확인 클립 · 24시간 창은 아예 싣지 않는다."""
    keep = ("title", "stem", "video_src", "zones", "items", "segments", "events", "subtitles")
    return {k: payload[k] for k in keep}


FONT = "Arial,'Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif"

# 두 Task 화면 위에 공통으로 붙는 이동 막대. 메인에는 큰 버튼이 따로 있어 붙이지 않는다.
NAV_CSS = """
.nav { height:52px; display:flex; align-items:center; gap:10px; padding:0 20px; background:#0B0E10;
  border-bottom:1px solid #2E363C; }
.nav .brand { margin-right:auto; color:#ECEFF1; font-size:16px; font-weight:700; text-decoration:none; }
.nav .brand small { margin-left:10px; color:#78909C; font-size:13px; font-weight:400; }
.nav .brand:hover small { color:#CFD8DC; }
.nav-btn { display:inline-flex; align-items:center; height:34px; padding:0 20px; border:1px solid #37414A;
  border-radius:17px; color:#B0BEC5; font-size:15px; font-weight:700; text-decoration:none;
  transition:background .15s, color .15s, border-color .15s; }
.nav-btn:hover { color:#fff; border-color:#78909C; }
.nav-btn.monitor.active { background:#1565C0; border-color:#1565C0; color:#fff; }
.nav-btn.voice.active { background:#00897B; border-color:#00897B; color:#fff; }
"""


def nav_html(active: str) -> str:
    def button(key, href, label):
        cls = f"nav-btn {key}" + (" active" if key == active else "")
        return f'<a class="{cls}" href="{href}">{label}</a>'

    return ('<header class="nav">'
            '<a class="brand" href="index.html">서버실 모니터링 서비스<small>← 메인으로</small></a>'
            + button("monitor", "monitor.html", "서버 모니터링")
            + button("voice", "voice.html", "음성보고서")
            + '</header>')


MAIN_TEMPLATE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>서버실 모니터링 서비스</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
  font-family:__FONT__; color:#ECEFF1; background:#111417; }
main { width:min(1080px, 100%); padding:40px 32px; text-align:center; }
.kicker { font-size:13px; letter-spacing:.18em; font-weight:700; color:#78909C; }
h1 { font-size:40px; margin:10px 0 8px; letter-spacing:-.02em; }
.lead { margin:0 0 36px; font-size:18px; color:#90A4AE; }
.choices { display:grid; grid-template-columns:1fr 1fr; gap:22px; }
.choice { display:block; padding:30px 30px 26px; text-align:left; text-decoration:none; color:inherit;
  background:#1B2024; border:1px solid #2E363C; border-top:6px solid #1565C0; border-radius:12px;
  transition:transform .15s, border-color .15s, background .15s; }
.choice.voice { border-top-color:#00897B; }
.choice:hover, .choice:focus-visible { transform:translateY(-3px); background:#20262B; outline:none; }
.choice.monitor:hover, .choice.monitor:focus-visible { border-color:#1565C0; }
.choice.voice:hover, .choice.voice:focus-visible { border-color:#00897B; }
.choice .num { display:block; font-size:13px; font-weight:700; letter-spacing:.14em; color:#64B5F6; }
.choice.voice .num { color:#4DB6AC; }
.choice b { display:block; margin:8px 0 12px; font-size:34px; letter-spacing:-.02em; }
.choice .desc { display:block; font-size:17px; line-height:1.6; color:#CFD8DC; }
.choice em { display:block; margin-top:20px; padding-top:14px; border-top:1px solid #2E363C;
  font-style:normal; font-size:14.5px; color:#90A4AE; }
.choice .go { display:inline-block; margin-top:18px; padding:9px 20px; border-radius:20px;
  background:#1565C0; color:#fff; font-size:15px; font-weight:700; }
.choice.voice .go { background:#00897B; }
@media (max-width:820px) { .choices { grid-template-columns:1fr; } }
</style>
</head>
<body>
<main>
  <div class="kicker">SERVER ROOM MONITORING</div>
  <h1>서버실 모니터링 서비스</h1>
  <p class="lead">시연할 기능을 선택하세요</p>
  <div class="choices">
    <a class="choice monitor" href="monitor.html">
      <span class="num">TASK 1</span>
      <b>서버 모니터링</b>
      <span class="desc">24시간 영상·음향 감시에서 감지된<br>이상행동 · 이상소음을 요약합니다</span>
      <em>__MONITOR_STAT__</em>
      <span class="go">서버 모니터링 보기 →</span>
    </a>
    <a class="choice voice" href="voice.html">
      <span class="num">TASK 2</span>
      <b>음성보고서</b>
      <span class="desc">현장 음성 점검 보고를 인식해<br>점검표를 채우고 보고서를 생성합니다</span>
      <em>__VOICE_STAT__</em>
      <span class="go">음성보고서 보기 →</span>
    </a>
  </div>
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# ① 서버 모니터링 — 10단계 화면의 "24시간 영상·음향 감시" 패널만 한 화면으로 키웠다.
#    "음성 점검" 줄(순회 점검 표시)은 음성보고서 쪽 내용이라 시각표에서 뺐다.
# ---------------------------------------------------------------------------
MONITOR_TEMPLATE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>서버 모니터링 — 24시간 이상행동·이상소음 요약</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; font-family:__FONT__; color:#ECEFF1; background:#111417; }
__NAV_CSS__
.mon { max-width:1440px; margin:0 auto; padding:24px 32px 48px; }
.mon-head { display:flex; align-items:flex-end; justify-content:space-between; gap:20px; margin-bottom:16px; }
h1 { font-size:28px; margin:0 0 4px; }
.sub { color:#90A4AE; font-size:16px; }
.window { text-align:right; font-size:14px; color:#90A4AE; }
.window b { display:block; font-size:18px; color:#ECEFF1; font-variant-numeric:tabular-nums; }

.summary { margin-bottom:14px; padding:14px 18px; border-radius:8px; background:#1B2024; border:1px solid #2E363C; }
.summary.found { background:#16263A; border-color:#2B4A72; }
.summary b { display:block; font-size:20px; }
.summary span { display:block; margin-top:4px; font-size:15px; color:#B0BEC5; }

.tiles { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-bottom:14px; }
.tile { background:#1B2024; border:1px solid #2E363C; border-top:4px solid #78909C; border-radius:8px; padding:12px 16px; }
.tile.behavior { border-top-color:#7E57C2; } .tile.noise { border-top-color:#1E88E5; }
.tile .tag { display:block; font-size:15px; font-weight:700; color:#CFD8DC; }
.tile b { display:block; font-size:38px; line-height:1.25; }
.tile.behavior b { color:#B39DDB; } .tile.noise b { color:#64B5F6; }
.tile b small { font-size:15px; font-weight:400; color:#90A4AE; margin-left:6px; }
.tile em { display:block; font-style:normal; font-size:14px; color:#90A4AE; }

.panel { background:#1B2024; border:1px solid #2E363C; border-radius:8px; padding:16px 18px 14px; margin-bottom:14px; }
.panel h2 { margin:0 0 12px; font-size:18px; }
.panel h2 small { margin-left:8px; font-size:14px; font-weight:400; color:#90A4AE; }
.tl-row { display:flex; align-items:center; gap:12px; margin-bottom:8px; }
.tl-label { flex:0 0 78px; font-size:15px; font-weight:700; color:#CFD8DC; }
.tl-track { flex:1; position:relative; height:38px; border:1px solid #37414A; border-radius:4px;
  background:#232A2F repeating-linear-gradient(90deg, transparent 0, transparent calc(12.5% - 1px),
    #37414A calc(12.5% - 1px), #37414A 12.5%); }
.tl-pin { position:absolute; top:4px; bottom:4px; display:flex; align-items:center; padding:0 13px; cursor:pointer;
  border:0; border-radius:15px; color:#fff; font-size:14px; font-weight:700; font-family:inherit; white-space:nowrap; }
.tl-pin:hover { filter:brightness(1.2); }
.tl-pin.entry, .chip.entry { background:#7E57C2; }
.tl-pin.noise, .chip.noise { background:#1E88E5; }
.tl-axis { position:relative; height:20px; margin-left:90px; font-size:13px; color:#78909C; }
.tl-axis span { position:absolute; top:0; font-variant-numeric:tabular-nums; }

.watch-log { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
.watch-group h3 { margin:0 0 8px; font-size:16px; color:#CFD8DC; }
.watch-group h3 small { margin-left:8px; font-weight:400; color:#90A4AE; }
.watch-card { display:flex; gap:16px; width:100%; padding:10px; margin-bottom:8px; text-align:left; cursor:pointer;
  background:#232A2F; border:1px solid #37414A; border-radius:8px; color:inherit; font-family:inherit; }
.watch-card:hover { border-color:#78909C; }
.thumb { position:relative; flex:0 0 44%; aspect-ratio:16/9; border-radius:5px; overflow:hidden; background:#000; }
.thumb img { width:100%; height:100%; object-fit:cover; display:block; }
.thumb::after { content:"▶"; position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  color:#fff; font-size:30px; background:rgba(0,0,0,.28); }
.watch-card-body { flex:1; min-width:0; font-size:15px; line-height:1.6; }
.chip { display:inline-block; padding:1px 10px; border-radius:11px; color:#fff; font-size:13.5px; font-weight:700; }
.watch-when { margin-left:8px; font-size:16px; font-weight:700; font-variant-numeric:tabular-nums; }
.watch-title { margin-top:4px; font-size:17px; font-weight:700; }
.watch-meta { color:#90A4AE; font-size:13.5px; }
.watch-action { margin-top:8px; padding-top:8px; border-top:1px solid #37414A; font-size:14px; color:#CFD8DC; }
.watch-action i { display:block; font-style:normal; font-size:12.5px; color:#90A4AE; }
.watch-empty { padding:18px 14px; border:1px dashed #37414A; border-radius:8px; color:#78909C; font-size:15px; }
.watch-note { margin-top:8px; color:#78909C; font-size:13px; }

.clip-modal-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.72); display:none;
  align-items:center; justify-content:center; z-index:1000; }
.clip-modal-backdrop.open { display:flex; }
.clip-modal { width:70vw; height:78vh; background:#111; border-radius:10px; overflow:hidden;
  box-shadow:0 16px 48px rgba(0,0,0,.5); display:flex; flex-direction:column; }
.clip-modal-head { display:flex; align-items:center; justify-content:space-between; padding:10px 16px;
  background:#1c1c1c; color:#ECEFF1; font-size:16px; flex:0 0 auto; }
.clip-modal-head button { background:none; border:none; color:#ECEFF1; font-size:24px; cursor:pointer; line-height:1; }
.clip-modal video { flex:1 1 auto; width:100%; min-height:0; background:#000; }
@media (max-width:900px) { .tiles, .watch-log { grid-template-columns:1fr; } }
</style>
</head>
<body>
__NAV__
<main class="mon">
  <div class="mon-head">
    <div>
      <h1>서버 모니터링</h1>
      <div class="sub">24시간 영상·음향 감시 — 이상행동 · 이상소음 요약</div>
    </div>
    <div class="window">감시 구간<b id="watch-window"></b></div>
  </div>

  <div class="summary" id="summary"></div>

  <div class="tiles">
    <div class="tile total"><span class="tag">24시간 감지</span>
      <b><span id="total-count">0</span><small>건</small></b>
      <em id="total-sub"></em></div>
    <div class="tile behavior"><span class="tag">이상행동 · 영상 감시</span>
      <b><span id="video-count">0</span><small>건</small></b>
      <em id="video-sub"></em></div>
    <div class="tile noise"><span class="tag">이상소음 · 음향 감시</span>
      <b><span id="audio-count">0</span><small>건</small></b>
      <em id="audio-sub"></em></div>
  </div>

  <section class="panel">
    <h2>24시간 시각표<small>표시를 누르면 그 시각의 확인 클립이 재생됩니다</small></h2>
    <div class="tl-row"><span class="tl-label">영상 감시</span><div class="tl-track" id="video-track"></div></div>
    <div class="tl-row"><span class="tl-label">음향 감시</span><div class="tl-track" id="audio-track"></div></div>
    <div class="tl-axis" id="tl-axis"></div>
  </section>

  <section class="panel">
    <h2>감지 요약</h2>
    <div class="watch-log" id="watch-log"></div>
    <div class="watch-note">표시가 없는 시간대는 '이상 없음'이 아니라 확보된 확인 클립이 없는 구간입니다.</div>
  </section>
</main>
<div class="clip-modal-backdrop" id="clip-modal-backdrop">
  <div class="clip-modal">
    <div class="clip-modal-head">
      <span id="clip-modal-title"></span>
      <button id="clip-modal-close" aria-label="닫기">×</button>
    </div>
    <video id="clip-modal-video" controls autoplay></video>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
// 시각표와 감지 카드는 실시간으로 뭔가를 탐지해 채우는 게 아니다 — "지난 24시간"
// 기준으로 확보해 둔 확인 클립만 그 시각 위치에 얹어 보여준다.
const GROUPS = [
  {kind: "video", title: "이상행동", watch: "영상 감시", track: "video-track"},
  {kind: "audio", title: "이상소음", watch: "음향 감시", track: "audio-track"},
];
const clips = DATA.clips;   // 감지 시각순
const byKind = kind => clips.filter(c => c.kind === kind);
const $ = id => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
// 시각표 양 끝에 걸린 라벨이 막대 밖으로 삐져나가지 않게 정렬 기준을 바꾼다.
const pinAnchor = pct => pct < 12 ? "translateX(0)" : pct > 88 ? "translateX(-100%)" : "translateX(-50%)";

// ---- 머리말 · 요약 ----
$("watch-window").textContent = DATA.window_label;
const summary = $("summary");
if (clips.length) {
  summary.classList.add("found");
  summary.appendChild(el("b", "",
    `지난 24시간 이상행동 ${byKind("video").length}건 · 이상소음 ${byKind("audio").length}건 감지 — 확인 필요`));
  summary.appendChild(el("span", "", clips.map(c => `${c.when_label} ${c.text}`).join("  /  ")));
} else {
  summary.appendChild(el("b", "", "지난 24시간 감시 구간에 확보된 감지 기록이 없습니다"));
}
$("total-count").textContent = clips.length;
$("total-sub").textContent = `영상 ${byKind("video").length} · 음향 ${byKind("audio").length} · 지난 24시간`;
for (const g of GROUPS) {
  const list = byKind(g.kind);
  $(g.kind + "-count").textContent = list.length;
  $(g.kind + "-sub").textContent = list.length
    ? `최근 ${list[list.length - 1].when_label} · ${list[list.length - 1].text}` : "확보된 기록 없음";
}

// ---- 확인 클립 팝업 ----
const clipBackdrop = $("clip-modal-backdrop");
const clipVideo = $("clip-modal-video");
function openClip(clip) {
  $("clip-modal-title").textContent = `${clip.when_label} · ${clip.label}`;
  clipVideo.src = clip.src;
  clipBackdrop.classList.add("open");
  clipVideo.currentTime = 0;
  clipVideo.play().catch(() => {});
}
function closeClip() {
  clipBackdrop.classList.remove("open");
  clipVideo.pause();
  clipVideo.removeAttribute("src");
  clipVideo.load();
}
$("clip-modal-close").addEventListener("click", closeClip);
clipBackdrop.addEventListener("click", (e) => { if (e.target === clipBackdrop) closeClip(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeClip(); });

// ---- 24시간 시각표 ----
const axis = $("tl-axis");
for (let n = 0; n <= 8; n++) {   // 3시간 간격 눈금
  const tick = el("span", "", String((DATA.start_hour + 3 * n) % 24).padStart(2, "0") + ":00");
  tick.style.left = n * 12.5 + "%";
  tick.style.transform = pinAnchor(n * 12.5);
  axis.appendChild(tick);
}
for (const g of GROUPS) {
  for (const clip of byKind(g.kind)) {
    const pin = el("button", "tl-pin " + clip.cls, `${clip.time_label} ${clip.text}`);
    pin.style.left = clip.pct + "%";
    pin.style.transform = pinAnchor(clip.pct);
    pin.title = `${clip.when_label} ${clip.label} — 클릭하면 확인 클립 재생`;
    pin.addEventListener("click", () => openClip(clip));
    $(g.track).appendChild(pin);
  }
}

// ---- 감지 요약: 이상행동(영상) / 이상소음(음향) 두 묶음 ----
function clipCard(clip, group) {
  const card = el("button", "watch-card");
  const thumb = el("div", "thumb");
  if (clip.still) {
    const img = el("img");
    img.src = clip.still;
    img.alt = clip.label + " 감지 장면";
    thumb.appendChild(img);
  }
  const body = el("div", "watch-card-body");
  const head = el("div");
  head.appendChild(el("span", "chip " + clip.cls, clip.text));
  head.appendChild(el("span", "watch-when", clip.when_label));
  body.appendChild(head);
  body.appendChild(el("div", "watch-title", clip.label));
  body.appendChild(el("div", "watch-meta",
    group.watch + (clip.length ? ` · 클립 ${Math.round(clip.length)}초` : "")));
  const action = el("div", "watch-action");
  action.appendChild(el("i", "", "권고 조치"));
  action.appendChild(document.createTextNode(clip.action));
  body.appendChild(action);
  card.appendChild(thumb);
  card.appendChild(body);
  card.addEventListener("click", () => openClip(clip));
  return card;
}
for (const g of GROUPS) {
  const list = byKind(g.kind);
  const group = el("div", "watch-group");
  const h3 = el("h3", "", `${g.title} · ${g.watch}`);
  h3.appendChild(el("small", "", `${list.length}건`));
  group.appendChild(h3);
  if (list.length) list.forEach(clip => group.appendChild(clipCard(clip, g)));
  else group.appendChild(el("div", "watch-empty", "확보된 확인 클립 없음"));
  $("watch-log").appendChild(group);
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# ② 음성보고서 — 10단계 화면에서 24시간 감시 패널 · 감시/출입 타일을 걷어냈다.
#    영상-자막-점검표 동기화와 "자막 -> 칸" 연결 효과는 10단계와 같은 동작이다.
# ---------------------------------------------------------------------------
VOICE_TEMPLATE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>음성보고서 — __TITLE__</title>
<style>
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin:0; font-family:__FONT__; color:#263238; background:#ECEFF1; }
__NAV_CSS__
.wrap { display:flex; height:calc(100vh - 52px); }
/* 좌우를 따로 스크롤시킨다 — 오른쪽 표를 내려도 영상은 화면에 남는다. */
.left { flex:0 0 62%; background:#111; display:flex; flex-direction:column; padding:20px 24px; overflow-y:auto; }
.stage { margin:auto 0; display:flex; flex-direction:column; gap:10px; }
.video-wrap { position:relative; width:100%; flex:0 0 auto; }
video { width:100%; max-height:calc(100vh - 150px); background:#000; border-radius:6px; display:block; }
.subtitle-overlay { position:absolute; left:0; right:0; bottom:6%; display:flex; justify-content:center; padding:0 5%; pointer-events:none; }
.subtitle-overlay span { display:inline-block; background:rgba(0,0,0,.72); color:#fff; font-size:80px; font-weight:600; padding:8px 18px; border-radius:6px; line-height:1.4; text-align:center; max-width:100%; }
.status { display:flex; align-items:baseline; gap:16px; flex:0 0 auto; }
.hint { color:#90A4AE; font-size:14px; }
.mic { flex:0 0 auto; margin-left:2px; font-size:16px; color:#78909C; transition:color .2s; }
.mic.active { color:#FF5252; font-weight:700; }
.right { flex:1; padding:28px 32px; overflow-y:auto; }
h1 { font-size:28px; margin:0 0 4px; }
.sub { color:#546E7A; font-size:16px; margin-bottom:16px; }

.tiles { display:grid; grid-template-columns:1.5fr 1fr 1fr 1fr; gap:10px; margin-bottom:18px; }
.tile { background:#fff; border:1px solid #D8DEE1; border-top:4px solid #455A64; border-radius:8px; padding:10px 12px; }
.tile.ok { border-top-color:#00897B; } .tile.warn { border-top-color:#F9A825; } .tile.ng { border-top-color:#D32F2F; }
.tile .tag { display:block; font-size:14px; font-weight:700; color:#37474F; }
.tile b { display:block; font-size:32px; line-height:1.25; color:#37474F; }
.tile.ok b { color:#00897B; } .tile.warn b { color:#F9A825; } .tile.ng b { color:#D32F2F; }
.tile b small { font-size:14px; font-weight:400; color:#607D8B; margin-left:5px; }
.tile em { display:block; font-style:normal; font-size:13px; color:#607D8B; }
table { border-collapse:collapse; width:100%; font-size:18px; }
th { background:#00897B; color:#fff; text-align:left; padding:12px 14px; position:sticky; top:0; }
td { border-bottom:1px solid #D8DEE1; padding:12px 14px; background:#fff; }
.state { font-weight:700; }
.state-ok { color:#00897B; } .state-warn { color:#F9A825; } .state-ng { color:#D32F2F; } .state-unfilled { color:#90A4AE; }
.flash { animation: pop .9s ease; }
@keyframes pop { 0% { background:#FFF59D; } 100% { background:transparent; } }
.finish { width:100%; margin:22px 0 40px; padding:14px 18px; border:0; border-radius:8px; cursor:pointer;
  background:#00897B; color:#fff; font-size:17px; font-weight:700; font-family:inherit; transition:background .15s; }
.finish:hover { background:#00695C; }
.finish:disabled { background:#B0BEC5; cursor:default; }
.finish.ready { box-shadow:0 0 0 4px rgba(0,137,123,.22); }
/* ---- 자막 -> 점검표 연결 효과: 판정 칩이 화살표를 따라 해당 칸으로 날아간다 ---- */
#fx-layer { position:fixed; inset:0; width:100vw; height:100vh; pointer-events:none; z-index:900; overflow:visible; }
#fx-layer .fx-line { fill:none; stroke-width:3.5; stroke-linecap:round; filter:drop-shadow(0 0 4px rgba(0,0,0,.35)); }
.fx-chip { position:fixed; left:0; top:0; z-index:901; pointer-events:none; background:#fff; border-radius:8px;
  padding:7px 14px 8px; border-left:6px solid currentColor; box-shadow:0 8px 28px rgba(0,0,0,.4);
  white-space:nowrap; will-change:transform, opacity; }
.fx-chip.ok { color:#00897B; } .fx-chip.warn { color:#F9A825; } .fx-chip.ng { color:#D32F2F; }
.fx-chip .fx-raw { display:block; font-size:14px; color:#546E7A; }
.fx-chip .fx-result { display:block; font-size:18px; font-weight:700; }
.subtitle-overlay span.emit { animation: emit .7s ease-out; }
@keyframes emit { 0% { box-shadow:0 0 0 0 rgba(255,235,59,.95); } 100% { box-shadow:0 0 0 22px rgba(255,235,59,0); } }
td.landed { animation: land .9s ease-out; }
@keyframes land { 0% { background:#FFF59D; box-shadow:inset 0 0 0 3px currentColor; } 100% { background:transparent; box-shadow:inset 0 0 0 0 transparent; } }
</style>
</head>
<body>
__NAV__
<div class="wrap">
  <div class="left">
    <div class="stage">
      <div class="video-wrap">
        <video id="player" controls src="__VIDEO_SRC__"></video>
        <div class="subtitle-overlay" id="subtitle-overlay"></div>
      </div>
      <div class="status">
        <span class="mic" id="mic">● 음성 대기 중</span>
        <span class="hint">재생하면 항목이 발화되는 순간마다 오른쪽 표가 하나씩 실시간으로 채워집니다</span>
      </div>
    </div>
  </div>
  <div class="right">
    <h1>__TITLE__</h1>
    <div class="sub">시나리오 __STEM__ · 음성 점검 보고</div>
    <div class="tiles">
      <div class="tile total"><span class="tag">음성 점검 보고</span>
        <b><span id="voice-count">0</span><small id="voice-total"></small></b>
        <em id="voice-sub">발화 대기 중</em></div>
      <div class="tile ok"><span class="tag">정상</span><b id="ok-count">0</b><em>건</em></div>
      <div class="tile warn"><span class="tag">주의</span><b id="warn-count">0</b><em>건</em></div>
      <div class="tile ng"><span class="tag">이상</span><b id="ng-count">0</b><em>건</em></div>
    </div>
    <table>
      <thead><tr><th>구역</th><th>점검 항목</th><th>상태</th></tr></thead>
      <tbody id="report-body"></tbody>
    </table>
    <button class="finish" id="finish-btn">점검 완료 · 음성 보고서 생성</button>
  </div>
</div>
<svg id="fx-layer" aria-hidden="true">
  <defs>
    <marker id="fx-arrow-ok" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#00897B"/></marker>
    <marker id="fx-arrow-warn" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#F9A825"/></marker>
    <marker id="fx-arrow-ng" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#D32F2F"/></marker>
  </defs>
</svg>
<script>
const DATA = __DATA_JSON__;
const STATE_TEXT = {OK:"정상", WARN:"주의", NG:"이상", UNFILLED:"미보고"};

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

const body = document.getElementById("report-body");
for (const zone of DATA.zones) {
  DATA.items.forEach((item, i) => {
    const tr = document.createElement("tr");
    if (i === 0) {
      const zt = document.createElement("td");
      zt.rowSpan = DATA.items.length;
      zt.textContent = zone.label;
      zt.style.fontWeight = "700";
      tr.appendChild(zt);
    }
    const it = document.createElement("td");
    it.textContent = item.label;
    const st = document.createElement("td");
    st.id = `cell-${zone.key}-${item.key}`;
    st.className = "state state-unfilled";
    st.textContent = "미보고";
    tr.appendChild(it); tr.appendChild(st);
    body.appendChild(tr);
  });
}

const video = document.getElementById("player");
const mic = document.getElementById("mic");
let idx = 0;

// 요약 타일 — 표와 같은 이벤트로 채워지므로 재생을 따라 올라간다.
const filled = new Map();   // "구역-항목" -> 최종 상태
const voiceTotal = DATA.zones.length * DATA.items.length;
document.getElementById("voice-total").textContent = `/ ${voiceTotal} 항목`;
function updateTiles() {
  const n = {OK: 0, WARN: 0, NG: 0};
  for (const state of filled.values()) n[state]++;
  document.getElementById("voice-count").textContent = filled.size;
  document.getElementById("voice-sub").textContent = filled.size
    ? `미보고 ${voiceTotal - filled.size}건 남음` : "발화 대기 중";
  document.getElementById("ok-count").textContent = n.OK;
  document.getElementById("warn-count").textContent = n.WARN;
  document.getElementById("ng-count").textContent = n.NG;
}

function resetView() {
  for (const zone of DATA.zones) {
    for (const item of DATA.items) {
      const st = document.getElementById(`cell-${zone.key}-${item.key}`);
      st.className = "state state-unfilled";
      st.textContent = "미보고";
    }
  }
  filled.clear();
  updateTiles();
  // 날아가던 칩/화살표를 치우고, 아직 도착 전인 칩이 칸을 채우지 못하게 세대를 올린다.
  fxGen++;
  document.querySelectorAll(".fx-chip").forEach(n => n.remove());
  fxLayer.querySelectorAll(".fx-line").forEach(n => n.remove());
}

// 발화에 수치가 있으면("온도 2도 높습니다") 상태 옆에 같이 띄운다.
const resultText = ev => STATE_TEXT[ev.state] + (ev.measure ? ` (${ev.measure.label})` : "");

function setCell(ev, st, flashClass) {
  st.className = "state state-" + ev.state.toLowerCase() + " " + flashClass;
  st.textContent = resultText(ev);
  setTimeout(() => st.classList.remove(flashClass), 900);
  filled.set(`${ev.zone}-${ev.key}`, ev.state);
  updateTiles();
}

// animate=true 면 자막에서 칸으로 날아가는 효과를 거쳐 채우고, 아니면 즉시 채운다.
function applyEvent(ev, animate) {
  if (ev.source === "unmatched") return;
  const st = document.getElementById(`cell-${ev.zone}-${ev.key}`);
  if (!st) return;
  if (animate && !reduceMotion) flyEvent(ev, st);
  else setCell(ev, st, "flash");
}

const subtitleEl = document.getElementById("subtitle-overlay");
let shownCue = null;
function updateSubtitle(t) {
  const cue = DATA.subtitles.find(c => t >= c.start && t < c.end) || null;
  if (cue === shownCue) return;   // 프레임마다 호출되므로 바뀔 때만 DOM 을 건드린다
  shownCue = cue;
  subtitleEl.textContent = "";
  if (cue) {
    const span = document.createElement("span");
    span.textContent = cue.text;
    subtitleEl.appendChild(span);
  }
}

// ---- 자막 -> 점검표 연결 효과 ----
// 항목 이벤트가 생기면 자막(발화) 자리에서 판정 칩이 떠올라, 먼저 그려지는
// 화살표를 따라 점검표의 해당 칸으로 날아가고 도착하는 순간 칸이 바뀐다.
// 재생 중 "방금" 생긴 이벤트에만 쓴다 — 탐색(seek)으로 한꺼번에 따라잡는
// 이벤트까지 날리면 화면이 칩으로 뒤덮이므로 그때는 즉시 채운다.
const FX_COLOR = {OK: "#00897B", WARN: "#F9A825", NG: "#D32F2F"};
const FX_FRESH_SEC = 0.6;   // 이벤트 시각과 재생 위치 차이가 이 안이면 "방금"으로 본다
const fxLayer = document.getElementById("fx-layer");
const rightPane = document.querySelector(".right");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const zoneLabel = Object.fromEntries(DATA.zones.map(z => [z.key, z.label]));
const itemLabel = Object.fromEntries(DATA.items.map(i => [i.key, i.label]));
let fxGen = 0;              // resetView 때마다 올라간다 — 이전 세대 칩은 도착해도 칸을 안 바꾼다

function fxSource() {
  // 자막이 떠 있으면 자막 박스 위쪽 가운데, 없으면 영상 아래쪽에서 출발한다.
  const span = subtitleEl.querySelector("span");
  const r = (span || video).getBoundingClientRect();
  return {x: r.left + r.width / 2, y: span ? r.top : r.top + r.height * 0.8, span};
}

function bezierAt(p0, p1, p2, p3, t) {
  const u = 1 - t;
  return {
    x: u*u*u*p0.x + 3*u*u*t*p1.x + 3*u*t*t*p2.x + t*t*t*p3.x,
    y: u*u*u*p0.y + 3*u*u*t*p1.y + 3*u*t*t*p2.y + t*t*t*p3.y,
  };
}

async function flyEvent(ev, cell) {
  const gen = fxGen;
  // 칸이 오른쪽 패널에서 안 보이면 먼저 그 칸으로 스크롤해 둔다.
  const pane = rightPane.getBoundingClientRect(), before = cell.getBoundingClientRect();
  if (before.top < pane.top + 70 || before.bottom > pane.bottom - 10) {
    cell.scrollIntoView({block: "center", behavior: "smooth"});
    await new Promise(r => setTimeout(r, 380));
    if (gen !== fxGen) return;
  }
  const src = fxSource();
  const box = cell.getBoundingClientRect();
  const dst = {x: box.left + 10, y: box.top + box.height / 2};
  const c1 = {x: src.x + (dst.x - src.x) * 0.35, y: Math.min(src.y, dst.y) - 150};
  const c2 = {x: dst.x - 180, y: dst.y};

  // 1) 자막이 "방출"하듯 한 번 번쩍인다.
  if (src.span) {
    src.span.classList.remove("emit"); void src.span.offsetWidth; src.span.classList.add("emit");
  }
  // 2) 자막 -> 칸 화살표를 그린다. 화살촉은 선이 다 그려진 뒤에 붙인다.
  const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
  line.setAttribute("class", "fx-line");
  line.setAttribute("d", `M${src.x},${src.y} C${c1.x},${c1.y} ${c2.x},${c2.y} ${dst.x},${dst.y}`);
  line.setAttribute("stroke", FX_COLOR[ev.state]);
  fxLayer.appendChild(line);
  const len = line.getTotalLength();
  line.style.strokeDasharray = len;
  line.animate([{strokeDashoffset: len}, {strokeDashoffset: 0}],
               {duration: 450, easing: "ease-out", fill: "both"})
      .finished.then(() => line.setAttribute("marker-end", `url(#fx-arrow-${ev.state.toLowerCase()})`))
      .catch(() => {});
  // 3) 발화 원문 + 판정 결과 칩이 화살표를 따라 날아간다.
  const chip = el("div", "fx-chip " + ev.state.toLowerCase());
  chip.appendChild(el("span", "fx-raw", `“${ev.evidence || ev.raw}”`));
  chip.appendChild(el("span", "fx-result", `${zoneLabel[ev.zone]} ${itemLabel[ev.key]} → ${resultText(ev)}`));
  document.body.appendChild(chip);
  const w = chip.offsetWidth, h = chip.offsetHeight;
  const frames = [];
  for (let i = 0; i <= 20; i++) {
    const k = i / 20, p = bezierAt(src, c1, c2, dst, k);
    // 읽을 수 있게 대부분 구간은 원래 크기로 날고, 칸에 닿기 직전에만 줄어든다.
    const scale = k < 0.7 ? 1 : 1 - (k - 0.7) / 0.3 * 0.45;
    frames.push({transform: `translate(${p.x - w / 2}px, ${p.y - h / 2}px) scale(${scale})`,
                 opacity: k < 0.85 ? 1 : 1 - (k - 0.85) / 0.15 * 0.8});
  }
  await chip.animate(frames, {duration: 1100, delay: 250, easing: "cubic-bezier(.45,0,.3,1)", fill: "both"})
    .finished.catch(() => {});
  chip.remove();
  line.animate([{opacity: 1}, {opacity: 0}], {duration: 500, delay: 200, fill: "forwards"})
    .finished.then(() => line.remove()).catch(() => line.remove());
  // 4) 도착 — 칸이 바뀌며 테두리가 번쩍인다.
  if (gen === fxGen) setCell(ev, cell, "landed");
}

function sync(t) {
  while (idx < DATA.events.length && DATA.events[idx].t <= t) {
    const ev = DATA.events[idx];
    applyEvent(ev, !video.paused && t - ev.t < FX_FRESH_SEC);
    idx++;
  }
  const active = DATA.segments.some(s => t >= s.start && t < s.end);
  mic.textContent = active ? "🔴 음성 감지 중..." : "● 음성 대기 중";
  mic.className = active ? "mic active" : "mic";
  updateSubtitle(t);
}

// timeupdate 는 초당 4회 남짓(250ms 간격)으로만 올라와서, 자막 계산이 정확해도
// 화면에 뜨는 건 그만큼 늦는다. 프레임 단위로 재생 위치를 읽어 갱신한다.
// requestVideoFrameCallback 은 "실제로 화면에 그려진 프레임"의 시각
// (meta.mediaTime)을 주므로 currentTime 보다 정확하다 — 없는 브라우저에서는
// requestAnimationFrame 으로 떨어뜨린다.
const schedule = video.requestVideoFrameCallback
  ? () => video.requestVideoFrameCallback((_, meta) => { sync(meta.mediaTime); schedule(); })
  : () => requestAnimationFrame(() => { sync(video.currentTime); schedule(); });
schedule();
video.addEventListener("seeked", () => { resetView(); idx = 0; shownCue = null; sync(video.currentTime); });

// ---- 점검 완료 -> 13단계 음성 전용 보고서 ----
const FINISH_TEXT = "점검 완료 · 음성 보고서 생성";
const finishBtn = document.getElementById("finish-btn");
video.addEventListener("ended", () => finishBtn.classList.add("ready"));
finishBtn.addEventListener("click", async () => {
  finishBtn.disabled = true;
  finishBtn.textContent = "보고서 생성 중...";
  try {
    const res = await fetch("/__voice_report", {method: "POST"});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    window.open(data.url, "_blank");
    finishBtn.textContent = FINISH_TEXT;
  } catch (e) {
    finishBtn.textContent = "보고서 생성 실패 — " + e.message;
  }
  finishBtn.disabled = false;
});
</script>
</body>
</html>
"""


def render(template: str, data: dict = None, **values) -> str:
    """__이름__ 자리표시자를 채운다. 데이터 JSON 은 맨 마지막에 넣는다 — 먼저
    넣으면 발화 원문 안에 우연히 든 자리표시자 문자열까지 바뀔 수 있다."""
    text = template.replace("__NAV_CSS__", NAV_CSS).replace("__FONT__", FONT)
    for key, value in values.items():
        text = text.replace(f"__{key}__", value)
    if data is not None:
        # "</" 를 그대로 두면 데이터 속 "</script>" 가 스크립트 블록을 끊는다
        text = text.replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    return text


def write_pages(payload: dict) -> dict:
    """메인 · 서버 모니터링 · 음성보고서 세 페이지를 out/demo/<영상 이름>/ 에 쓴다.
    영상별로 폴더를 갈라, 다른 영상으로 서버를 하나 더 띄워도 서로 덮어쓰지 않는다."""
    out_dir = OUT_DIR / payload["stem"]
    monitor = build_monitor_data(payload)
    kinds = [c["kind"] for c in monitor["clips"]]
    pages = {
        "index.html": render(
            MAIN_TEMPLATE,
            MONITOR_STAT=(f'지난 24시간 감지 {len(kinds)}건 · 영상 {kinds.count("video")}'
                          f' · 음향 {kinds.count("audio")}'),
            VOICE_STAT=(f'{len(payload["zones"])}개 구역 × {len(payload["items"])}개 항목'
                        f' · 시나리오 {html.escape(payload["stem"])}')),
        "monitor.html": render(MONITOR_TEMPLATE, monitor, NAV=nav_html("monitor")),
        "voice.html": render(
            VOICE_TEMPLATE, build_voice_data(payload), NAV=nav_html("voice"),
            TITLE=html.escape(payload["title"]), STEM=html.escape(payload["stem"]),
            VIDEO_SRC=html.escape(payload["video_src"], quote=True)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return {name: out_dir / name for name in pages}


class DemoHandler(live.RangeRequestHandler):
    """정적 파일 · 영상 Range 처리는 10단계 핸들러 그대로 쓰고, 루트 접속과
    보고서 생성 요청만 바꾼다. 하위 클래스라 여기서 바꾸는 클래스 속성
    (payload 등)은 10단계 핸들러에 영향을 주지 않는다."""
    home_url: str = "/"

    def do_GET(self):
        if self.path.split("?", 1)[0] in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", self.home_url)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/__voice_report":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            # 요청 때마다 불러온다 — 13단계를 고친 뒤 서버를 다시 띄우지 않아도 반영된다
            out = load_module("voice_report_13", "src/13_voice_report.py").write_report(
                self.payload, self.schema_title, self.schema_form_id)
            body = {"url": "/" + str(out.relative_to(ROOT)).replace("\\", "/")}
            print(f"[demo] 음성 점검 보고서 생성 -> {out.relative_to(ROOT)}")
            status = HTTPStatus.OK
        except Exception as exc:
            body, status = {"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="data/raw/server_check_1001.mp4")
    ap.add_argument("--schema", default=None,
                    help="생략 시 S1~S5 는 3-rack 스키마, 그 외에는 4-rack 스키마를 자동 선택")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-open", action="store_true", help="브라우저 자동 실행 안 함")
    args = ap.parse_args()

    video_path = ROOT / args.video  # .resolve() 를 쓰지 않는다 (10단계와 같은 이유 —
    # 심볼릭 링크를 따라가면 stem 이 ASCII 이름이 아니라 원본의 한글 이름이 된다)
    if not video_path.exists():
        raise SystemExit(f"[demo] 영상을 찾을 수 없습니다: {video_path}")

    if args.schema:
        schema_path = ROOT / args.schema
    else:
        default = "config/checklist_schema_3rack.yaml" if video_path.stem in live.THREE_RACK_SCENARIOS \
            else "config/checklist_schema.yaml"
        schema_path = ROOT / default

    payload = live.build_payload(video_path, schema_path)
    pages = write_pages(payload)
    print(f"[demo] 음성 점검 이벤트 {len(payload['events'])}개 · 감시 확인 클립 "
          f"{len(payload['evidence_clips'])}개 로드 완료 ({payload['stem']})")
    for path in pages.values():
        print(f"[demo] 페이지 생성 -> {path.relative_to(ROOT)}")

    DemoHandler.root = ROOT
    DemoHandler.payload = payload
    DemoHandler.schema_title = payload["title"].replace("일지", "보고서")
    DemoHandler.schema_form_id = payload["form_id"]
    DemoHandler.home_url = "/" + str(pages["index.html"].relative_to(ROOT)).replace("\\", "/")
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    except OSError as exc:
        raise SystemExit(f"[demo] 포트 {args.port} 를 열 수 없습니다 ({exc}). "
                         f"--port 로 다른 포트를 지정하세요.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[demo] 서버 시작 -> {url}  (Ctrl-C 로 종료)")
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] 종료")
