#!/usr/bin/env python3
"""10단계 실시간 점검 화면의 결과를 결재 양식을 갖춘 최종 점검 보고서로 낸다.

10_live_report.py 는 "점검이 진행되는 모습"을 보여주는 화면이라 그대로는 보고
문서가 되지 않는다 — 누가 언제 점검했고, 어떤 항목이 왜 이상이며, 누가 무엇을
언제까지 조치해야 하는지가 없다. 이 단계는 같은 데이터(10단계가 만드는 payload)
에서 결재란 · 점검 개요 · 조치 요청 · 서명란을 갖춘 A4 보고서를 만든다.

보고서는 세 축을 같은 비중으로 다룬다 — ① 음성 점검 보고(STT 로 채운 점검표),
② 24시간 영상·음향 감시(전날 10:00 ~ 당일 10:00 시각표와 감지 장면),
③ 출입 감지 기록(인가 여부를 현장에서 기재하는 대장). ②③의 원천은 10단계의
EVIDENCE_CLIPS(그 시각에 확보해 둔 확인 클립)뿐이다 — 클립이 없는 시간대를
"이상 없음"으로 적지 않고, 없는 감지 기록을 지어내지도 않는다.

확인시각은 "영상이 끝나는 시점 = 당일 10:00"이라는 10단계와 동일한 가정 위에서
각 항목의 발화 시각을 벽시계 시각으로 환산한 값이다(추정치인 이유는 10단계
모듈 docstring 주의 2 참고).

담당자 · 점검 장소 등 현장 정보는 REPORT_META 의 시연용 기본값이며 CLI 옵션으로
바꿀 수 있다.

사용법:
    python src/11_final_report.py                              # data/raw/server_check_1001.mp4
    python src/11_final_report.py data/raw/S4.mp4 --open
    python src/11_final_report.py --inspector "김현우 (인프라운영팀 주임)"
"""
import argparse
import html
import importlib.util
import os
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STATE_TEXT = {"OK": "정상", "WARN": "주의", "NG": "이상", "UNFILLED": "미보고"}
STATE_CLASS = {"OK": "ok", "WARN": "warn", "NG": "ng", "UNFILLED": "unfilled"}

# 시연용 기본값 — 실제 운영에서는 조직 정보로 바꿔 쓴다.
REPORT_META = {
    "site": "본사 데이터센터 3층 A-Zone 서버실",
    "team": "인프라운영팀",
    "inspector": "김현우 (인프라운영팀 주임)",
    "reviewer": "박정수 (인프라운영팀 팀장)",
    "approver": "이상민 (IT인프라실 실장)",
    "inspection_type": "일일 정기 점검 (현장 순회 · 음성 보고)",
    "method": "현장 순회 촬영 → 잡음 제거 → 음성인식(STT) → 규칙 기반 점검 항목 자동 분류",
    "surveillance": "서버실 영상 · 음향 24시간 상시 감시, 출입 감지 기록",
}

# 24시간 감시 기록(10단계 EVIDENCE_CLIPS)의 감지 종류별 표기와 권고 조치.
# event 가 없거나 모르는 값이면 kind(영상/음향)로 떨어뜨린다.
WATCH_EVENT = {
    "entry": {"text": "출입 감지", "cls": "entry",
              "action": "출입 대장 · 출입통제 기록과 대조해 인가 출입 여부 확인"},
    "noise": {"text": "이상 소음", "cls": "noise",
              "action": "감지 시각 전후 장비 상태 확인, 소음 발생원(팬 · 전원 모듈) 점검"},
}
WATCH_FALLBACK = {
    "video": {"text": "영상 이상", "cls": "entry", "action": "감지 장면 확인 후 현장 재점검"},
    "audio": {"text": "음향 이상", "cls": "noise", "action": "감지 구간 청취 후 현장 재점검"},
}
KIND_TEXT = {"video": "영상", "audio": "음향"}
WEEKDAYS = "월화수목금토일"

# 상태가 정상이 아닌 항목에 붙일 권고 조치. 프로토타입 수준의 일반적인 문구다.
ACTION_GUIDE = {
    "power_led": {
        "WARN": "전원 LED 점멸 상태 재확인, 전원 모듈 이중화 여부 점검",
        "NG": "PDU · 전원 모듈 계통 긴급 점검, 이중화 전원 절체 확인",
    },
    "fan_noise": {
        "WARN": "팬 회전수 · 베어링 소음 경과 관찰, 교체 주기 확인",
        "NG": "팬 모듈 교체 검토, 랙 내부 온도 연동 감시 강화",
    },
    "rack_temp": {
        "WARN": "공조 설정 온도 확인, 랙 전·후면 흡배기 차폐 여부 점검",
        "NG": "냉각 계통 긴급 점검, 고부하 장비 부하 분산 검토",
    },
    "cable": {
        "WARN": "배선 정리 및 라벨링 보완",
        "NG": "케이블 재정리 작업 요청, 흡기구 차폐 여부 확인",
    },
    "leak": {
        "WARN": "결로 발생 지점 주기 관찰",
        "NG": "누수 지점 차단, 시설팀 합동 점검 및 하부 장비 이설 검토",
    },
}
DEFAULT_ACTION = {
    "WARN": "현장 재확인 후 경과 관찰",
    "NG": "담당자 현장 확인 및 긴급 조치",
    "UNFILLED": "점검 누락 — 차기 순회 시 우선 재점검",
}
DUE_TEXT = {"NG": "당일 내", "WARN": "3영업일 이내", "UNFILLED": "차기 점검 시"}


def load_live_module():
    """10_live_report.py 는 숫자로 시작해 일반 import 가 안 되므로 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location(
        "live_report_10", ROOT / "src/10_live_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collapse_events(payload: dict) -> dict:
    """이벤트 스트림에서 구역·항목별 최종 상태를 뽑는다 — 같은 항목이 여러 번
    발화되면 마지막 발화가 최종 보고 값이다(10단계 화면 표시와 동일)."""
    slots = {z["key"]: {i["key"]: {"state": "UNFILLED", "raw": "", "t": None, "source": None,
                                   "measure": None}
                        for i in payload["items"]}
             for z in payload["zones"]}
    for ev in payload["events"]:
        if ev["source"] == "unmatched" or ev["key"] is None:
            continue
        zone = slots.get(ev["zone"])
        if zone is None or ev["key"] not in zone:
            continue
        # evidence 는 상태 판정에 실제로 쓰인 절 범위다 — 절이 콤마로 잘게 쪼개진
        # 발화("3번 서버 온도, 이상, 있습니다")에서 raw 만 쓰면 근거가 "3번 서버
        # 온도"로만 남아 왜 이상 판정인지 보이지 않는다.
        zone[ev["key"]] = {"state": ev["state"], "raw": ev.get("evidence") or ev["raw"],
                           "t": ev["t"], "source": ev["source"], "measure": ev.get("measure")}
    return slots


def clock_at(window_end: datetime, duration: float, t) -> str:
    """재생 위치(초)를 "영상 끝 = 당일 10:00" 가정의 벽시계 시각으로 바꾼다."""
    if t is None:
        return "—"
    return (window_end - timedelta(seconds=duration - t)).strftime("%H:%M:%S")


def esc(v) -> str:
    return html.escape(str(v), quote=True)


def summary_counts(slots: dict) -> dict:
    counts = {"OK": 0, "WARN": 0, "NG": 0, "UNFILLED": 0}
    for items in slots.values():
        for s in items.values():
            counts[s["state"]] += 1
    return counts


def overall_verdict(counts: dict) -> tuple:
    if counts["NG"]:
        return "NG", f"이상 {counts['NG']}건 — 조치 필요"
    if counts["WARN"]:
        return "WARN", f"주의 {counts['WARN']}건 — 경과 관찰"
    if counts["UNFILLED"]:
        return "UNFILLED", "점검 누락 항목 있음 — 재점검 필요"
    return "OK", "전 항목 정상"


def watch_events(payload: dict, window_end: datetime) -> list:
    """확인 클립을 감지 시각순 감시 기록으로 바꾼다. pct 는 24시간 창(전날 같은
    시각 = 0%) 안의 위치라, 그대로 날짜가 붙은 감지 일시로 환산된다."""
    window_start = window_end - timedelta(days=1)
    rows = []
    for c in payload.get("evidence_clips", []):
        info = WATCH_EVENT.get(c.get("event")) or WATCH_FALLBACK[c["kind"]]
        when = window_start + timedelta(hours=c["pct"] / 100 * 24)
        rows.append({**c, **info, "when": when,
                     "when_label": f"{when:%m/%d} ({WEEKDAYS[when.weekday()]}) {when:%H:%M}"})
    return sorted(rows, key=lambda r: r["when"])


def pin_anchor(pct: float) -> str:
    """시각표 양 끝에 걸린 라벨이 막대 밖으로 삐져나가지 않게 정렬 기준을 바꾼다."""
    if pct < 12:
        return "translateX(0)"
    if pct > 88:
        return "translateX(-100%)"
    return "translateX(-50%)"


def clip_assets(payload: dict, out_dir: Path) -> dict:
    """확인 클립과 그 정지 화면(10단계 clip_still 이 뽑아 둔 가운데 프레임)의
    경로를 보고서 파일 기준 상대 경로로 바꾼다 — payload 의 경로는 10단계 서버
    루트 기준("/data/raw/...")이라, 보고서를 파일로 직접 열면 깨지기 때문이다.

    정지 화면은 인쇄본에 쓴다 — 종이에서는 영상이 재생되지 않으므로 감지 장면이
    한 장이라도 남아야 한다. 10단계가 못 뽑았으면(None) 링크만 남긴다."""
    def rel(url):
        return os.path.relpath(ROOT / url.lstrip("/"), out_dir).replace("\\", "/")

    return {c["src"]: {"href": rel(c["src"]),
                       "still": rel(c["still"]) if c.get("still") else None,
                       "length": c.get("length")}
            for c in payload.get("evidence_clips", [])}


def render_html(payload: dict, meta: dict, assets: dict = None) -> str:
    assets = assets or {}
    slots = collapse_events(payload)
    counts = summary_counts(slots)
    verdict_state, verdict_text = overall_verdict(counts)
    window_end = datetime.fromisoformat(payload["day_window"]["window_end_iso"])
    window_start = window_end - timedelta(days=1)
    duration = payload["duration"]
    total = len(payload["zones"]) * len(payload["items"])

    doc_id = f"SRV-{window_end:%Y%m%d}-{payload['stem'].upper()}"
    weekday = WEEKDAYS[window_end.weekday()]
    window_label = (f"{window_start:%m/%d} ({WEEKDAYS[window_start.weekday()]}) {window_start:%H:%M}"
                    f" ~ {window_end:%m/%d} ({weekday}) {window_end:%H:%M}")

    # --- 24시간 영상·음향 감시 ---
    watch = watch_events(payload, window_end)
    entries = [w for w in watch if w.get("event") == "entry"]
    kind_counts = {k: sum(1 for w in watch if w["kind"] == k) for k in KIND_TEXT}

    def pins(kind):
        return "".join(
            f'<div class="tl-pin {w["cls"]}" style="left:{w["pct"]}%;transform:{pin_anchor(w["pct"])}">'
            f'{w["when"]:%H:%M} {esc(w["text"])}</div>'
            for w in watch if w["kind"] == kind)

    # 3시간 간격 눈금 9개(0% ~ 100%). 양 끝 라벨은 pin_anchor 로 안쪽에 붙인다.
    ticks = "".join(
        f'<span style="left:{n * 12.5}%;transform:{pin_anchor(n * 12.5)}">'
        f'{(window_start + timedelta(hours=3 * n)):%H:%M}</span>'
        for n in range(9))
    timeline = f"""<div class="tl">
    <div class="tl-cap">감시 구간 <b>{window_label}</b> · 24시간</div>
    <div class="tl-row"><span class="tl-label">영상 감시</span><div class="tl-track">{pins("video")}</div></div>
    <div class="tl-row"><span class="tl-label">음향 감시</span><div class="tl-track">{pins("audio")}</div></div>
    <div class="tl-row"><span class="tl-label">음성 점검</span><div class="tl-track">
      <div class="tl-pin inspect" style="left:100%;transform:translateX(-100%)">{window_end:%H:%M} 순회 점검</div></div></div>
    <div class="tl-axis">{ticks}</div>
  </div>"""

    clip_cards = []
    for w in watch:
        a = assets.get(w["src"], {})
        href = esc(a.get("href") or w["src"])
        if a.get("still"):
            media = (f'<video class="screen" controls preload="none" poster="{esc(a["still"])}" src="{href}"></video>'
                     f'<img class="print" src="{esc(a["still"])}" alt="{esc(w["label"])} 감지 장면">')
        else:
            media = f'<video controls preload="metadata" src="{href}"></video>'
        length = f' · 클립 {a["length"]:.0f}초' if a.get("length") else ""
        clip_cards.append(
            f'<div class="clip">{media}<div class="clip-body">'
            f'<div><span class="chip {w["cls"]}">{esc(w["text"])}</span>'
            f'<b class="clip-when">{w["when_label"]}</b></div>'
            f'<div>{esc(w["label"])}</div>'
            f'<div class="clip-meta">{KIND_TEXT[w["kind"]]} 감시{length} · {esc(w["src"].lstrip("/"))}</div>'
            f'</div></div>')
    clip_block = (f'<div class="clips">{"".join(clip_cards)}</div>' if clip_cards else
                  '<p class="none">지난 24시간 감시 구간에 첨부된 감지 기록이 없습니다.</p>')

    # --- 출입 감지 기록 ---
    entry_rows = "".join(
        f'<tr><td class="center">{n}</td><td class="nowrap">{w["when_label"]}</td>'
        f'<td>{esc(meta["site"])}</td><td class="center">{KIND_TEXT[w["kind"]]}</td>'
        f'<td>{esc(w["label"])}</td>'
        f'<td class="center nowrap">□ 인가 &nbsp;□ 미인가</td><td></td></tr>'
        for n, w in enumerate(entries, 1))
    entry_table = (
        f'<table class="grid"><thead><tr><th style="width:34px">No</th>'
        f'<th style="width:114px">감지 일시</th><th>장소</th><th style="width:78px">감지 수단</th>'
        f'<th>감지 내용</th><th style="width:114px">인가 여부</th>'
        f'<th style="width:62px">확인자</th></tr></thead>'
        f'<tbody>{entry_rows}</tbody></table>'
        f'<div class="note">인가 여부 · 확인자는 출입 대장과 대조한 뒤 현장에서 기재합니다. '
        f'감지 장면은 3항의 확인 클립을 참조하십시오.</div>'
        if entry_rows else
        '<p class="none">지난 24시간 감시 구간에 기록된 출입 감지가 없습니다.</p>')

    watch_breakdown = " / ".join(f'{esc(w["text"])} {w["when"]:%m/%d %H:%M}' for w in watch)
    watch_verdict = (
        f'<div class="verdict watch">24시간 감시 · 감지 {len(watch)}건 — 확인 필요'
        f'<span>{watch_breakdown} · 감시 구간 {window_label}</span></div>'
        if watch else
        f'<div class="verdict unfilled">24시간 감시 · 첨부된 감지 기록 없음'
        f'<span>감시 구간 {window_label}</span></div>')
    last_entry = f'최근 {entries[-1]["when_label"]}' if entries else "기록된 출입 감지 없음"
    pillars = f"""<div class="pillars">
    <div class="pillar voice"><span class="tag">음성 점검 보고</span>
      <b>{total}<small>개 항목</small></b>
      <span class="sub">정상 {counts['OK']} · 주의 {counts['WARN']} · 이상 {counts['NG']} · 미보고 {counts['UNFILLED']}</span></div>
    <div class="pillar watch"><span class="tag">24시간 영상·음향 감시</span>
      <b>{len(watch)}<small>건 감지</small></b>
      <span class="sub">영상 {kind_counts['video']} · 음향 {kind_counts['audio']} · 지난 24시간</span></div>
    <div class="pillar entry"><span class="tag">출입 감지 기록</span>
      <b>{len(entries)}<small>건</small></b>
      <span class="sub">{last_entry}</span></div>
  </div>"""

    # --- 세부 점검 결과 ---
    detail_rows = []
    for zone in payload["zones"]:
        for n, item in enumerate(payload["items"]):
            s = slots[zone["key"]][item["key"]]
            zone_cell = (f'<td rowspan="{len(payload["items"])}" class="zone">{esc(zone["label"])}</td>'
                         if n == 0 else "")
            badge = ('<span class="llm">SLM 보완</span>' if s["source"] == "llm" else "")
            detail_rows.append(
                f'<tr>{zone_cell}'
                f'<td>{esc(item["label"])}</td>'
                f'<td class="st {STATE_CLASS[s["state"]]}">{STATE_TEXT[s["state"]]}</td>'
                f'<td class="clock">{clock_at(window_end, duration, s["t"])}</td>'
                f'<td class="measure">{esc(s["measure"]["label"]) if s["measure"] else "—"}</td>'
                f'<td class="raw">{esc(s["raw"]) or "—"}{badge}</td></tr>')

    # --- 정량 보고 수치 (예: 발열 상태 "온도 2도 높습니다" -> +2℃) ---
    measure_blocks = []
    for item in payload["items"]:
        reported = [(zone, slots[zone["key"]][item["key"]]) for zone in payload["zones"]]
        values = [abs(s["measure"]["value"]) for _, s in reported if s["measure"]]
        if not values:
            continue
        scale = max(values) or 1
        rows = []
        for zone, s in reported:
            m = s["measure"]
            if m:
                width = abs(m["value"]) / scale * 100
                bar = (f'<div class="mbar"><i class="{STATE_CLASS[s["state"]]}" style="width:{width:.1f}%"></i></div>'
                       f'<b class="{STATE_CLASS[s["state"]]}">{esc(m["label"])}</b>')
            else:
                # 수치 없이 상태만 보고된 구역 — 0 으로 그리지 않고 상태어만 적는다
                bar = (f'<div class="mbar"></div>'
                       f'<b class="{STATE_CLASS[s["state"]]}">{STATE_TEXT[s["state"]]}</b>')
            rows.append(f'<div class="mrow"><span>{esc(zone["label"])}</span>{bar}</div>')
        basis = "기준 대비 편차" if any(s["measure"]["delta"] for _, s in reported if s["measure"]) else "보고값"
        limit = payload.get("measure_ng", {}).get(item["key"])
        rule = f" · +{limit}℃ 이상은 '이상' 판정" if limit is not None else ""
        measure_blocks.append(
            f'<div class="mchart"><div class="mhead">{esc(item["label"])} · 구역별 보고 수치 '
            f'<small>({basis}, 점검자 음성 보고 기준{rule})</small></div>{"".join(rows)}</div>')
    measure_block = "".join(measure_blocks)

    # --- 조치 요청 ---
    action_rows = []
    for zone in payload["zones"]:
        for item in payload["items"]:
            s = slots[zone["key"]][item["key"]]
            if s["state"] == "OK":
                continue
            action = ACTION_GUIDE.get(item["key"], {}).get(s["state"]) or DEFAULT_ACTION[s["state"]]
            if s["measure"]:
                basis = "기준 대비 " if s["measure"]["delta"] else ""
                action = f'{basis}{s["measure"]["label"]} 보고 — {action}'
            action_rows.append(
                f'<tr><td class="nowrap">{esc(zone["label"])}</td>'
                f'<td class="nowrap">{esc(item["label"])}</td>'
                f'<td class="st {STATE_CLASS[s["state"]]}">{STATE_TEXT[s["state"]]}</td>'
                f'<td>{esc(action)}</td>'
                f'<td class="center">{esc(meta["team"])}</td>'
                f'<td class="center">{DUE_TEXT[s["state"]]}</td></tr>')
    # 감시 구간의 감지 건도 같은 표에서 조치를 추적한다 — 확인 전에는 정상/이상을
    # 가릴 수 없으므로 상태는 "확인"이다.
    for w in watch:
        action_rows.append(
            f'<tr><td class="nowrap">24시간 감시</td>'
            f'<td class="nowrap">{esc(w["text"])}</td>'
            f'<td class="st check">확인</td>'
            f'<td>{w["when"]:%m/%d %H:%M} 감지 — {esc(w["action"])}</td>'
            f'<td class="center">{esc(meta["team"])}</td>'
            f'<td class="center">{DUE_TEXT["NG"]}</td></tr>')
    action_table = (
        f'<table class="grid"><thead><tr><th style="width:74px">구역</th>'
        f'<th style="width:96px">항목</th><th style="width:60px">상태</th>'
        f'<th>조치 필요 사항</th><th style="width:88px">담당</th>'
        f'<th style="width:82px">조치 기한</th></tr></thead>'
        f'<tbody>{"".join(action_rows)}</tbody></table>'
        if action_rows else
        '<p class="none">조치가 필요한 항목이 없습니다 — 전 항목 정상 보고되었고 '
        '감시 구간의 감지 기록도 없습니다.</p>')

    summary_cards = "".join(
        f'<div class="card {STATE_CLASS[k]}"><b>{v}</b><span>{STATE_TEXT[k]}</span></div>'
        for k, v in counts.items())

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>{esc(meta['title'])} {window_end:%Y-%m-%d}</title>
<style>
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:#ECEFF1; color:#212121;
  font-family:'Malgun Gothic','Apple SD Gothic Neo',Arial,sans-serif; font-size:13px; line-height:1.55;
  -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
.page {{ width:210mm; min-height:297mm; margin:24px auto; background:#fff; padding:18mm 16mm;
  box-shadow:0 2px 14px rgba(0,0,0,.12); }}

.head {{ display:flex; align-items:flex-start; justify-content:space-between; gap:20px;
  border-bottom:3px solid #00897B; padding-bottom:12px; }}
.kicker {{ font-size:11px; letter-spacing:.14em; color:#00897B; font-weight:700; }}
h1 {{ font-size:26px; margin:4px 0 6px; letter-spacing:-.02em; }}
.lede {{ font-size:12.5px; font-weight:700; color:#37474F; margin-bottom:4px; }}
.docid {{ font-size:11.5px; color:#78909C; }}

.pillars {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:14px; }}
.pillar {{ border:1px solid #CFD8DC; border-top:4px solid #00897B; border-radius:6px;
  padding:9px 12px 10px; background:#F7F9FA; }}
.pillar.watch {{ border-top-color:#1565C0; }} .pillar.entry {{ border-top-color:#5E35B1; }}
.pillar .tag {{ display:block; font-size:12px; font-weight:700; color:#37474F; }}
.pillar b {{ display:block; font-size:26px; line-height:1.25; color:#00897B; }}
.pillar.watch b {{ color:#1565C0; }} .pillar.entry b {{ color:#5E35B1; }}
.pillar b small {{ font-size:12px; font-weight:400; color:#607D8B; margin-left:4px; }}
.pillar .sub {{ display:block; font-size:11.5px; color:#607D8B; }}

.tl {{ border:1px solid #CFD8DC; border-radius:6px; padding:10px 14px 8px; background:#F7F9FA; }}
.tl-cap {{ font-size:12px; color:#546E7A; margin-bottom:8px; }}
.tl-cap b {{ color:#263238; }}
.tl-row {{ display:flex; align-items:center; gap:10px; margin-bottom:6px; }}
.tl-label {{ flex:0 0 58px; font-size:12px; font-weight:700; color:#37474F; }}
.tl-track {{ flex:1; position:relative; height:28px; border:1px solid #CFD8DC; border-radius:4px;
  background:#fff repeating-linear-gradient(90deg, transparent 0, transparent calc(12.5% - 1px),
    #E3E7E9 calc(12.5% - 1px), #E3E7E9 12.5%); }}
.tl-pin {{ position:absolute; top:3px; bottom:3px; display:flex; align-items:center; padding:0 9px;
  border-radius:11px; color:#fff; font-size:11px; font-weight:700; white-space:nowrap; }}
.tl-pin.entry, .chip.entry {{ background:#5E35B1; }}
.tl-pin.noise, .chip.noise {{ background:#1565C0; }}
.tl-pin.inspect {{ background:#00897B; }}
.tl-axis {{ position:relative; height:16px; margin-left:68px; font-size:10.5px; color:#90A4AE; }}
.tl-axis span {{ position:absolute; top:0; font-variant-numeric:tabular-nums; }}

.clips {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:10px; }}
.clip {{ border:1px solid #CFD8DC; border-radius:6px; overflow:hidden; break-inside:avoid; }}
.clip video, .clip img {{ display:block; width:100%; aspect-ratio:16/9; object-fit:cover; background:#111; }}
.clip img.print {{ display:none; }}
.clip-body {{ padding:8px 10px 9px; }}
.chip {{ display:inline-block; padding:0 8px; border-radius:9px; color:#fff; font-size:11px; font-weight:700; }}
.clip-when {{ margin-left:7px; }}
.clip-meta {{ color:#78909C; font-size:11px; word-break:break-all; }}
.approval {{ border-collapse:collapse; flex:0 0 auto; }}
.approval th, .approval td {{ border:1px solid #B0BEC5; text-align:center; font-weight:400; }}
.approval th {{ background:#F7F9FA; font-size:11px; color:#546E7A; padding:3px 12px; }}
.approval .side {{ width:22px; background:#ECEFF1; font-size:11px; color:#37474F; letter-spacing:.3em; }}
.approval td {{ height:46px; width:74px; vertical-align:bottom; padding:0 4px 4px; font-size:11px; color:#90A4AE; }}
.approval td.signed {{ color:#00695C; font-weight:700; font-size:12px; }}
.approval td small {{ display:block; color:#90A4AE; font-weight:400; font-size:10px; }}

h2 {{ font-size:14.5px; margin:26px 0 8px; padding-left:9px; border-left:4px solid #00897B; }}
table.grid {{ border-collapse:collapse; width:100%; }}
table.grid th, table.grid td {{ border:1px solid #CFD8DC; padding:6px 9px; }}
table.grid thead th {{ background:#00897B; color:#fff; font-size:12px; font-weight:700; }}
table.grid tbody th {{ background:#F1F5F6; width:110px; text-align:left; color:#37474F; font-weight:700; }}
td.center, th.center {{ text-align:center; }}
table.grid td.nowrap, table.grid th.nowrap {{ white-space:nowrap; }}
td.zone {{ background:#F7F9FA; font-weight:700; text-align:center; width:74px; }}
td.st {{ text-align:center; font-weight:700; width:60px; }}
.st.ok {{ color:#00897B; }} .st.warn {{ color:#EF6C00; }}
.st.ng {{ color:#D32F2F; background:#FFF5F5; }} .st.unfilled {{ color:#90A4AE; }}
.st.check {{ color:#1565C0; }}
td.clock {{ text-align:center; color:#546E7A; width:78px; font-variant-numeric:tabular-nums; }}
td.raw {{ color:#546E7A; font-size:12px; }}
td.measure {{ text-align:center; font-weight:700; color:#37474F; font-variant-numeric:tabular-nums; }}
.mchart {{ border:1px solid #CFD8DC; border-radius:6px; padding:9px 12px 6px; margin-bottom:10px; background:#F7F9FA;
  break-inside:avoid; }}
.mhead {{ font-weight:700; font-size:12.5px; color:#37474F; margin-bottom:6px; }}
.mhead small {{ font-weight:400; color:#78909C; }}
.mrow {{ display:flex; align-items:center; gap:10px; margin-bottom:4px; font-size:12px; }}
.mrow span {{ flex:0 0 52px; color:#37474F; }}
.mrow b {{ flex:0 0 52px; text-align:right; font-variant-numeric:tabular-nums; }}
.mbar {{ flex:1; height:12px; background:#fff; border:1px solid #E3E7E9; border-radius:3px; overflow:hidden; }}
.mbar i {{ display:block; height:100%; background:#90A4AE; }}
.mbar i.ok {{ background:#26A69A; }} .mbar i.warn {{ background:#EF6C00; }} .mbar i.ng {{ background:#D32F2F; }}
.mrow b.ok {{ color:#00897B; }} .mrow b.warn {{ color:#EF6C00; }} .mrow b.ng {{ color:#D32F2F; }}
.mrow b.unfilled {{ color:#90A4AE; }}
.llm {{ display:inline-block; margin-left:6px; padding:0 6px; border-radius:9px;
  background:#EDE7F6; color:#5E35B1; font-size:10.5px; }}
.note {{ color:#90A4AE; font-size:11px; margin-top:2px; }}
.none {{ color:#607D8B; background:#F1F5F6; border:1px dashed #CFD8DC; border-radius:5px;
  padding:10px 12px; margin:0; }}

.summary {{ display:flex; gap:10px; align-items:stretch; }}
.card {{ flex:1; border:1px solid #CFD8DC; border-radius:6px; padding:9px 4px; text-align:center; background:#F7F9FA; }}
.card b {{ display:block; font-size:22px; line-height:1.2; }}
.card span {{ font-size:11.5px; color:#607D8B; }}
.card.ok b {{ color:#00897B; }} .card.warn b {{ color:#EF6C00; }}
.card.ng b {{ color:#D32F2F; }} .card.unfilled b {{ color:#90A4AE; }}
.verdict {{ margin-top:10px; border-radius:6px; padding:11px 14px; font-weight:700; font-size:14px;
  background:#E0F2F1; color:#00695C; border:1px solid #B2DFDB; }}
.verdict.ng {{ background:#FDECEA; color:#C62828; border-color:#F5C6C2; }}
.verdict.warn {{ background:#FFF4E5; color:#E65100; border-color:#FFE0B2; }}
.verdict.unfilled {{ background:#ECEFF1; color:#455A64; border-color:#CFD8DC; }}
.verdict.watch {{ background:#E8F0FB; color:#0D47A1; border-color:#BBD3F2; }}
.verdict + .verdict {{ margin-top:6px; }}
.verdict span {{ display:block; font-weight:400; font-size:12px; margin-top:3px; opacity:.85; }}

.remark {{ border:1px solid #CFD8DC; border-radius:5px; min-height:70px; padding:10px 12px;
  color:#B0BEC5; font-size:12px; }}
.sign {{ display:flex; gap:14px; margin-top:12px; }}
.sign div {{ flex:1; border-top:1px solid #90A4AE; padding-top:6px; font-size:12px; color:#37474F; }}
.sign small {{ display:block; color:#90A4AE; font-size:11px; margin-top:26px; }}
.disclaimer {{ margin-top:22px; border-top:1px dashed #CFD8DC; padding-top:10px;
  color:#90A4AE; font-size:11px; line-height:1.7; }}
@media print {{
  body {{ background:#fff; }}
  .page {{ margin:0; box-shadow:none; width:auto; padding:12mm; }}
  h2 {{ break-after:avoid; }} table {{ break-inside:auto; }} tr {{ break-inside:avoid; }}
  .tl {{ break-inside:avoid; }}
  .clip video.screen {{ display:none; }} .clip img.print {{ display:block; }}
}}
</style>
</head>
<body>
<div class="page">

  <div class="head">
    <div>
      <div class="kicker">INFRA OPERATION REPORT</div>
      <h1>{esc(meta['title'])}</h1>
      <div class="lede">음성 점검 보고 · 24시간 영상·음향 감시 · 출입 감지 기록</div>
      <div class="docid">문서번호 {doc_id} · 양식 {esc(meta['form_id'])} · 시나리오 {esc(payload['stem'])}</div>
    </div>
    <table class="approval">
      <tr><th class="side" rowspan="2">결재</th><th>점검자</th><th>확인자</th><th>승인자</th></tr>
      <tr>
        <td class="signed">{esc(meta['inspector'].split(' (')[0])}<small>{window_end:%m/%d}</small></td>
        <td>(서명)</td><td>(서명)</td>
      </tr>
    </table>
  </div>

  {pillars}

  <h2>1. 점검 개요</h2>
  <table class="grid">
    <tr><th>점검 일시</th><td>{window_end:%Y-%m-%d} ({weekday}) {window_end:%H:%M}</td>
        <th>점검 구분</th><td>{esc(meta['inspection_type'])}</td></tr>
    <tr><th>점검 장소</th><td>{esc(meta['site'])}</td>
        <th>점검 범위</th><td>{len(payload['zones'])}개 구역 × {len(payload['items'])}개 항목 = 총 {total}개</td></tr>
    <tr><th>점검자</th><td>{esc(meta['inspector'])}</td>
        <th>확인자</th><td>{esc(meta['reviewer'])}</td></tr>
    <tr><th>점검 방법</th><td colspan="3">{esc(meta['method'])}</td></tr>
    <tr><th>감시 범위</th><td colspan="3">{esc(meta['surveillance'])} · {window_label}</td></tr>
    <tr><th>차기 점검</th><td colspan="3">{(window_end + timedelta(days=1)):%Y-%m-%d %H:%M} (일일 정기)</td></tr>
  </table>

  <h2>2. 점검 결과 요약</h2>
  <div class="summary">{summary_cards}</div>
  <div class="verdict {STATE_CLASS[verdict_state]}">음성 점검 · {esc(verdict_text)}
    <span>총 {total}개 항목 중 정상 {counts['OK']} / 주의 {counts['WARN']} / 이상 {counts['NG']} / 미보고 {counts['UNFILLED']}</span>
  </div>
  {watch_verdict}

  <h2>3. 24시간 영상·음향 감시</h2>
  {timeline}
  {clip_block}

  <h2>4. 출입 감지 기록</h2>
  {entry_table}

  <h2>5. 음성 점검 세부 결과</h2>
  {measure_block}
  <table class="grid">
    <thead><tr><th style="width:74px">구역</th><th style="width:96px">점검 항목</th>
      <th style="width:60px">상태</th><th style="width:78px">확인 시각</th><th style="width:76px" class="nowrap">보고 수치</th><th>근거 보고 발화</th></tr></thead>
    <tbody>{''.join(detail_rows)}</tbody>
  </table>

  <h2>6. 조치 요청 사항</h2>
  {action_table}

  <h2>7. 특이사항 및 조치 계획</h2>
  <div class="remark">(현장 기재란)</div>

  <div class="sign">
    <div>점검자 {esc(meta['inspector'])}<small>(서명) ____________________</small></div>
    <div>확인자 {esc(meta['reviewer'])}<small>(서명) ____________________</small></div>
    <div>승인자 {esc(meta['approver'])}<small>(서명) ____________________</small></div>
  </div>

  <div class="disclaimer">
    본 보고서는 현장 음성 점검 보고를 자동 전사(STT)·분류해 생성한 <b>초안</b>이며, 확인자 서명으로 확정됩니다.<br>
    확인 시각은 점검 종료 시각({window_end:%H:%M})을 기준으로 각 항목의 보고 발화 위치를 환산한 추정값으로,
    실제 발화 시각과 오차가 있을 수 있습니다.<br>
    보고 수치(예: +2℃)는 센서 측정값이 아니라 점검자가 음성으로 보고한 값을 전사해 옮긴 것입니다.<br>
    24시간 영상·음향 감시와 출입 감지 기록은 해당 시각에 확보된 확인 클립을 기준으로 표기합니다 —
    표시가 없는 시간대는 '이상 없음'이 아니라 첨부된 감지 기록이 없는 구간입니다.<br>
    문서 생성 {datetime.now():%Y-%m-%d %H:%M:%S} · src/11_final_report.py
  </div>

</div>
</body>
</html>
"""


def write_report(payload: dict, schema_title: str, form_id: str, overrides: dict = None) -> Path:
    meta = dict(REPORT_META, title=schema_title, form_id=form_id)
    meta.update({k: v for k, v in (overrides or {}).items() if v})
    window_end = datetime.fromisoformat(payload["day_window"]["window_end_iso"])

    out_dir = ROOT / "out/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_text = render_html(payload, meta, clip_assets(payload, out_dir))
    out = out_dir / f"서버실점검보고서_{window_end:%Y%m%d}_{payload['stem']}.html"
    out.write_text(html_text, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="data/raw/server_check_1001.mp4")
    ap.add_argument("--schema", default=None,
                    help="생략 시 10단계와 동일한 규칙으로 자동 선택")
    ap.add_argument("--inspector", default=None, help="점검자 (기본: 시연용 값)")
    ap.add_argument("--reviewer", default=None, help="확인자")
    ap.add_argument("--approver", default=None, help="승인자")
    ap.add_argument("--site", default=None, help="점검 장소")
    ap.add_argument("--open", action="store_true", help="생성 후 브라우저로 열기")
    args = ap.parse_args()

    live = load_live_module()
    video_path = ROOT / args.video
    if not video_path.exists():
        raise SystemExit(f"[report] 영상을 찾을 수 없습니다: {video_path}")

    if args.schema:
        schema_path = ROOT / args.schema
    else:
        schema_path = ROOT / ("config/checklist_schema_3rack.yaml"
                              if video_path.stem in live.THREE_RACK_SCENARIOS
                              else "config/checklist_schema.yaml")

    payload = live.build_payload(video_path, schema_path)
    out = write_report(payload, payload["title"].replace("일지", "보고서"),
                       payload["form_id"],
                       {"inspector": args.inspector, "reviewer": args.reviewer,
                        "approver": args.approver, "site": args.site})
    print(f"[report] 최종 보고서 -> {out.relative_to(ROOT)}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
