#!/usr/bin/env python3
"""음성 점검 보고만 담은 최종 보고서 — 11단계 보고서에서 24시간 감시 내용을 뺀 판.

11_final_report.py 는 ① 음성 점검 보고 ② 24시간 영상·음향 감시 ③ 출입 감지
기록을 한 문서에 담는다. 시연을 "서버 모니터링"과 "음성보고서" 두 Task 로 나눠
보여주게 되면서(12_split_demo.py), 음성 보고로 만들어지는 보고서에는 ①만 남긴다.
24시간 시각표 · 확인 클립 · 출입 감지 기록 · 감시 건 조치 요청은 이 문서에 넣지
않는다 — 그 내용은 12단계의 "서버 모니터링" 화면이 맡는다.

11단계 파일은 건드리지 않는다(세 축을 합친 보고서로 되돌릴 수 있어야 한다).
판정 로직(collapse_events/summary_counts/overall_verdict/clock_at)과 권고 조치
문구(ACTION_GUIDE 등), 현장 정보(REPORT_META)는 11단계 것을 그대로 불러 쓰므로
두 보고서의 음성 점검 결과는 항상 같다 — 달라지는 건 문서에 싣는 범위뿐이다.
출력 파일명도 달라서(음성점검보고서_*.html) 11단계 보고서를 덮어쓰지 않는다.

확인 시각은 11단계와 같은 가정("영상이 끝나는 시점 = 당일 10:00") 위의 추정값이다.

사용법:
    python src/13_voice_report.py                              # data/raw/server_check_1001.mp4
    python src/13_voice_report.py data/raw/S4.mp4 --open
    python src/13_voice_report.py --inspector "김현우 (인프라운영팀 주임)"
"""
import argparse
import importlib.util
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_final_module():
    """11_final_report.py 는 숫자로 시작해 일반 import 가 안 되므로 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location(
        "final_report_11", ROOT / "src/11_final_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


final = load_final_module()
esc = final.esc
STATE_TEXT, STATE_CLASS = final.STATE_TEXT, final.STATE_CLASS

# 11단계 보고서의 양식(색 · 표 · 결재란)을 그대로 따른다. 감시 시각표 · 확인 클립 ·
# 요약 타일처럼 24시간 감시에만 쓰이던 규칙은 뺐다.
REPORT_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin:0; background:#ECEFF1; color:#212121;
  font-family:'Malgun Gothic','Apple SD Gothic Neo',Arial,sans-serif; font-size:13px; line-height:1.55;
  -webkit-print-color-adjust:exact; print-color-adjust:exact; }
.page { width:210mm; min-height:297mm; margin:24px auto; background:#fff; padding:18mm 16mm;
  box-shadow:0 2px 14px rgba(0,0,0,.12); }

.head { display:flex; align-items:flex-start; justify-content:space-between; gap:20px;
  border-bottom:3px solid #00897B; padding-bottom:12px; }
.kicker { font-size:11px; letter-spacing:.14em; color:#00897B; font-weight:700; }
h1 { font-size:26px; margin:4px 0 6px; letter-spacing:-.02em; }
.lede { font-size:12.5px; font-weight:700; color:#37474F; margin-bottom:4px; }
.docid { font-size:11.5px; color:#78909C; }
.approval { border-collapse:collapse; flex:0 0 auto; }
.approval th, .approval td { border:1px solid #B0BEC5; text-align:center; font-weight:400; }
.approval th { background:#F7F9FA; font-size:11px; color:#546E7A; padding:3px 12px; }
.approval .side { width:22px; background:#ECEFF1; font-size:11px; color:#37474F; letter-spacing:.3em; }
.approval td { height:46px; width:74px; vertical-align:bottom; padding:0 4px 4px; font-size:11px; color:#90A4AE; }
.approval td.signed { color:#00695C; font-weight:700; font-size:12px; }
.approval td small { display:block; color:#90A4AE; font-weight:400; font-size:10px; }

h2 { font-size:14.5px; margin:26px 0 8px; padding-left:9px; border-left:4px solid #00897B; }
table.grid { border-collapse:collapse; width:100%; }
table.grid th, table.grid td { border:1px solid #CFD8DC; padding:6px 9px; }
table.grid thead th { background:#00897B; color:#fff; font-size:12px; font-weight:700; }
td.center, th.center { text-align:center; }
table.grid td.nowrap, table.grid th.nowrap { white-space:nowrap; }
td.zone { background:#F7F9FA; font-weight:700; text-align:center; width:74px; }
td.st { text-align:center; font-weight:700; width:60px; }
.st.ok { color:#00897B; } .st.warn { color:#EF6C00; }
.st.ng { color:#D32F2F; background:#FFF5F5; } .st.unfilled { color:#90A4AE; }
td.clock { text-align:center; color:#546E7A; width:78px; font-variant-numeric:tabular-nums; }
td.raw { color:#546E7A; font-size:12px; }
td.measure { text-align:center; font-weight:700; color:#37474F; font-variant-numeric:tabular-nums; }
.mchart { border:1px solid #CFD8DC; border-radius:6px; padding:9px 12px 6px; margin-bottom:10px; background:#F7F9FA;
  break-inside:avoid; }
.mhead { font-weight:700; font-size:12.5px; color:#37474F; margin-bottom:6px; }
.mhead small { font-weight:400; color:#78909C; }
.mrow { display:flex; align-items:center; gap:10px; margin-bottom:4px; font-size:12px; }
.mrow span { flex:0 0 52px; color:#37474F; }
.mrow b { flex:0 0 52px; text-align:right; font-variant-numeric:tabular-nums; }
.mbar { flex:1; height:12px; background:#fff; border:1px solid #E3E7E9; border-radius:3px; overflow:hidden; }
.mbar i { display:block; height:100%; background:#90A4AE; }
.mbar i.ok { background:#26A69A; } .mbar i.warn { background:#EF6C00; } .mbar i.ng { background:#D32F2F; }
.mrow b.ok { color:#00897B; } .mrow b.warn { color:#EF6C00; } .mrow b.ng { color:#D32F2F; }
.mrow b.unfilled { color:#90A4AE; }
.llm { display:inline-block; margin-left:6px; padding:0 6px; border-radius:9px;
  background:#EDE7F6; color:#5E35B1; font-size:10.5px; }
.none { color:#607D8B; background:#F1F5F6; border:1px dashed #CFD8DC; border-radius:5px;
  padding:10px 12px; margin:0; }

.summary { display:flex; gap:10px; align-items:stretch; }
.card { flex:1; border:1px solid #CFD8DC; border-radius:6px; padding:9px 4px; text-align:center; background:#F7F9FA; }
.card b { display:block; font-size:22px; line-height:1.2; }
.card span { font-size:11.5px; color:#607D8B; }
.card.ok b { color:#00897B; } .card.warn b { color:#EF6C00; }
.card.ng b { color:#D32F2F; } .card.unfilled b { color:#90A4AE; }
.verdict { margin-top:10px; border-radius:6px; padding:11px 14px; font-weight:700; font-size:14px;
  background:#E0F2F1; color:#00695C; border:1px solid #B2DFDB; }
.verdict.ng { background:#FDECEA; color:#C62828; border-color:#F5C6C2; }
.verdict.warn { background:#FFF4E5; color:#E65100; border-color:#FFE0B2; }
.verdict.unfilled { background:#ECEFF1; color:#455A64; border-color:#CFD8DC; }
.verdict span { display:block; font-weight:400; font-size:12px; margin-top:3px; opacity:.85; }

.remark { border:1px solid #CFD8DC; border-radius:5px; min-height:70px; padding:10px 12px;
  color:#B0BEC5; font-size:12px; }
.sign { display:flex; gap:14px; margin-top:12px; }
.sign div { flex:1; border-top:1px solid #90A4AE; padding-top:6px; font-size:12px; color:#37474F; }
.sign small { display:block; color:#90A4AE; font-size:11px; margin-top:26px; }
.disclaimer { margin-top:22px; border-top:1px dashed #CFD8DC; padding-top:10px;
  color:#90A4AE; font-size:11px; line-height:1.7; }
@media print {
  body { background:#fff; }
  .page { margin:0; box-shadow:none; width:auto; padding:12mm; }
  h2 { break-after:avoid; } table { break-inside:auto; } tr { break-inside:avoid; }
}
"""


def render_html(payload: dict, meta: dict) -> str:
    slots = final.collapse_events(payload)
    counts = final.summary_counts(slots)
    verdict_state, verdict_text = final.overall_verdict(counts)
    window_end = datetime.fromisoformat(payload["day_window"]["window_end_iso"])
    duration = payload["duration"]
    total = len(payload["zones"]) * len(payload["items"])

    doc_id = f"SRV-VOICE-{window_end:%Y%m%d}-{payload['stem'].upper()}"
    weekday = final.WEEKDAYS[window_end.weekday()]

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
                f'<td class="clock">{final.clock_at(window_end, duration, s["t"])}</td>'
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

    # --- 조치 요청 (음성 점검에서 정상이 아닌 항목만 — 감시 구간 감지 건은 싣지 않는다) ---
    action_rows = []
    for zone in payload["zones"]:
        for item in payload["items"]:
            s = slots[zone["key"]][item["key"]]
            if s["state"] == "OK":
                continue
            action = (final.ACTION_GUIDE.get(item["key"], {}).get(s["state"])
                      or final.DEFAULT_ACTION[s["state"]])
            if s["measure"]:
                basis = "기준 대비 " if s["measure"]["delta"] else ""
                action = f'{basis}{s["measure"]["label"]} 보고 — {action}'
            action_rows.append(
                f'<tr><td class="nowrap">{esc(zone["label"])}</td>'
                f'<td class="nowrap">{esc(item["label"])}</td>'
                f'<td class="st {STATE_CLASS[s["state"]]}">{STATE_TEXT[s["state"]]}</td>'
                f'<td>{esc(action)}</td>'
                f'<td class="center">{esc(meta["team"])}</td>'
                f'<td class="center">{final.DUE_TEXT[s["state"]]}</td></tr>')
    action_table = (
        f'<table class="grid"><thead><tr><th style="width:74px">구역</th>'
        f'<th style="width:96px">항목</th><th style="width:60px">상태</th>'
        f'<th>조치 필요 사항</th><th style="width:88px">담당</th>'
        f'<th style="width:82px">조치 기한</th></tr></thead>'
        f'<tbody>{"".join(action_rows)}</tbody></table>'
        if action_rows else
        '<p class="none">조치가 필요한 항목이 없습니다 — 전 항목 정상 보고되었습니다.</p>')

    summary_cards = "".join(
        f'<div class="card {STATE_CLASS[k]}"><b>{v}</b><span>{STATE_TEXT[k]}</span></div>'
        for k, v in counts.items())

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>{esc(meta['title'])} (음성 점검) {window_end:%Y-%m-%d}</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<div class="page">

  <div class="head">
    <div>
      <div class="kicker">INFRA OPERATION REPORT</div>
      <h1>{esc(meta['title'])}</h1>
      <div class="lede">음성 점검 보고 · {window_end:%Y-%m-%d} ({weekday}) {window_end:%H:%M} · {esc(meta['site'])}</div>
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

  <h2>1. 점검 결과 요약</h2>
  <div class="summary">{summary_cards}</div>
  <div class="verdict {STATE_CLASS[verdict_state]}">음성 점검 · {esc(verdict_text)}
    <span>총 {total}개 항목 중 정상 {counts['OK']} / 주의 {counts['WARN']} / 이상 {counts['NG']} / 미보고 {counts['UNFILLED']}</span>
  </div>

  <h2>2. 음성 점검 세부 결과</h2>
  {measure_block}
  <table class="grid">
    <thead><tr><th style="width:74px">구역</th><th style="width:96px">점검 항목</th>
      <th style="width:60px">상태</th><th style="width:78px">확인 시각</th><th style="width:76px" class="nowrap">보고 수치</th><th>근거 보고 발화</th></tr></thead>
    <tbody>{''.join(detail_rows)}</tbody>
  </table>

  <h2>3. 조치 요청 사항</h2>
  {action_table}

  <h2>4. 특이사항 및 조치 계획</h2>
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
    문서 생성 {datetime.now():%Y-%m-%d %H:%M:%S} · src/13_voice_report.py
  </div>

</div>
</body>
</html>
"""


def write_report(payload: dict, schema_title: str, form_id: str, overrides: dict = None) -> Path:
    meta = dict(final.REPORT_META, title=schema_title, form_id=form_id)
    meta.update({k: v for k, v in (overrides or {}).items() if v})
    window_end = datetime.fromisoformat(payload["day_window"]["window_end_iso"])

    out_dir = ROOT / "out/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"음성점검보고서_{window_end:%Y%m%d}_{payload['stem']}.html"
    out.write_text(render_html(payload, meta), encoding="utf-8")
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

    live = final.load_live_module()
    video_path = ROOT / args.video
    if not video_path.exists():
        raise SystemExit(f"[voice-report] 영상을 찾을 수 없습니다: {video_path}")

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
    print(f"[voice-report] 음성 점검 보고서 -> {out.relative_to(ROOT)}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
