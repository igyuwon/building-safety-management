#!/usr/bin/env python3
"""슬롯 + 영상 이상 + 음향 이상 -> HTML 점검 일지 1장

발화 파트(slots.json)가 없어도 영상·음향 파트만으로 일지를 출력한다.
현재 데이터(IMG_1298.mp4)로는 이 경로가 먼저 완성된다.

사용법:
    python src/06_render_report.py --date 20260831
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_schema_path = sys.argv[sys.argv.index("--schema") + 1] if "--schema" in sys.argv \
    else "config/checklist_schema.yaml"
SCHEMA = yaml.safe_load((ROOT / _schema_path).read_text(encoding="utf-8"))
COLOR = {"OK": "#00897B", "WARN": "#F9A825", "NG": "#D32F2F", "UNFILLED": "#90A4AE"}
TEXT = {"OK": "정상", "WARN": "주의", "NG": "이상", "UNFILLED": "미보고"}


def load(name):
    p = ROOT / "out/json" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def render(date: str) -> Path:
    slots = (load("slots.json") or {}).get("slots")
    video = load("video_audit.json")
    audio = load("audio_events.json")

    rows = []
    for zone in SCHEMA["zones"]:
        label = SCHEMA["zone_labels"][zone]
        for item in SCHEMA["items"]:
            s = (slots or {}).get(zone, {}).get(item["key"], {"state": "UNFILLED", "raw": ""})
            tag = ' <span class="llm">SLM 보완</span>' if s.get("source") == "llm" else ""
            rows.append(
                f'<tr><td>{label}</td><td>{item["label"]}</td>'
                f'<td style="color:{COLOR[s["state"]]};font-weight:700">{TEXT[s["state"]]}</td>'
                f'<td class="raw">{s.get("raw","") or "—"}{tag}</td></tr>')

    vsum = "; ".join(f'{SCHEMA["zone_labels"][z]} {v}'
                     for z, v in video["zone_summary"].items()
                     if z in SCHEMA["zone_labels"]) if video else "미분석"
    asum = audio["summary"] if audio else "미분석"
    speech = "" if not audio else (
        "" if audio.get("speech_present") else
        '<p class="warn">이 녹화본에는 발화가 없습니다 — 음성 보고란은 미보고 상태입니다.</p>')

    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>{SCHEMA['title']} {date}</title>
<style>
body{{font-family:Arial,'Malgun Gothic',sans-serif;color:#263238;max-width:900px;margin:32px auto;padding:0 16px}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#546E7A;font-size:13px;margin-bottom:24px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th{{background:#00897B;color:#fff;text-align:left;padding:8px 10px}}
td{{border-bottom:1px solid #D8DEE1;padding:8px 10px;background:#F7F9FA}}
.raw{{color:#546E7A;font-size:12px}}
.llm{{display:inline-block;margin-left:6px;padding:1px 6px;border-radius:10px;background:#EDE7F6;color:#5E35B1;font-size:11px}}
.auto{{margin-top:24px;background:#ECEFF1;border-radius:8px;padding:14px 16px;font-size:13px}}
.auto b{{display:inline-block;width:120px;color:#263238}}
.warn{{color:#D32F2F;font-size:13px;margin-top:12px}}
</style>
<h1>{SCHEMA['title']}</h1>
<div class="sub">점검일 {date} · 생성 {datetime.now():%Y-%m-%d %H:%M} · 양식 {SCHEMA['form_id']}</div>
<table><tr><th>구역</th><th>점검 항목</th><th>상태</th><th>근거 발화</th></tr>
{''.join(rows)}
</table>
<div class="auto">
  <div><b>영상 이상 유무</b>{vsum}</div>
  <div><b>음향 이상 유무</b>{asum}</div>
  <div><b>분석 구간</b>{video['analyzed_from_sec'] if video else '—'}s ~ {video['duration_sec'] if video else '—'}s</div>
</div>
{speech}
</html>"""

    out = ROOT / f"out/reports/서버실점검일지_{date}.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--schema", default="config/checklist_schema.yaml",
                    help="이미 모듈 로드 시점에 적용됨 (여기서는 --help 표시용)")
    p = render(ap.parse_args().date)
    print(f"[report] -> {p}")
