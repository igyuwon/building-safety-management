#!/usr/bin/env python3
"""보고서 생성 완료를 Slack 으로 알린다 (08단계 다음, 파이프라인 맨 끝).

SLACK_WEBHOOK_URL 환경변수가 없으면 조용히 건너뛴다 — Ollama SLM 단계와 같은
원칙으로, 알림 채널이 없다고 파이프라인 전체가 실패하면 안 된다.
URL 은 코드에 넣지 않는다. Slack Incoming Webhook 발급 후 아래처럼 실행:

    export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/XXX/YYY/ZZZ"
    python src/09_notify.py --report out/reports/서버실점검일지_20260831.html
"""
import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    p = ROOT / "out/json" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_message(report_path: str, label: str = "") -> str:
    eval_ = _load("eval.json")
    video = _load("video_audit.json")
    audio = _load("audio_events.json")

    tag = f"[{label}] " if label else ""
    lines = [f"{tag}서버실 점검 보고서 생성 완료"]

    if eval_:
        lines.append(
            f"기입률 {eval_['fill_rate']*100:.1f}% · "
            f"정확도 {eval_['state_accuracy']*100:.1f}% · "
            f"거짓 정상 {eval_['false_ok_count']}건"
        )
    if video:
        n = sum(1 for v in video["zone_summary"].values() if v != "이상 없음")
        lines.append(f"영상 이상: {n}개 구역" if n else "영상 이상: 없음")
    if audio:
        lines.append(audio.get("summary", ""))

    lines.append(f"리포트: {report_path}")
    return "\n".join(lines)


def send(text: str) -> bool:
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        print("[notify] SLACK_WEBHOOK_URL 미설정 — 알림 건너뜀")
        return False
    body = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            ok = resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"[notify] Slack 전송 실패: {e}")
        return False
    print("[notify] Slack 전송 완료" if ok else f"[notify] Slack 응답 이상: {resp.status}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="완성된 리포트 HTML 경로")
    ap.add_argument("--label", default="", help="메시지 앞에 붙일 태그 (예: 시나리오 이름)")
    args = ap.parse_args()

    msg = build_message(args.report, args.label)
    send(msg)
