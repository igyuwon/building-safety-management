#!/usr/bin/env python3
"""영상 재생과 동기화해 발화가 감지될 때마다 점검 일지를 실시간으로 채우는 뷰어.

브라우저 한 창에 왼쪽은 mp4 영상(음성 포함 재생), 오른쪽은 점검 일지 표를 띄운다.
영상이 재생되는 동안 재생 위치가 각 발화 절(clause)을 지나가는 순간, 그 절에서
언급된 점검 항목 "하나"가 표에 나타난다 — 랙 단위로 한꺼번에 차는 게 아니라
전원 램프/팬 소음/발열/케이블/누수가 각자 발화된 타이밍에 순서대로 채워진다.

주의 1) 마이크로 실시간 STT 를 새로 돌리는 게 아니다. large-v3 를 CPU 로 돌리면
84초 오디오도 3~6분이 걸려(README 참고) 영상 재생 속도를 따라가지 못한다. 대신
03~06단계에서 이미 계산해둔 STT/슬롯 매칭 결과를 영상 재생 타임라인에 맞춰
재생한다.
주의 2) 절 단위 타임스탬프는 실측이 아니라 추정이다. Whisper 는 병합된 발화
구간 전체를 한 번에 디코딩하므로 절(콤마로 나뉜 문장 조각) 하나하나의 실제
발화 시각은 알 수 없다 — 절의 글자 수 비율로 나눠 "이쯤에서 말했을 것"으로
추정한 값이다. 단, 그 비율을 세그먼트의 벽시계 시간이 아니라 **03단계 VAD 가
실제로 발화라고 본 구간 위에만** 배분한다(speech_clock). 세그먼트는 인접 VAD
구간을 1.2초 이하 간격으로 합쳐 만든 것이라 안에 문장 사이 침묵이 그대로
들어 있고, 그걸 발화로 치면 뒤쪽 자막이 밀리기 때문이다 — server_report 기준
세그먼트 중반에서 최대 1.3초까지 늦게 뜨던 것이 0.2초대로 줄었다. 정확한
실측이 필요하면 05단계를 word_timestamps=True 로 다시 돌려 단어 시각에 절을
붙이는 방법이 있다.
06_slot_fill.py 의 절 분할·구역 판정·부정 표현
처리 로직(_clauses/detect_zone/is_negated/_item_window)은 그대로 재사용해서, 어떤 항목이
왜 그 상태로 채워졌는지는 실제 규칙 매칭 결과와 동일하다 — 달라지는 건 "언제
화면에 나타나는가"라는 타이밍 추정치뿐이다.

화면은 세 축을 함께 보여준다 — 오른쪽 위 요약 타일 3개(음성 점검 보고 /
24시간 영상·음향 감시 / 출입 감지 기록)와 점검 일지 표, 그리고 영상 바로 아래의
"24시간 영상·음향 감시" 패널(시각표 + 출입 감지 기록 + 이상 감지 카드)이다.
이 실습에서 확보한 녹화본은 점검 영상 하나(수십 초)와 확인 클립 몇 개뿐이라
진짜 24시간 연속 모니터링 데이터는 없다. 그래서 "전날 10시에 마지막 점검을 했고,
지금 재생 중인 이 영상이 당일 10시에 찍은 것"이라는 가정 하에 24시간 시각표를
그리고, 그 위에는 EVIDENCE_CLIPS 에 등록한 확인 클립만 그 시각에 얹는다 —
없는 23시간어치 감지 이력을 지어내지 않고, 표시가 없는 구간을 "이상 없음"이라고
쓰지도 않는다. 다른 시간대 클립을 EVIDENCE_CLIPS 에 이어붙이면 시각표 · 출입
감지 기록 · 요약 타일이 함께 늘어나는 구조다.

사전 준비: 대상 영상의 STT 결과가 out/scenarios/<이름>/stt.json (또는
out/json/stt.json) 에 있어야 한다. 없으면 먼저 `./run_scenarios.sh S4` 같은
방식으로 파이프라인을 돌려 만들어 둘 것.

사용법:
    python src/10_live_report.py                         # data/raw/server_check_1001.mp4 기본값
    python src/10_live_report.py data/raw/S1.mp4 --port 8899
    python src/10_live_report.py data/raw/S4.mp4 --no-open   # 브라우저 자동 실행 안 함
"""
import argparse
import functools
import importlib.util
import json
import mimetypes
import re
import sys
import urllib.parse
import webbrowser
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREE_RACK_SCENARIOS = {"S1", "S2", "S3", "S4", "S5", "server_report"}
COLOR = {"OK": "#00897B", "WARN": "#F9A825", "NG": "#D32F2F", "UNFILLED": "#90A4AE"}
TEXT = {"OK": "정상", "WARN": "주의", "NG": "이상", "UNFILLED": "미보고"}
DAY_WINDOW_HOUR = 10   # "전날 10시 ~ 당일 10시" 가정에서 쓰는 기준 시각

# "영상 이상"/"음향 이상" 막대에 얹는 확인 클립 — 이 영상 재생 중에 실시간으로
# 뭔가를 탐지해 찍히는 게 아니라, "지난 24시간" 중 그 시각에 현장에서 별도로
# 확보한 증거 영상을 시각표 위에 표시만 해 주는 것이다.
# event 는 감지 종류다 — 11단계 보고서가 "entry" 만 골라 출입 감지 기록 표를 만든다.
EVIDENCE_CLIPS = [
    {"kind": "video", "event": "entry", "hour": 19, "src": "data/raw/server_room_entry.mp4",
     "label": "서버실 출입 감지"},
    {"kind": "audio", "event": "noise", "hour": 17, "src": "data/raw/server_room_noise.mp4",
     "label": "서버실 이상 소음 감지"},
]

# 영상 내 자막 겸 GT(정답) 텍스트 — STT 인식 오류(예: 2번 세그먼트의 "조런램프"는
# 실제로는 "전원램프")를 사람이 바로잡은 원문이다. out/scenarios/<stem>/stt.json
# 의 세그먼트 순서와 1:1로 대응해야 한다(세그먼트 1개 = 리스트 원소 1개).
SUBTITLE_SCRIPTS = {
    # server_check_1001 은 STT 결과가 대본과 그대로 맞아 STT 원문을 옮겨 적었다.
    "server_check_1001": [
        "1번서버 온도 2도 높습니다. 팬소음 이상없습니다. 누수없습니다. "
        "전원램프 정상입니다. 케이블정리 정상입니다.",
        "2번서버 온도 5도 높습니다. 팬소음 이상없습니다. 누수있습니다. "
        "전원램프 정상입니다. 케이블정리 정상입니다.",
        "3번서버 온도 10도 높습니다. 팬소음 이상없습니다. 누수없습니다. "
        "전원램프 정상입니다. 케이블정리 이상있습니다.",
        "4번서버 온도 정상입니다. 팬소음 이상없습니다. 누수없습니다. "
        "케이블정리 이상있습니다. 전원램프 정상입니다.",
    ],
    "server_report": [
        "1번서버 온도 조금 높습니다. 팬소음 이상없습니다. 누수이상없습니다. "
        "전원램프정상입니다. 케이블정리정상입니다. 2번서버 온도정상입니다. "
        "팬소음이상있습니다. 누수있습니다. 전원램프정상입니다. 케이블정리정상입니다.",
        "3번서버 온도이상있습니다. 팬소음이상없습니다. 누수없습니다. "
        "전원램프정상입니다. 케이블정리이상있습니다.",
    ],
}


def load_slot_fill_module(schema_path: Path):
    """06_slot_fill.py 를 그대로 불러와 fill() 로직을 재사용한다.
    이 모듈은 import 시점에 sys.argv 에서 --schema 값을 읽으므로, 로드하는
    동안만 인자를 바꿔치기하고 끝나면 원래대로 되돌린다."""
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], "--schema", str(schema_path.relative_to(ROOT))]
    try:
        spec = importlib.util.spec_from_file_location("slot_fill_06", ROOT / "src/06_slot_fill.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved_argv
    return mod


def find_json(scenario_dir: Path, name: str):
    for p in (scenario_dir / name, ROOT / "out/json" / name):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def speech_weight(text: str) -> int:
    """절의 길이를 "발화량"으로 환산한다 — 공백은 소리가 없으니 빼고 센다.
    GT 자막(SUBTITLE_SCRIPTS)은 "누수이상없습니다" 처럼 붙여 쓰고 STT 원문은
    "누수 이상 없습니다" 로 띄어 쓰기 때문에, 공백까지 같이 세면 같은 발화인데도
    자막과 점검 표가 서로 다른 비율로 갈라진다."""
    return len(re.sub(r"\s+", "", text)) or 1


def speech_clock(vad_spans, start: float, end: float):
    """세그먼트 [start, end) 안에서 "발화 시간 비율 → 실제 재생 시각" 을
    돌려주는 함수를 만든다.

    세그먼트는 05_stt.py 가 인접 VAD 구간을 MERGE_GAP(1.2초) 이하 간격으로
    합쳐 만든 것이라, 내부에 문장 사이 침묵이 그대로 들어 있다 (server_report
    1번 세그먼트는 19.63초 중 3.2초가 침묵이고, 9.93~11.10초의 1.17초짜리
    침묵이 통째로 한가운데 있다). 글자 수를 벽시계 시간에 균등 배분하면 이
    침묵까지 발화로 쳐서 그 뒤의 자막이 최대 1.3초까지 밀린다. 그래서
    03_enhance_audio.py 가 남긴 실제 VAD 구간 위에만 배분한다.

    VAD 결과가 없으면(audio_enhance.json 이 없는 경우) 세그먼트 전체를 발화로
    보고 예전과 같은 균등 배분으로 돌아간다."""
    runs = [(max(start, a), min(end, b)) for a, b in (vad_spans or [])
            if min(end, b) > max(start, a)]
    if not runs:
        runs = [(start, end)]
    total = sum(b - a for a, b in runs)

    def at(frac: float) -> float:
        if total <= 0:
            return start
        want = min(max(frac, 0.0), 1.0) * total
        acc = 0.0
        for a, b in runs:
            if acc + (b - a) >= want:
                return a + (want - acc)
            acc += b - a
        return runs[-1][1]

    return at


# "온도 2도 높습니다" 같은 발화에서 수치를 뽑는다. 숫자 바로 뒤에 온도 단위가
# 와야 하므로 "2번 서버"의 "2"는 걸리지 않고, "온도"의 "도"도 앞에 숫자가 없어
# 걸리지 않는다. 방향어가 붙으면 기준 대비 편차(±), 없으면 절대값으로 본다.
MEASURE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:도|℃|°C?)\s*(?:정도|가량|쯤)?\s*"
                        r"(높|올라|상승|초과|낮|내려|하락)?")
MEASURE_UP = ("높", "올라", "상승", "초과")
# 항목별 "이상" 승격 기준 — 기준 대비 편차가 이 값(℃) 이상으로 보고되면 상태어가
# "높습니다"(주의)여도 이상(NG)으로 판정한다. 낮추는 방향(주의로 완화)은 하지 않는다.
MEASURE_NG = {"rack_temp": 10}


def extract_measure(text: str):
    """발화 절에서 온도 수치를 뽑아 {"value", "delta", "label"} 로 돌려준다.
    delta=True 면 value 는 기준 대비 편차(부호 포함)다. 수치가 없으면 None.
    센서 측정값이 아니라 점검자가 음성으로 보고한 수치다."""
    m = MEASURE_RE.search(text)
    if not m:
        return None
    value = float(m.group(1))
    value = int(value) if value.is_integer() else value
    if m.group(2):
        value = value if m.group(2) in MEASURE_UP else -value
        return {"value": value, "delta": True, "label": f"{value:+}℃"}
    return {"value": value, "delta": False, "label": f"{value}℃"}


def build_events(mod, segments, vad_spans=None):
    """세그먼트를 06_slot_fill.py 와 동일한 절(clause) 단위로 쪼개, 항목이
    하나 채워질 때마다 이벤트를 하나씩 낸다 — fill() 처럼 최종 슬롯 값만
    돌려주면 "세그먼트 전체가 끝나야 랙 전체가 한꺼번에 채워지는" 문제가
    생기므로, 여기서는 절 하나하나가 처리되는 시점마다 이벤트를 기록한다.
    타이밍은 절의 글자 수 비율로 세그먼트의 발화 구간을 나눈 추정치다
    (speech_clock/모듈 docstring 참고). 매칭 규칙(별칭/상태어/부정 표현)
    자체는 mod 의 함수를 그대로 쓴다."""
    zone = mod.SCHEMA["zones"][0]
    events = []
    for seg in segments:
        clauses = mod._clauses(seg)
        at = speech_clock(vad_spans, seg["start"], seg["end"])
        total_chars = sum(speech_weight(c["text"]) for c in clauses) or 1
        cum_chars = 0
        for i, c in enumerate(clauses):
            cum_chars += speech_weight(c["text"])
            t = at(cum_chars / total_chars)
            zone = mod.detect_zone(c["text"], zone)
            mentioned = resolved = False
            for item in mod.SCHEMA["items"]:
                if not any(a in c["text"] for a in item["aliases"]):
                    continue
                mentioned = True
                window = mod._item_window(clauses, i, item)
                measure = extract_measure(window)
                if mod.is_negated(window):
                    events.append({"t": round(t, 2), "zone": zone, "key": item["key"],
                                    "state": "OK", "raw": c["text"], "evidence": window,
                                    "measure": measure, "source": "rule"})
                    resolved = True
                    continue
                for word, code in item["states"].items():
                    if word in window:
                        limit = MEASURE_NG.get(item["key"])
                        if (limit is not None and measure and measure["delta"]
                                and measure["value"] >= limit):
                            code = "NG"
                        events.append({"t": round(t, 2), "zone": zone, "key": item["key"],
                                        "state": code, "raw": c["text"], "evidence": window,
                                        "measure": measure, "source": "rule"})
                        resolved = True
                        break
            if mentioned and not resolved:
                events.append({"t": round(t, 2), "zone": zone, "key": None,
                                "state": None, "raw": c["text"], "source": "unmatched"})
    events.sort(key=lambda e: e["t"])
    return events


def human_hms(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    parts = []
    if h:
        parts.append(f"{h}시간")
    if m:
        parts.append(f"{m}분")
    return " ".join(parts) if parts else f"{s}초"


def build_day_window(duration_sec: float) -> dict:
    """"전날 10시 최종 점검 -> 당일 10시 = 지금 재생 중인 이 영상" 가정으로
    24시간 개요 구간을 만든다. 실제 현재 시각과 무관하게 오늘 날짜의 10시를
    "지금"으로 고정한다 — 사용자가 지정한 가정이 기준이지 벽시계 시각이
    기준이 아니다."""
    today = datetime.now().replace(hour=DAY_WINDOW_HOUR, minute=0, second=0, microsecond=0)
    window_end = today
    window_start = window_end - timedelta(days=1)
    analyzed_start = window_end - timedelta(seconds=duration_sec)
    return {
        "window_start_label": window_start.strftime("%m/%d %H:%M"),
        "window_end_label": window_end.strftime("%m/%d %H:%M"),
        "window_end_iso": window_end.isoformat(),  # 11단계가 확인시각 환산에 쓴다
        "start_hour": DAY_WINDOW_HOUR,             # 24시간 시각표 눈금의 시작 시각
        "analyzed_start_label": analyzed_start.strftime("%H:%M:%S"),
        "duration_sec": duration_sec,
        "unmonitored_human": human_hms(24 * 3600 - duration_sec),
        "duration_human": human_hms(duration_sec),
    }


def clip_still(src: str):
    """확인 클립의 가운데 프레임을 out/clips/<이름>.jpg 로 뽑고 클립 길이(초)를 잰다.
    감시 패널의 감지 장면 썸네일과 11단계 보고서의 인쇄용 정지 화면으로 쓴다.
    OpenCV 가 없거나 클립을 열 수 없으면 (None, None) — 화면은 썸네일 없이 그려진다."""
    try:
        import cv2
    except ImportError:
        return None, None
    path = ROOT / src
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not fps or not frames:
        cap.release()
        return None, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames / 2))
    ok, frame = cap.read()
    cap.release()
    still = None
    if ok:
        h, w = frame.shape[:2]
        out = ROOT / "out/clips" / f"{path.stem}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(out), cv2.resize(frame, (640, round(640 * h / w)))):
            still = "/" + str(out.relative_to(ROOT)).replace("\\", "/")
    return still, round(frames / fps, 1)


def build_evidence_clips(window_end: datetime) -> list:
    """EVIDENCE_CLIPS 의 시각(hour)을 24시간 시각표 위 위치(%)와 날짜가 붙은
    감지 일시로 환산한다. 시각표는 DAY_WINDOW_HOUR 시(어제) 를 0% 로 시작해
    24시간 뒤(오늘 같은 시각) 를 100% 로 끝난다."""
    window_start = window_end - timedelta(days=1)
    clips = []
    for c in EVIDENCE_CLIPS:
        offset_h = (c["hour"] - DAY_WINDOW_HOUR) % 24
        still, length = clip_still(c["src"])
        clips.append({
            "kind": c["kind"],
            "event": c["event"],
            "label": c["label"],
            "time_label": f'{c["hour"]:02d}:00',
            "when_label": (window_start + timedelta(hours=offset_h)).strftime("%m/%d %H:%M"),
            "pct": round(offset_h / 24 * 100, 3),
            "src": "/" + c["src"],
            "still": still,
            "length": length,
        })
    return clips


def build_subtitles(stem: str, segments: list, vad_spans=None) -> list:
    """SUBTITLE_SCRIPTS 에 등록된 GT 텍스트를 세그먼트별로 절 단위로 나눠,
    build_events() 와 동일한 방식(발화 구간 위의 글자 수 비율 추정,
    speech_clock/모듈 docstring 주의 2 참고)으로 절 하나하나의 시작/끝 시각을
    매긴다 — 자막과 점검 표가 서로 다른 타이밍 규칙을 쓰면 어긋나 보이므로
    같은 규칙(speech_clock/speech_weight)을 재사용한다."""
    script = SUBTITLE_SCRIPTS.get(stem)
    if not script or len(script) != len(segments):
        return []
    subtitles = []
    for seg, text in zip(segments, script):
        clauses = [p.strip() for p in re.split(r"[,.]", text) if p.strip()]
        at = speech_clock(vad_spans, seg["start"], seg["end"])
        total_chars = sum(speech_weight(c) for c in clauses) or 1
        cum = 0
        for c in clauses:
            start = at(cum / total_chars)
            cum += speech_weight(c)
            end = at(cum / total_chars)
            subtitles.append({"start": round(start, 2), "end": round(end, 2), "text": c})
    return subtitles


def build_payload(video: Path, schema_path: Path) -> dict:
    stem = video.stem
    scenario_dir = ROOT / "out/scenarios" / stem
    segments = find_json(scenario_dir, "stt.json")
    if not segments:
        raise SystemExit(
            f"[live] {stem} 의 STT 결과가 없습니다 (out/scenarios/{stem}/stt.json). "
            f"먼저 ./run_scenarios.sh {stem} 로 파이프라인을 돌려 두세요.")

    # 03_enhance_audio.py 가 남긴 실제 VAD 발화 구간. 세그먼트 안에 섞여 있는
    # 침묵을 빼고 자막/이벤트 시각을 잡는 데 쓴다 (speech_clock 참고).
    # 없으면 speech_clock 이 세그먼트 전체를 발화로 보고 균등 배분한다.
    enhance = find_json(scenario_dir, "audio_enhance.json") or {}
    vad_spans = enhance.get("segments") or []

    mod = load_slot_fill_module(schema_path)
    events = build_events(mod, segments, vad_spans)
    duration = segments[-1]["end"] if segments else 0
    day_window = build_day_window(duration)

    return {
        "title": mod.SCHEMA["title"],
        "form_id": mod.SCHEMA["form_id"],
        "stem": stem,
        "video_src": "/" + str(video.relative_to(ROOT)).replace("\\", "/"),
        "zones": [{"key": z, "label": mod.SCHEMA["zone_labels"][z]} for z in mod.SCHEMA["zones"]],
        "items": [{"key": i["key"], "label": i["label"]} for i in mod.SCHEMA["items"]],
        "segments": [{"start": s["start"], "end": s["end"]} for s in segments],
        "events": events,
        "duration": duration,
        "day_window": day_window,
        "measure_ng": MEASURE_NG,   # 11단계 보고서가 판정 기준을 적는 데 쓴다
        "evidence_clips": build_evidence_clips(datetime.fromisoformat(day_window["window_end_iso"])),
        "subtitles": build_subtitles(stem, segments, vad_spans),
    }


PAGE_TEMPLATE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>__TITLE__ — 실시간 보고서</title>
<style>
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin:0; font-family:Arial,'Malgun Gothic',sans-serif; color:#263238; background:#ECEFF1; }
.wrap { display:flex; height:100vh; }
/* 좌우를 따로 스크롤시킨다 — 오른쪽 표를 내려도 영상과 24시간 감시 패널은 화면에 남는다. */
.left { flex:0 0 62%; background:#111; display:flex; flex-direction:column; padding:20px 24px; gap:10px; overflow-y:auto; }
.video-wrap { position:relative; width:100%; flex:0 0 auto; }
video { width:100%; max-height:52vh; background:#000; border-radius:6px; display:block; }
.subtitle-overlay { position:absolute; left:0; right:0; bottom:6%; display:flex; justify-content:center; padding:0 5%; pointer-events:none; }
.subtitle-overlay span { display:inline-block; background:rgba(0,0,0,.72); color:#fff; font-size:80px; font-weight:600; padding:8px 18px; border-radius:6px; line-height:1.4; text-align:center; max-width:100%; }
.status { display:flex; align-items:baseline; gap:16px; flex:0 0 auto; }
.hint { color:#90A4AE; font-size:14px; }
.mic { flex:0 0 auto; margin-left:2px; font-size:16px; color:#78909C; transition:color .2s; }
.mic.active { color:#FF5252; font-weight:700; }
.right { flex:1; padding:28px 32px; overflow-y:auto; }
h1 { font-size:28px; margin:0 0 4px; }
.sub { color:#546E7A; font-size:16px; margin-bottom:16px; }

.tiles { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:18px; }
.tile { background:#fff; border:1px solid #D8DEE1; border-top:4px solid #00897B; border-radius:8px; padding:10px 12px; }
.tile.watch { border-top-color:#1565C0; } .tile.entry { border-top-color:#5E35B1; }
.tile .tag { display:block; font-size:14px; font-weight:700; color:#37474F; }
.tile b { display:block; font-size:32px; line-height:1.25; color:#00897B; }
.tile.watch b { color:#1565C0; } .tile.entry b { color:#5E35B1; }
.tile b small { font-size:14px; font-weight:400; color:#607D8B; margin-left:5px; }
.tile em { display:block; font-style:normal; font-size:13px; color:#607D8B; }
table { border-collapse:collapse; width:100%; font-size:18px; }
th { background:#00897B; color:#fff; text-align:left; padding:12px 14px; position:sticky; top:0; }
td { border-bottom:1px solid #D8DEE1; padding:12px 14px; background:#fff; }
.state { font-weight:700; }
.state-ok { color:#00897B; } .state-warn { color:#F9A825; } .state-ng { color:#D32F2F; } .state-unfilled { color:#90A4AE; }
.flash { animation: pop .9s ease; }
@keyframes pop { 0% { background:#FFF59D; } 100% { background:transparent; } }

/* ---- 24시간 영상·음향 감시 패널 (영상 아래, 어두운 배경) ---- */
.watch-panel { flex:0 0 auto; background:#1B2024; border:1px solid #2E363C; border-radius:8px; padding:14px 16px 12px; color:#ECEFF1; }
.watch-head { display:flex; align-items:baseline; gap:12px; margin-bottom:10px; }
.watch-head b { font-size:19px; }
.watch-head span { font-size:14px; color:#90A4AE; }
.tl-row { display:flex; align-items:center; gap:10px; margin-bottom:6px; }
.tl-label { flex:0 0 72px; font-size:14px; font-weight:700; color:#CFD8DC; }
.tl-track { flex:1; position:relative; height:30px; border:1px solid #37414A; border-radius:4px;
  background:#232A2F repeating-linear-gradient(90deg, transparent 0, transparent calc(12.5% - 1px),
    #37414A calc(12.5% - 1px), #37414A 12.5%); }
.tl-pin { position:absolute; top:3px; bottom:3px; display:flex; align-items:center; padding:0 11px;
  border:0; border-radius:12px; color:#fff; font-size:13px; font-weight:700; font-family:inherit; white-space:nowrap; }
button.tl-pin { cursor:pointer; }
button.tl-pin:hover { filter:brightness(1.2); }
.tl-pin.entry, .chip.entry { background:#7E57C2; }
.tl-pin.noise, .chip.noise { background:#1E88E5; }
.tl-pin.inspect { background:#00897B; }
.tl-pin.inspect.live { animation:pulse 1.1s ease-in-out infinite; }
@keyframes pulse { 50% { box-shadow:0 0 0 5px rgba(38,166,154,.35); } }
.tl-axis { position:relative; height:18px; margin-left:82px; font-size:12px; color:#78909C; }
.tl-axis span { position:absolute; top:0; font-variant-numeric:tabular-nums; }
.watch-log { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:8px; }
.watch-group h3 { margin:0 0 6px; font-size:15px; color:#CFD8DC; }
.watch-group h3 small { font-weight:400; color:#90A4AE; margin-left:6px; }
.watch-card { display:flex; gap:12px; width:100%; padding:8px; margin-bottom:6px; text-align:left; cursor:pointer;
  background:#232A2F; border:1px solid #37414A; border-radius:6px; color:inherit; font-family:inherit; }
.watch-card:hover { border-color:#78909C; }
.thumb { position:relative; flex:0 0 136px; aspect-ratio:16/9; border-radius:4px; overflow:hidden; background:#000; }
.thumb img { width:100%; height:100%; object-fit:cover; display:block; }
.thumb::after { content:"▶"; position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  color:#fff; font-size:22px; background:rgba(0,0,0,.28); }
.watch-card-body { min-width:0; font-size:14px; line-height:1.5; }
.chip { display:inline-block; padding:1px 9px; border-radius:10px; color:#fff; font-size:12.5px; font-weight:700; }
.watch-when { font-weight:700; margin-left:7px; }
.watch-meta { color:#90A4AE; font-size:13px; }
.watch-empty { color:#78909C; font-size:14px; padding:8px 0; }
.watch-note { color:#78909C; font-size:12.5px; margin-top:4px; }
.clip-modal-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.65); display:none;
  align-items:center; justify-content:center; z-index:1000; }
.clip-modal-backdrop.open { display:flex; }
.clip-modal { width:50vw; height:50vh; background:#111; border-radius:10px; overflow:hidden;
  box-shadow:0 16px 48px rgba(0,0,0,.5); display:flex; flex-direction:column; }
.clip-modal-head { display:flex; align-items:center; justify-content:space-between; padding:10px 16px;
  background:#1c1c1c; color:#ECEFF1; font-size:15px; flex:0 0 auto; }
.clip-modal-head button { background:none; border:none; color:#ECEFF1; font-size:22px; cursor:pointer; line-height:1; }
.clip-modal video { flex:1 1 auto; width:100%; min-height:0; background:#000; }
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
<div class="wrap">
  <div class="left">
    <div class="video-wrap">
      <video id="player" controls src="__VIDEO_SRC__"></video>
      <div class="subtitle-overlay" id="subtitle-overlay"></div>
    </div>
    <div class="status">
      <span class="mic" id="mic">● 음성 대기 중</span>
      <span class="hint">재생하면 항목이 발화되는 순간마다 오른쪽 표가 하나씩 실시간으로 채워집니다</span>
    </div>
    <section class="watch-panel">
      <div class="watch-head"><b>24시간 영상·음향 감시</b><span id="watch-window"></span></div>
      <div class="tl-row"><span class="tl-label">영상 감시</span><div class="tl-track" id="video-track"></div></div>
      <div class="tl-row"><span class="tl-label">음향 감시</span><div class="tl-track" id="audio-track"></div></div>
      <div class="tl-row"><span class="tl-label">음성 점검</span><div class="tl-track" id="voice-track"></div></div>
      <div class="tl-axis" id="tl-axis"></div>
      <div class="watch-log" id="watch-log"></div>
      <div class="watch-note">표시나 카드를 누르면 그 시각의 확인 클립이 재생됩니다 · 표시가 없는 시간대는 '이상 없음'이 아니라 확보된 확인 클립이 없는 구간입니다.</div>
    </section>
  </div>
  <div class="right">
    <h1>__TITLE__</h1>
    <div class="sub">시나리오 __STEM__ · 음성 점검 보고 + 24시간 영상·음향 감시 + 출입 감지 기록</div>
    <div class="tiles">
      <div class="tile voice"><span class="tag">음성 점검 보고</span>
        <b><span id="voice-count">0</span><small id="voice-total"></small></b>
        <em id="voice-sub">발화 대기 중</em></div>
      <div class="tile watch"><span class="tag">24시간 영상·음향 감시</span>
        <b><span id="watch-count">0</span><small>건 감지</small></b>
        <em id="watch-sub"></em></div>
      <div class="tile entry"><span class="tag">출입 감지 기록</span>
        <b><span id="entry-count">0</span><small>건</small></b>
        <em id="entry-sub"></em></div>
    </div>
    <table>
      <thead><tr><th>구역</th><th>점검 항목</th><th>상태</th></tr></thead>
      <tbody id="report-body"></tbody>
    </table>
    <button class="finish" id="finish-btn">점검 완료 · 최종 보고서 생성</button>
  </div>
</div>
<svg id="fx-layer" aria-hidden="true">
  <defs>
    <marker id="fx-arrow-ok" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#00897B"/></marker>
    <marker id="fx-arrow-warn" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#F9A825"/></marker>
    <marker id="fx-arrow-ng" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#D32F2F"/></marker>
  </defs>
</svg>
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
const STATE_TEXT = {OK:"정상", WARN:"주의", NG:"이상", UNFILLED:"미보고"};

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

// "음성 점검 보고" 요약 타일 — 표와 같은 이벤트로 채워지므로 재생을 따라 올라간다.
const filled = new Map();   // "구역-항목" -> 최종 상태
const voiceTotal = DATA.zones.length * DATA.items.length;
document.getElementById("voice-total").textContent = `/ ${voiceTotal} 항목`;
function updateVoiceTile() {
  const n = {OK: 0, WARN: 0, NG: 0};
  for (const state of filled.values()) n[state]++;
  document.getElementById("voice-count").textContent = filled.size;
  document.getElementById("voice-sub").textContent = filled.size
    ? `정상 ${n.OK} · 주의 ${n.WARN} · 이상 ${n.NG}` : "발화 대기 중";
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
  updateVoiceTile();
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
  updateVoiceTile();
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
  // 24시간 시각표는 "지난 24시간" 기준 고정 축이라, 재생 위치를 따라 움직이는
  // 재생헤드를 두지 않는다 — 이 짧은 클립 재생과는 별개의 축이다. 대신 시각표
  // 끝의 "순회 점검" 표시만 발화 중에 깜빡여, 지금 재생이 그 시점임을 알린다.
  inspectPin.classList.toggle("live", active);
  updateSubtitle(t);
}

// timeupdate 는 초당 4회 남짓(250ms 간격)으로만 올라와서, 자막 계산이 정확해도
// 화면에 뜨는 건 그만큼 늦는다. 프레임 단위로 재생 위치를 읽어 갱신한다.
// requestVideoFrameCallback 은 "실제로 화면에 그려진 프레임"의 시각
// (meta.mediaTime)을 주므로 currentTime 보다 정확하다 — 없는 브라우저에서는
// requestAnimationFrame 으로 떨어뜨린다.
// 일시정지 중에는 새 프레임이 없어 콜백이 그대로 대기하다가 재생을 누르면
// 이어서 깨어나므로, 따로 재시작시킬 필요가 없다.
const schedule = video.requestVideoFrameCallback
  ? () => video.requestVideoFrameCallback((_, meta) => { sync(meta.mediaTime); schedule(); })
  : () => requestAnimationFrame(() => { sync(video.currentTime); schedule(); });
schedule();
video.addEventListener("seeked", () => { resetView(); idx = 0; shownCue = null; sync(video.currentTime); });

// ---- 24시간 영상·음향 감시 패널 ----
// 시각표와 감지 카드는 재생 중인 이 영상 안에서 실시간으로 뭔가를 탐지해
// 채우는 게 아니다 — "지난 24시간" 기준으로 확보해 둔 확인 클립(아래
// evidence_clips)만 그 시각 위치에 얹어 보여준다. 그래서 재생 위치를
// 따라가는 재생헤드는 두지 않는다.
const EVENT_TEXT = {entry: "출입 감지", noise: "이상 소음"};
const KIND_TEXT = {video: "영상", audio: "음향"};
const clips = [...DATA.evidence_clips].sort((a, b) => a.pct - b.pct);
const entryClips = clips.filter(c => c.event === "entry");
const otherClips = clips.filter(c => c.event !== "entry");
const eventText = clip => EVENT_TEXT[clip.event] || KIND_TEXT[clip.kind] + " 이상";
const eventClass = clip => clip.kind === "video" ? "entry" : "noise";   // 색은 영상/음향으로 가른다

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
// 시각표 양 끝에 걸린 라벨이 막대 밖으로 삐져나가지 않게 정렬 기준을 바꾼다.
const pinAnchor = pct => pct < 12 ? "translateX(0)" : pct > 88 ? "translateX(-100%)" : "translateX(-50%)";

document.getElementById("watch-window").textContent =
  `${DATA.day_window.window_start_label} ~ ${DATA.day_window.window_end_label} · 24시간`;
const axis = document.getElementById("tl-axis");
for (let n = 0; n <= 8; n++) {   // 3시간 간격 눈금
  const tick = el("span", "", String((DATA.day_window.start_hour + 3 * n) % 24).padStart(2, "0") + ":00");
  tick.style.left = n * 12.5 + "%";
  tick.style.transform = pinAnchor(n * 12.5);
  axis.appendChild(tick);
}
const inspectPin = el("div", "tl-pin inspect",
  DATA.day_window.window_end_label.split(" ")[1] + " 순회 점검 (재생 중인 영상)");
inspectPin.style.left = "100%";
inspectPin.style.transform = "translateX(-100%)";
document.getElementById("voice-track").appendChild(inspectPin);

// 오른쪽 요약 타일 (감시 · 출입 감지)
document.getElementById("watch-count").textContent = clips.length;
document.getElementById("watch-sub").textContent =
  `영상 ${clips.filter(c => c.kind === "video").length} · 음향 ${clips.filter(c => c.kind === "audio").length} · 지난 24시간`;
document.getElementById("entry-count").textContent = entryClips.length;
document.getElementById("entry-sub").textContent = entryClips.length
  ? `최근 ${entryClips[entryClips.length - 1].when_label}` : "확보된 기록 없음";

// ---- 확인 클립 팝업 (수동 첨부 증거 영상) ----
const clipBackdrop = document.getElementById("clip-modal-backdrop");
const clipVideo = document.getElementById("clip-modal-video");
const clipTitle = document.getElementById("clip-modal-title");

function openClip(clip) {
  video.pause();
  clipTitle.textContent = `${clip.when_label} · ${clip.label}`;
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
document.getElementById("clip-modal-close").addEventListener("click", closeClip);
clipBackdrop.addEventListener("click", (e) => { if (e.target === clipBackdrop) closeClip(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeClip(); });

// 시각표 위 표시 — 호버해야 보이던 점 대신 "19:00 출입 감지" 라벨을 그대로 드러낸다.
const CLIP_TRACK_ID = { video: "video-track", audio: "audio-track" };
for (const clip of clips) {
  const track = document.getElementById(CLIP_TRACK_ID[clip.kind]);
  if (!track) continue;
  const pin = el("button", "tl-pin " + eventClass(clip), `${clip.time_label} ${eventText(clip)}`);
  pin.style.left = clip.pct + "%";
  pin.style.transform = pinAnchor(clip.pct);
  pin.title = `${clip.when_label} ${clip.label} — 클릭하면 확인 클립 재생`;
  pin.addEventListener("click", () => openClip(clip));
  track.appendChild(pin);
}

// 시각표 아래 기록 — 출입 감지를 따로 한 묶음으로 세운다.
function clipCard(clip) {
  const card = el("button", "watch-card");
  const thumb = el("div", "thumb");
  if (clip.still) {
    const img = el("img");
    img.src = clip.still;
    img.alt = clip.label + " 감지 장면";
    thumb.appendChild(img);
  }
  const bodyEl = el("div", "watch-card-body");
  const head = el("div");
  head.appendChild(el("span", "chip " + eventClass(clip), eventText(clip)));
  head.appendChild(el("span", "watch-when", clip.when_label));
  bodyEl.appendChild(head);
  bodyEl.appendChild(el("div", "", clip.label));
  bodyEl.appendChild(el("div", "watch-meta",
    `${KIND_TEXT[clip.kind]} 감시` + (clip.length ? ` · 클립 ${Math.round(clip.length)}초` : "")));
  card.appendChild(thumb);
  card.appendChild(bodyEl);
  card.addEventListener("click", () => openClip(clip));
  return card;
}
const watchLog = document.getElementById("watch-log");
for (const [title, list] of [["출입 감지 기록", entryClips], ["영상·음향 이상 감지", otherClips]]) {
  const group = el("div", "watch-group");
  const h3 = el("h3", "", title);
  h3.appendChild(el("small", "", `${list.length}건`));
  group.appendChild(h3);
  if (list.length) list.forEach(clip => group.appendChild(clipCard(clip)));
  else group.appendChild(el("div", "watch-empty", "확보된 확인 클립 없음"));
  watchLog.appendChild(group);
}

// ---- 점검 완료 -> 11단계 최종 보고서 ----
const finishBtn = document.getElementById("finish-btn");
video.addEventListener("ended", () => finishBtn.classList.add("ready"));
finishBtn.addEventListener("click", async () => {
  finishBtn.disabled = true;
  finishBtn.textContent = "보고서 생성 중...";
  try {
    const res = await fetch("/__final_report", {method: "POST"});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    window.open(data.url, "_blank");
    finishBtn.textContent = "점검 완료 · 최종 보고서 생성";
  } catch (e) {
    finishBtn.textContent = "보고서 생성 실패 — " + e.message;
  }
  finishBtn.disabled = false;
});
</script>
</body>
</html>
"""


def render_html(payload: dict) -> str:
    html = PAGE_TEMPLATE
    html = html.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    html = html.replace("__VIDEO_SRC__", payload["video_src"])
    html = html.replace("__TITLE__", payload["title"])
    html = html.replace("__STEM__", payload["stem"])
    return html


def load_final_report_module():
    """11_final_report.py 도 숫자로 시작해 일반 import 가 안 된다. 이 모듈은
    import 시점에 10단계를 부르지 않으므로 순환 참조는 생기지 않는다."""
    spec = importlib.util.spec_from_file_location(
        "final_report_11", ROOT / "src/11_final_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RangeRequestHandler(BaseHTTPRequestHandler):
    """영상 탐색(seek)이 되려면 Range 요청을 처리해야 한다 — 표준
    SimpleHTTPRequestHandler 는 이를 지원하지 않는다."""
    root: Path = ROOT
    payload: dict = None          # "점검 완료" 버튼이 최종 보고서를 만들 때 쓴다
    schema_title: str = ""
    schema_form_id: str = ""

    def _resolve(self):
        rel = urllib.parse.unquote(self.path.split("?", 1)[0]).lstrip("/")
        full = (self.root / rel).resolve()
        if not (full == self.root or self.root in full.parents) or not full.is_file():
            return None
        return full

    def do_GET(self):
        path = self._resolve()
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        size = path.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            start = int(m.group(1)) if m.group(1) else 0
            end = int(m.group(2)) if m.group(2) else size - 1
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/__final_report":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            out = load_final_report_module().write_report(
                self.payload, self.schema_title, self.schema_form_id)
            body = {"url": "/" + str(out.relative_to(ROOT)).replace("\\", "/")}
            print(f"[live] 최종 보고서 생성 -> {out.relative_to(ROOT)}")
            status = HTTPStatus.OK
        except Exception as exc:
            body, status = {"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="data/raw/server_check_1001.mp4")
    ap.add_argument("--schema", default=None,
                    help="생략 시 S1~S5 는 3-rack 스키마, 그 외에는 4-rack 스키마를 자동 선택")
    ap.add_argument("--port", type=int, default=8877)
    ap.add_argument("--no-open", action="store_true", help="브라우저 자동 실행 안 함")
    args = ap.parse_args()

    video_path = ROOT / args.video  # .resolve() 를 쓰지 않는다 — 쓰면 심볼릭 링크(예:
    # data/raw/server_report.mp4 -> 서버보고.mp4)를 실제 대상까지 따라가 버려서
    # stem 이 링크의 ASCII 이름이 아니라 원본의 한글 이름이 돼 버린다.
    if not video_path.exists():
        raise SystemExit(f"[live] 영상을 찾을 수 없습니다: {video_path}")

    if args.schema:
        schema_path = ROOT / args.schema
    else:
        default = "config/checklist_schema_3rack.yaml" if video_path.stem in THREE_RACK_SCENARIOS \
            else "config/checklist_schema.yaml"
        schema_path = ROOT / default

    payload = build_payload(video_path, schema_path)
    out_html = ROOT / "out" / f"live_report_{payload['stem']}.html"
    out_html.write_text(render_html(payload), encoding="utf-8")
    print(f"[live] {len(payload['events'])}개 항목 이벤트 로드 완료 ({payload['stem']})")
    print(f"[live] 페이지 생성 -> {out_html.relative_to(ROOT)}")

    url = f"http://127.0.0.1:{args.port}/{out_html.relative_to(ROOT)}"
    handler = functools.partial(RangeRequestHandler)
    RangeRequestHandler.root = ROOT
    RangeRequestHandler.payload = payload
    RangeRequestHandler.schema_title = payload["title"].replace("일지", "보고서")
    RangeRequestHandler.schema_form_id = payload["form_id"]
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"[live] 서버 시작 -> {url}  (Ctrl-C 로 종료)")
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[live] 종료")
