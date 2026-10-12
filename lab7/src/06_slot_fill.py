#!/usr/bin/env python3
"""STT 세그먼트 -> 점검 양식 슬롯 (4개 랙)

규칙 매칭이 1차, 미매칭 발화만 SLM 보완 대상으로 남긴다.
언급되지 않은 항목은 UNFILLED 로 유지한다. 임의로 정상 처리하지 않는다.

SLM 보완 단계 (2차)
  규칙 매칭은 정확한 어휘만 잡아낸다. STT 오인식으로 어휘 자체가 깨진 발화
  ("누수"→"무수", "랙"→"넥/맥/렉" 등)는 규칙으로 못 잡고 그대로 미매칭 처리된다.
  이런 미매칭 발화만 로컬 SLM(Ollama, exaone3.5:7.8b)에 넘겨 문맥으로 재해석한다.
  2.4b 로 실측 테스트해봤더니 애매한 발화에서 환각을 냈다("소음 에디팅"→근거 없이
  rack_temp:WARN 지어냄, "무수 없음"→엉뚱하게 rack_temp:OK). 이 단계는 STT 처럼
  병목이 아니라 미매칭 발화 몇 건에만 붙는 곁가지라 7.8b 의 속도 비용은 감당할
  만하고, 안정성 차이가 더 크다.
  이미 규칙 매칭으로 채워진 슬롯은 SLM 이 덮어쓰지 않는다 — SLM 은 어디까지나
  "규칙이 놓친 것만" 보완하는 2차 안전망이다. 모호한 발화는 채우지 말고
  버리도록(빈 JSON) 강하게 지시한다 — 과소 채움이 거짓 정상보다 낫다.
  slots.json 에는 어떤 슬롯이 SLM 추정인지 source 필드로 남겨 추적 가능하게 한다.
  Ollama 가 꺼져 있으면 이 단계는 건너뛰고 규칙 매칭 결과만 사용한다(--no-llm 과 동일).

사용법:
    python src/06_slot_fill.py out/json/stt.json
    python src/06_slot_fill.py out/json/stt.json --no-llm
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# --schema 는 다른 옵션보다 먼저 읽어야 한다 — SCHEMA 를 모듈 전역으로 바로 쓰기 때문.
_schema_path = sys.argv[sys.argv.index("--schema") + 1] if "--schema" in sys.argv \
    else "config/checklist_schema.yaml"
SCHEMA = yaml.safe_load((ROOT / _schema_path).read_text(encoding="utf-8"))
VALID_STATES = {"OK", "WARN", "NG"}

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "exaone3.5:7.8b"

LLM_PROMPT = """너는 서버실 점검 음성인식(STT) 결과를 보정하는 보조 도구다. 소음환경 STT라 발음이 비슷한 단어로 잘못 인식된 경우가 많다 (예: 랙→넥/맥/렉, 누수→무수).

점검 항목 목록:
{schema}

현재 구역: {zone}
발화(STT 결과, 오류 포함 가능): "{text}"

규칙:
- 목록에 없는 항목은 만들지 마라.
- 상태는 반드시 OK, WARN, NG 중 하나 (다른 값·중첩 객체 금지).
- 발화가 특정 항목 하나를 명확히 가리키고 그 상태까지 말하는 경우에만 채워라.
  항목명이나 "정상/없음/확인" 같은 단어가 문맥 없이 여러 개 나열만 되어
  있고 무엇의 상태인지 불분명하면 절대 추측하지 말고 반드시 빈 객체 {{}} 를 반환하라.
  (예: "1번 랙, 2번 랙, 3번 랙, 정상, 없음, 확인" 처럼 항목명 없이 랙 번호와
  일반 단어만 나열된 경우 → {{}})
- 점검과 무관한 잡음/인사말이면 빈 객체 {{}} 반환.
- 확신이 없으면 넣지 말고 생략하는 쪽을 택하라. 과소 채움이 과다 채움보다 낫다.

JSON 객체로만 답하라. 예: {{"cable": "OK"}}"""


def _schema_desc():
    lines = []
    for item in SCHEMA["items"]:
        states = ", ".join(f"{w}→{c}" for w, c in item["states"].items())
        lines.append(f"- {item['key']} ({item['label']}): {states}")
    return "\n".join(lines)


def init_slots():
    return {z: {i["key"]: {"state": "UNFILLED", "raw": "", "ts": None}
                for i in SCHEMA["items"]} for z in SCHEMA["zones"]}


CLAUSE_WINDOW = 3   # 항목 언급 뒤 상태어를 찾을 때 살펴볼 절(clause) 개수


def _clauses(seg):
    """05단계에서 인접 VAD 구간을 합치면서 한 세그먼트에 랙 여러 개·항목
    여러 개가 같이 들어올 수 있다("2번 랙, 온도, 정상입니다... 3번 랙, ...").
    쉼표/마침표로 절 단위로 쪼개야 구역 전환과 항목 상태를 절 단위로 따라갈 수
    있다 — 세그먼트 전체를 하나로 보고 매칭하면 다른 항목의 "정상" 이나
    이전 랙 번호가 엉뚱하게 묻어 들어온다."""
    return [{"text": p.strip(), "start": seg["start"], "end": seg["end"]}
            for p in re.split(r"[,.]", seg["text"]) if p.strip()]


def detect_zone(text, current):
    for zone, keys in SCHEMA["zone_aliases"].items():
        if any(k in text for k in keys):
            return zone
    return current


def is_negated(text):
    """'이상 없습니다' 류를 상태 어간 매칭보다 먼저 잡는다."""
    return any(n in text for n in SCHEMA.get("negations", []))


def _item_window(clauses, i, item):
    """항목이 언급된 절(i)부터 최대 CLAUSE_WINDOW 개 절을 상태어 탐색 범위로
    넓히되, 그 사이에 "다른" 항목이 먼저 언급되는 절이 나오면 거기서 멈춘다.
    안 그러면 뒤 절의 부정 표현("팬 소음 이상 없습니다")이나 상태어("전원
    램프 정상입니다")가 지금 판정 중인 항목에 엉뚱하게 묻어 들어온다 —
    실제로 "온도 조금 높습니다" 바로 뒤에 "팬 소음 이상 없습니다"가 오면
    온도 항목이 그 "이상 없"에 걸려 WARN 이 아니라 OK 로 잘못 채워졌었다."""
    other_aliases = [a for other in SCHEMA["items"] if other is not item for a in other["aliases"]]
    texts = [clauses[i]["text"]]
    for j in range(i + 1, min(i + CLAUSE_WINDOW, len(clauses))):
        if any(a in clauses[j]["text"] for a in other_aliases):
            break
        texts.append(clauses[j]["text"])
    return " ".join(texts)


def fill(segments):
    """세그먼트마다 절(clause) 단위로 쪼개 구역 추적과 항목/상태 매칭을 같이
    진행한다. 항목이 언급된 절부터 CLAUSE_WINDOW 개 절만 상태어 탐색 범위로
    삼아 같은 세그먼트 안의 다른 항목이 섞여 들어오지 않게 한다. 윈도우는
    세그먼트 경계를 넘지 않는다 — 넘으면 다음 STT 구간(다른 시점의 다른 발화)
    의 "정상입니다" 가 엉뚱하게 묻어 들어온다."""
    slots, zone, unmatched = init_slots(), SCHEMA["zones"][0], []

    for seg in segments:
        clauses = _clauses(seg)
        for i, c in enumerate(clauses):
            zone = detect_zone(c["text"], zone)
            mentioned = resolved = False
            for item in SCHEMA["items"]:
                if not any(a in c["text"] for a in item["aliases"]):
                    continue
                mentioned = True
                window = _item_window(clauses, i, item)
                if is_negated(window):
                    slots[zone][item["key"]] = {"state": "OK", "raw": c["text"],
                                                "ts": c["start"], "source": "rule"}
                    resolved = True
                    continue
                for word, code in item["states"].items():
                    if word in window:
                        slots[zone][item["key"]] = {"state": code, "raw": c["text"],
                                                    "ts": c["start"], "source": "rule"}
                        resolved = True
                        break
            if mentioned and not resolved:
                unmatched.append({"zone": zone, "start": c["start"], "end": c["end"], "text": c["text"]})
    return slots, unmatched


def llm_infer(zone: str, text: str) -> dict:
    """미매칭 발화 하나를 SLM 에 넘겨 {item_key: state} 를 얻는다.
    Ollama 미가동/오류/형식 이상 시 빈 dict 를 돌려준다 — 실패는 조용히 무시하고
    규칙 매칭 결과만 유지한다(안전 기본값)."""
    zone_label = SCHEMA["zone_labels"].get(zone, zone)
    prompt = LLM_PROMPT.format(schema=_schema_desc(), zone=zone_label, text=text)
    body = json.dumps({
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": "json", "stream": False, "options": {"temperature": 0},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                  headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = json.loads(resp.read())["message"]["content"]
        parsed = json.loads(content)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError):
        return {}
    item_keys = {i["key"] for i in SCHEMA["items"]}
    return {k: v for k, v in parsed.items() if k in item_keys and v in VALID_STATES}


def llm_fill(slots, unmatched):
    """규칙 매칭이 놓친 미매칭 발화만 SLM 으로 보완한다.
    이미 채워진 슬롯은 절대 덮어쓰지 않는다.
    반환값: (채운 슬롯 수, 해결된 발화 수)"""
    filled = resolved = 0
    for u in unmatched:
        zone, text = u["zone"], u["text"]
        hit = False
        for key, state in llm_infer(zone, text).items():
            if slots[zone][key]["state"] == "UNFILLED":
                slots[zone][key] = {"state": state, "raw": text,
                                    "ts": u["start"], "source": "llm"}
                filled += 1
                hit = True
        resolved += hit
    return filled, resolved


def stats(slots):
    total = sum(len(v) for v in slots.values())
    filled = sum(1 for v in slots.values() for s in v.values()
                 if s["state"] != "UNFILLED")
    ng = [(z, k) for z, v in slots.items() for k, s in v.items()
          if s["state"] in ("NG", "WARN")]
    return {"total": total, "filled": filled,
            "fill_rate": round(filled / total, 3), "flagged": ng}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stt_json")
    ap.add_argument("--no-llm", action="store_true",
                    help=f"SLM 보완 단계 건너뛰기 (기본: {OLLAMA_MODEL} 사용 시도)")
    ap.add_argument("--schema", default="config/checklist_schema.yaml",
                    help="이미 모듈 로드 시점에 적용됨 (여기서는 --help 표시용)")
    args = ap.parse_args()

    segs = json.loads(Path(args.stt_json).read_text(encoding="utf-8"))
    slots, unmatched = fill(segs)

    llm_filled = llm_resolved = 0
    if not args.no_llm and unmatched:
        llm_filled, llm_resolved = llm_fill(slots, unmatched)

    st = stats(slots)

    out = ROOT / "out/json/slots.json"
    out.write_text(json.dumps({"slots": slots, "unmatched": unmatched, "stats": st},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f'[slot] 규칙 매칭 {st["filled"] - llm_filled}건'
          + (f'  + SLM 보완 {llm_filled}건' if not args.no_llm else '')
          + f'  = 기입 {st["filled"]}/{st["total"]} ({st["fill_rate"]*100:.0f}%)'
          f'  미매칭 발화 {len(unmatched) - llm_resolved}건')
    for z, k in st["flagged"]:
        print(f'  이상 항목: {SCHEMA["zone_labels"][z]} / {k}')
    if unmatched:
        print("  → 미매칭 발화는 SLM 보완 단계로 전달 (스키마 밖 키는 폐기)")
