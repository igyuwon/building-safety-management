#!/usr/bin/env python3
"""대본(config/script.yaml) 대비 실제 기입 결과를 채점한다.

WER 은 참고용으로만 낸다. 실사용 판정은 아래 세 값으로 한다.
    항목 기입률   : 대본에서 말한 항목 중 양식에 채워진 비율
    상태 정확도   : 채워진 항목의 상태값이 대본과 일치한 비율
    거짓 정상률   : 대본에 없거나 이상인 항목이 정상으로 채워진 비율  ← 0 이어야 함

사용법:
    python src/08_eval_stt.py
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_schema_path = sys.argv[sys.argv.index("--schema") + 1] if "--schema" in sys.argv \
    else "config/checklist_schema.yaml"
SCHEMA = yaml.safe_load((ROOT / _schema_path).read_text(encoding="utf-8"))
SCRIPT = yaml.safe_load((ROOT / "config/script.yaml").read_text(encoding="utf-8"))


def main():
    slots = json.loads((ROOT / "out/json/slots.json").read_text(encoding="utf-8"))["slots"]
    gt = SCRIPT["expected"]          # {zone: {item_key: 기대 상태코드}}

    spoken = filled = correct = false_ok = 0
    misses, wrongs = [], []

    for zone, items in gt.items():
        for key, expect in items.items():
            spoken += 1
            got = slots.get(zone, {}).get(key, {}).get("state", "UNFILLED")
            if got == "UNFILLED":
                misses.append((zone, key, expect))
                continue
            filled += 1
            if got == expect:
                correct += 1
            else:
                wrongs.append((zone, key, expect, got))
                if got == "OK" and expect != "OK":
                    false_ok += 1

    # 대본에 없는 항목이 정상으로 채워진 경우도 거짓 정상
    for zone, items in slots.items():
        for key, s in items.items():
            if s["state"] == "OK" and key not in gt.get(zone, {}):
                false_ok += 1
                wrongs.append((zone, key, "미발화", "OK"))

    report = {
        "spoken_items": spoken,
        "fill_rate": round(filled / spoken, 3) if spoken else 0,
        "state_accuracy": round(correct / filled, 3) if filled else 0,
        "false_ok_count": false_ok,
        "false_ok_rate": round(false_ok / spoken, 3) if spoken else 0,
        "misses": misses,
        "wrongs": wrongs,
    }
    (ROOT / "out/json/eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f'항목 기입률   {report["fill_rate"]*100:5.1f}%  (목표 90%)')
    print(f'상태 정확도   {report["state_accuracy"]*100:5.1f}%  (목표 95%)')
    print(f'거짓 정상     {false_ok}건            (목표 0건)')
    if misses:
        print("\n미기입:")
        for z, k, e in misses:
            print(f"  {SCHEMA['zone_labels'][z]} / {k} (기대 {e})")
    if wrongs:
        print("\n불일치:")
        for z, k, e, g in wrongs:
            print(f"  {SCHEMA['zone_labels'][z]} / {k}: 기대 {e} → 기입 {g}")


if __name__ == "__main__":
    main()
