#!/usr/bin/env python3
"""서버실 상시 팬 소음 기준선 대비 '튄 소리'를 검출한다.

소리의 종류는 판정하지 않는다. 언제 몇 번 튀었는지까지만 산출한다.
(종류 판별은 음향 전문 파트너 영역으로 남겨둔 항목)

밴드 구성
  low  60-300Hz    : 팬·모터 상시 소음. 여기 에너지는 기준선으로만 사용
  mid  300-3400Hz  : 사람 목소리 및 대부분의 이벤트음
  high 3400-7000Hz : 금속성 타격·마찰음

사용법:
    python src/03_audio_events.py data/IMG_1298_16k.wav
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/zones.json").read_text(encoding="utf-8"))
N, HOP = 1024, 512
K = 6.0               # 기준선 + K*MAD 초과 시 이벤트 후보
MIN_DUR = 0.20        # 이 시간 이상 지속돼야 이벤트로 인정
MERGE_GAP = 1.0       # 이 간격 안의 후보는 한 건으로 병합


def bands(wav: Path):
    w = wave.open(str(wav))
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    w.close()
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N), axis=1))
    f = np.fft.rfftfreq(N, 1 / sr)
    t = np.arange(len(spec)) * HOP / sr
    return t, {
        "low": spec[:, (f >= 60) & (f < 300)].mean(1),
        "mid": spec[:, (f >= 300) & (f < 3400)].mean(1),
        "high": spec[:, (f >= 3400) & (f < 7000)].mean(1),
    }


def detect(t, band, warmup):
    m = t >= warmup
    t, v = t[m], band[m]
    base = np.median(v)
    mad = np.median(np.abs(v - base)) + 1e-9
    thr = base + K * mad
    hot = v > thr

    events, i = [], 0
    while i < len(hot):
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < len(hot) and hot[j]:
            j += 1
        if t[j - 1] - t[i] >= MIN_DUR:
            events.append({"start": round(float(t[i]), 2),
                           "end": round(float(t[j - 1]), 2),
                           "peak_ratio": round(float(v[i:j].max() / base), 2)})
        i = j

    merged = []
    for e in events:
        if merged and e["start"] - merged[-1]["end"] <= MERGE_GAP:
            merged[-1]["end"] = e["end"]
            merged[-1]["peak_ratio"] = max(merged[-1]["peak_ratio"], e["peak_ratio"])
        else:
            merged.append(e)
    return merged, float(base), float(thr)


if __name__ == "__main__":
    wav = Path(sys.argv[1])
    warmup = CFG["warmup_sec"]
    t, bd = bands(wav)

    result, lines = {}, []
    for name in ("mid", "high"):
        ev, base, thr = detect(t, bd[name], warmup)
        result[name] = {"baseline": round(base, 5), "threshold": round(thr, 5),
                        "events": ev}
        lines.append(f"{name}: {len(ev)}건")

    all_ev = sorted(result["mid"]["events"] + result["high"]["events"],
                    key=lambda e: e["start"])
    fan = float(np.median(bd["low"][t >= warmup]))

    # 발화 존재 판정은 밴드 비율이 아니라 03단계 VAD 결과를 신뢰한다.
    # 팬 소음이 음성 대역까지 덮으면 밴드 비율은 발화를 놓친다.
    enh = ROOT / "out/json/audio_enhance.json"
    speech = json.loads(enh.read_text(encoding="utf-8")) if enh.exists() else {}

    event_times = ", ".join(f"{e['start']:.0f}s" for e in all_ev)
    out = {"duration_sec": round(float(t[-1]), 1),
           "fan_baseline_low": round(fan, 4),
           "speech_sec": speech.get("speech_sec"),
           "speech_present": bool(speech.get("speech_present", False)),
           "bands": result,
           "summary": (f"이상 소음 {len(all_ev)}회 ({event_times})"
                       if all_ev else "이상 소음 없음")}
    (ROOT / "out/json/audio_events.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[audio] {out['duration_sec']}s  " + "  ".join(lines))
    print(f"[audio] 발화 {out['speech_sec']}s → "
          f"{'발화 포함' if out['speech_present'] else '발화 미검출 — 03단계 먼저 실행'}")
    print(f"[audio] {out['summary']}")
