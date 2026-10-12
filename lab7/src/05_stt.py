#!/usr/bin/env python3
"""점검 발화 -> 텍스트. 원본과 향상본을 함께 돌려 전처리 효과를 수치로 남긴다.

팬 소음 환경에서는 원본 그대로 넣으면 인식이 거의 되지 않는다.
반드시 03_enhance_audio.py 를 먼저 실행할 것.

두 가지 모드
  full     : 파일 전체를 한 번에 인식 (기본, Whisper 자체 VAD 사용)
  segment  : 03단계 VAD 구간만 잘라 인식. 잡음 구간을 아예 넣지 않아
             환각(없는 문장 생성)이 줄고, 구간 시각이 그대로 보존된다.

환각 대책 (3차 개선 — segment 모드)
  VAD 구간이 0.3~2초로 너무 잘게 쪼개져 있으면 Whisper 가 문맥을 못 잡고
  학습 데이터의 캡션 문구를 그대로 뱉는다 ("시청해주셔서 감사합니다", "아멘" 등
  — 유튜브 자막 데이터의 전형적 환각). initial_prompt 로 LEXICON 을 통째로
  넣으면 이 증상이 "1번 랙, 2번 랙, 3번 랙, 정상, 없음, 확인" 같은 용어 나열
  환각으로 바뀔 뿐 없어지지 않고, hotwords 도 동일 문제를 일으키면서 동시에
  no_speech_prob 를 0 에 가깝게 왜곡시켜 신뢰도 필터까지 무력화시킨다
  (실측: 잡음 구간인데 no_speech=0.00 으로 나옴).

  대응 3가지를 함께 적용한다:
    1) 인접 VAD 구간을 합쳐(gap ≤ MERGE_GAP) 문맥을 늘리고, 가장자리를
       살짝 패딩(PAD)해 단어 시작/끝이 잘리지 않게 한다.
    2) 2-pass 디코딩 — 먼저 hotwords 없이 디코딩해 no_speech_prob/avg_logprob
       로 "진짜 발화인지" 를 판정한다(이 판정은 hotwords 로 왜곡되지 않는다).
       실제 발화로 판정된 구간만 hotwords 를 적용해 다시 디코딩해서
       도메인 용어 인식률을 끌어올린다.
    3) full 모드는 내부 VAD 세그먼트 단위로 2-pass 를 적용하기 어려워
       hotwords 없이 신뢰도 필터만 적용한다 (segment 모드 대비 보조 지표).

사용법:
    python src/05_stt.py data/IMG_1298_16k_enh.wav
    python src/05_stt.py data/IMG_1298_16k_enh.wav --mode segment --ab
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_SIZE = "large-v3"
LEXICON = ("전원 램프, 팬 소음, 발열, 케이블 정리, 누수, 결로, "
           "1번 랙, 2번 랙, 3번 랙, 4번 랙, 정상, 이상, 없음, 확인")
NO_SPEECH_THR = 0.6   # 이 이상이면 "발화 아님" 판정 결과로 보고 버린다
LOGPROB_THR = -1.0    # 이보다 낮으면 저신뢰 디코딩으로 보고 버린다
MERGE_GAP = 1.2       # 이 이하 간격이면 인접 VAD 구간을 하나로 합친다 (초)
PAD = 0.2             # 합쳐진 구간 양끝에 더할 여유 (초)


def load_model():
    from faster_whisper import WhisperModel
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def _accept(s):
    """환각 의심 구간 배제: 무음 확신도가 높거나 평균 logprob 이 낮으면 버린다.
    hotwords 를 쓴 디코딩 결과에는 적용하지 말 것 — no_speech_prob 가 왜곡된다."""
    return s.no_speech_prob < NO_SPEECH_THR and s.avg_logprob > LOGPROB_THR


def _merge_spans(spans, gap=MERGE_GAP):
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def run_full(model, wav: Path):
    """hotwords 미사용: 내부 VAD 세그먼트 단위 2-pass 는 어려워 신뢰도 필터만 적용."""
    segments, _ = model.transcribe(
        str(wav), language="ko", beam_size=5,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=400),
        condition_on_previous_text=False,   # 잡음 환경의 환각 연쇄 차단
    )
    return [{"start": round(s.start, 2), "end": round(s.end, 2),
             "text": s.text.strip(),
             "logprob": round(float(s.avg_logprob), 3),
             "no_speech": round(float(s.no_speech_prob), 3)}
            for s in segments if _accept(s)]


def run_segments(model, wav: Path, spans):
    """인접 VAD 구간을 합쳐 문맥을 늘리고, 2-pass 로 인식한다.
    1차(hotwords 없음)로 진짜 발화인지 판정 → 통과한 구간만 2차(hotwords)로
    도메인 용어를 살려 재인식한다."""
    w = wave.open(str(wav))
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    dur = len(x) / sr
    w.close()

    out = []
    for a, b in _merge_spans(spans):
        pa, pb = max(0.0, a - PAD), min(dur, b + PAD)
        chunk = x[int(pa * sr):int(pb * sr)]
        if len(chunk) < sr * 0.3:
            continue

        gate_segs, _ = model.transcribe(chunk, language="ko", beam_size=5,
                                        condition_on_previous_text=False)
        if not any(_accept(s) for s in gate_segs):
            continue   # 신뢰도 낮음 → 잡음/환각으로 보고 버림

        segs, _ = model.transcribe(chunk, language="ko", beam_size=5,
                                   condition_on_previous_text=False,
                                   hotwords=LEXICON)
        text = " ".join(s.text.strip() for s in segs).strip()
        if text:
            out.append({"start": round(pa, 2), "end": round(pb, 2), "text": text})
    return out


def keyword_hits(segs):
    """점검 용어가 몇 개나 살아남았는지 — WER 보다 실사용 지표에 가깝다."""
    vocab = [v.strip() for v in LEXICON.split(",")]
    joined = " ".join(s["text"] for s in segs)
    return sum(1 for v in vocab if v in joined), len(vocab)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="향상본 wav (…_enh.wav)")
    ap.add_argument("--mode", choices=["full", "segment"], default="full")
    ap.add_argument("--ab", action="store_true", help="원본과 비교 실행")
    args = ap.parse_args()

    wav = Path(args.wav)
    model = load_model()

    if args.mode == "segment":
        info = json.loads((ROOT / "out/json/audio_enhance.json").read_text(encoding="utf-8"))
        segs = run_segments(model, wav, info["segments"])
    else:
        segs = run_full(model, wav)

    (ROOT / "out/json/stt.json").write_text(
        json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
    hit, tot = keyword_hits(segs)
    print(f"[stt] 향상본  {len(segs)}구간  점검 용어 {hit}/{tot} 포착")
    for s in segs:
        print(f'  {s["start"]:6.2f}s  {s["text"]}')

    if args.ab:
        raw = wav.with_name(wav.stem.replace("_enh", "") + ".wav")
        if raw.exists():
            rsegs = run_full(model, raw)
            (ROOT / "out/json/stt_raw.json").write_text(
                json.dumps(rsegs, ensure_ascii=False, indent=2), encoding="utf-8")
            rhit, _ = keyword_hits(rsegs)
            print(f"[stt] 원본    {len(rsegs)}구간  점검 용어 {rhit}/{tot} 포착")
            print(f"[stt] 전처리 효과: 용어 포착 {rhit} → {hit}")
