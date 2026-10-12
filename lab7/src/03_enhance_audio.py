#!/usr/bin/env python3
"""서버실 팬 소음을 제거하고 발화 구간을 뽑아낸다. STT 전 필수 단계.

원본 그대로 STT 에 넣으면 인식이 되지 않는다. IMG_1298.mp4 기준 실측:
    원본   : VAD 발화 구간 0개 (전 구간이 잡음으로 분류됨)
    향상 후 : VAD 발화 구간 37개 / 38.2초

처리
  1) 150Hz 하이패스 — 팬·모터 저역 제거
  2) 정상 잡음 스펙트럼 차감 — 발화가 없는 구간에서 잡음 프로파일 추출
  3) webrtcvad 로 발화 구간 분할 (모델 다운로드 불필요, 오프라인 동작)

사용법:
    python src/03_enhance_audio.py data/IMG_1298_16k.wav
    python src/03_enhance_audio.py data/IMG_1298_16k.wav --noise 0.5 3.0
"""
import argparse
import json
import wave
from pathlib import Path

import noisereduce as nr
import numpy as np
import scipy.signal as sg
import webrtcvad

ROOT = Path(__file__).resolve().parents[1]
HPF_HZ = 150
PROP_DECREASE = 0.95
VAD_AGGR = 2          # 0~3, 클수록 엄격
MIN_SEG = 0.30        # 이보다 짧은 구간은 버림
MERGE_GAP = 0.30      # 이 간격 안이면 한 발화로 병합


def read_wav(p: Path):
    w = wave.open(str(p))
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    w.close()
    return x, sr


def write_wav(p: Path, x: np.ndarray, sr: int):
    x = np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1)
    w = wave.open(str(p), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((x * 32767).astype(np.int16).tobytes())
    w.close()


def pick_noise_window(x, sr, dur=1.5):
    """음성 대역 에너지가 가장 낮은 구간 = 발화가 없을 가능성이 가장 높은 구간."""
    N, hop = 512, 160
    fr = np.lib.stride_tricks.sliding_window_view(x, N)[::hop] * np.hanning(N)
    S = np.abs(np.fft.rfft(fr, axis=1))
    f = np.fft.rfftfreq(N, 1 / sr)
    e = S[:, (f >= 300) & (f < 3400)].mean(1)
    win = int(dur * sr / hop)
    csum = np.convolve(e, np.ones(win) / win, mode="valid")
    i = int(np.argmin(csum))
    return round(i * hop / sr, 2), round((i * hop / sr) + dur, 2)


def vad_segments(x, sr):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    vad = webrtcvad.Vad(VAD_AGGR)
    fr = int(sr * 0.03) * 2
    segs, cur = [], None
    for i in range(0, len(pcm) - fr, fr):
        t = i / 2 / sr
        speech = vad.is_speech(pcm[i:i + fr], sr)
        if speech and cur is None:
            cur = t
        elif not speech and cur is not None:
            if t - cur >= MIN_SEG:
                segs.append([round(cur, 2), round(t, 2)])
            cur = None
    if cur is not None:
        segs.append([round(cur, 2), round(len(pcm) / 2 / sr, 2)])

    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= MERGE_GAP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return merged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--noise", nargs=2, type=float, default=None,
                    metavar=("START", "END"),
                    help="잡음 프로파일 구간(초). 생략 시 자동 선택")
    args = ap.parse_args()

    src = Path(args.wav)
    x, sr = read_wav(src)

    n0, n1 = args.noise if args.noise else pick_noise_window(x, sr)
    noise = x[int(n0 * sr):int(n1 * sr)]

    b, a = sg.butter(4, HPF_HZ / (sr / 2), "highpass")
    xh = sg.filtfilt(b, a, x)
    y = nr.reduce_noise(y=xh, sr=sr, y_noise=sg.filtfilt(b, a, noise),
                        stationary=True, prop_decrease=PROP_DECREASE,
                        n_fft=1024, freq_mask_smooth_hz=300, time_mask_smooth_ms=48)

    out_wav = src.with_name(src.stem + "_enh.wav")
    write_wav(out_wav, y, sr)

    before, after = vad_segments(x, sr), vad_segments(y, sr)
    dur = len(x) / sr
    spoken = sum(b_ - a_ for a_, b_ in after)

    info = {
        "source": src.name,
        "enhanced": out_wav.name,
        "duration_sec": round(dur, 1),
        "noise_profile_sec": [n0, n1],
        "vad_segments_before": len(before),
        "vad_segments_after": len(after),
        "speech_sec": round(spoken, 1),
        "speech_ratio": round(spoken / dur, 3),
        "speech_present": len(after) >= 3 and spoken >= 3.0,
        "segments": after,
    }
    (ROOT / "out/json/audio_enhance.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[enhance] 잡음 프로파일 {n0}~{n1}s → {out_wav.name}")
    print(f"[enhance] VAD 발화 구간  원본 {len(before)}개 → 향상 후 {len(after)}개")
    print(f"[enhance] 발화 {spoken:.1f}s / {dur:.1f}s ({info['speech_ratio']*100:.0f}%)")
    if not info["speech_present"]:
        print("[enhance] 발화가 거의 검출되지 않았습니다. 녹음 조건을 먼저 확인하세요.")
