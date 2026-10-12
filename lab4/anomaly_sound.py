#!/usr/bin/env python3
"""
서버실 이상음 합성 및 자동 라벨링 재생 도구
~/naver/exp8/tools/anomaly_sound.py

사용법:
    # 1) 음원 생성 -> ~/naver/exp8/data/anomaly_src/*.wav + manifest.csv
    python anomaly_sound.py gen

    # 2) 무인 재생 세션 (랜덤 간격) -> data/labels/scenarios.csv 자동 기록
    python anomaly_sound.py play --hours 8 --min-gap 300 --max-gap 1800

    # 3) 특정 음원 1회 재생
    python anomaly_sound.py play --once fan_friction_01.wav

의존성: numpy, scipy, soundfile  (재생: sounddevice 또는 aplay)
    pip install numpy scipy soundfile sounddevice
"""

import argparse
import csv
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

import numpy as np
from scipy import signal

SR = 48000
KST = timezone(timedelta(hours=9))

BASE = os.path.expanduser("~/naver/exp8")
SRC_DIR = os.path.join(BASE, "data", "anomaly_src")
LABEL_CSV = os.path.join(BASE, "data", "labels", "scenarios.csv")


# ─────────────────────────────────────────────────────────
# 합성 유틸
# ─────────────────────────────────────────────────────────
def _t(dur):
    return np.arange(int(SR * dur)) / SR


def _bandpass(x, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def _normalize(x, target_rms=0.05):
    rms = np.sqrt(np.mean(x**2)) + 1e-12
    return (x * (target_rms / rms)).astype(np.float32)


def _fade(x, ms=30):
    n = int(SR * ms / 1000)
    if len(x) < 2 * n:
        return x
    env = np.ones(len(x))
    env[:n] = np.linspace(0, 1, n)
    env[-n:] = np.linspace(1, 0, n)
    return x * env


def _decaying_resonance(freq, dur, tau):
    t = _t(dur)
    return np.sin(2 * np.pi * freq * t) * np.exp(-t / tau)


# ─────────────────────────────────────────────────────────
# 이상음 생성기
# ─────────────────────────────────────────────────────────
def beep_alarm(dur=6.0, freq=3000, on=0.15, off=0.35):
    """UPS/PDU 경보 비프 — 돌발형, 주기적 스파이크"""
    t = _t(dur)
    tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
    period = on + off
    gate = ((t % period) < on).astype(float)
    gate = signal.filtfilt(*signal.butter(2, 200, fs=SR), gate)  # 클릭 방지
    return _normalize(_fade(tone * gate), 0.08)


def fan_friction(dur=90.0, rpm=2400):
    """팬 가드 접촉 마찰음 — 지속형, 회전 주기로 AM 변조된 고주파 노이즈"""
    t = _t(dur)
    rot = rpm / 60.0
    noise = _bandpass(np.random.randn(len(t)), 2000, 9000)
    # 회전당 1회 스치는 날카로운 펄스형 엔벨로프
    phase = (t * rot) % 1.0
    env = 0.25 + 0.75 * np.exp(-((phase - 0.5) ** 2) / (2 * 0.03**2))
    hiss = _bandpass(np.random.randn(len(t)), 1000, 4000) * 0.15
    return _normalize(_fade(noise * env + hiss), 0.045)


def bearing_fault(dur=60.0, rpm=2400, bpfo_ratio=4.2):
    """베어링 결함음 — 지속형, BPFO 임펄스열 + 공진"""
    t = _t(dur)
    rot = rpm / 60.0
    impulse_freq = rot * bpfo_ratio
    train = np.zeros(len(t))
    idx = (np.arange(0, dur, 1.0 / impulse_freq) * SR).astype(int)
    train[idx[idx < len(t)]] = 1.0
    reso = _decaying_resonance(3200, 0.02, 0.004)
    x = signal.fftconvolve(train, reso)[: len(t)]
    base = 0.3 * np.sin(2 * np.pi * rot * t) + 0.15 * np.sin(2 * np.pi * rot * 2 * t)
    return _normalize(_fade(x + base), 0.04)


def fan_imbalance(dur=60.0, rpm=2400):
    """팬 불균형 — 지속형, 회전 기본주파수와 배음 강조 + 미세 워블"""
    t = _t(dur)
    rot = rpm / 60.0
    wobble = 1 + 0.01 * np.sin(2 * np.pi * 0.3 * t)
    x = np.zeros(len(t))
    for k, amp in [(1, 1.0), (2, 0.4), (3, 0.2)]:
        x += amp * np.sin(2 * np.pi * rot * k * t * wobble)
    rumble = _bandpass(np.random.randn(len(t)), 30, 300) * 0.4
    return _normalize(_fade(x + rumble), 0.05)


def coil_whine(dur=30.0, f0=11000):
    """전원부 코일 와인 — 지속형, 고주파 톤 + 부하 변동에 따른 FM"""
    t = _t(dur)
    drift = f0 * (1 + 0.03 * np.sin(2 * np.pi * 0.15 * t) + 0.01 * np.sin(2 * np.pi * 1.7 * t))
    phase = 2 * np.pi * np.cumsum(drift) / SR
    x = np.sin(phase) + 0.25 * np.sin(2 * phase)
    return _normalize(_fade(x), 0.03)


def impact(dur=1.5):
    """공구 낙하 / 도어 충격 — 돌발형 단발 스파이크"""
    t = _t(dur)
    burst = np.random.randn(len(t)) * np.exp(-t / 0.03)
    modes = sum(_decaying_resonance(f, dur, tau) * a
                for f, tau, a in [(180, 0.25, 1.0), (640, 0.12, 0.6), (1900, 0.05, 0.3)])
    return _normalize(_fade(_bandpass(burst, 80, 12000) + modes * 0.5, 5), 0.10)


def airflow_whistle(dur=45.0, fc=1800):
    """흡기 차단 휘슬음 — 지속형, 협대역 노이즈 + 중심주파수 변동"""
    t = _t(dur)
    n = np.random.randn(len(t))
    out = np.zeros(len(t))
    seg = SR * 2
    for i in range(0, len(t), seg):
        f = fc * (1 + 0.12 * np.sin(2 * np.pi * 0.08 * (i / SR)))
        out[i:i + seg] = _bandpass(n[i:i + seg], f * 0.9, f * 1.1, order=6)
    return _normalize(_fade(out), 0.04)


def hdd_click(dur=8.0, rate=3.0):
    """HDD 이상 시크음 — 돌발형 반복 클릭"""
    t = _t(dur)
    out = np.zeros(len(t))
    pos = 0.0
    while pos < dur - 0.1:
        i = int(pos * SR)
        click = _bandpass(np.random.randn(int(SR * 0.04)), 1500, 8000)
        click *= np.exp(-np.arange(len(click)) / (SR * 0.006))
        out[i:i + len(click)] += click
        pos += 1.0 / rate + random.uniform(-0.08, 0.08)
    return _normalize(_fade(out), 0.07)


GENERATORS = [
    # (이름, 함수, 변형 파라미터 리스트, 유형, 메모)
    ("beep_alarm",     beep_alarm,     [{"freq": 2400}, {"freq": 3000}, {"freq": 4000}], "돌발", "UPS/PDU 경보"),
    ("fan_friction",   fan_friction,   [{"rpm": 1800}, {"rpm": 2400}, {"rpm": 3600}],    "지속", "팬 가드 접촉"),
    ("bearing_fault",  bearing_fault,  [{"rpm": 2400}, {"rpm": 3600}],                   "지속", "베어링 결함"),
    ("fan_imbalance",  fan_imbalance,  [{"rpm": 2400}, {"rpm": 3000}],                   "지속", "블레이드 불균형"),
    ("coil_whine",     coil_whine,     [{"f0": 9000}, {"f0": 11000}, {"f0": 14000}],     "지속", "전원부 코일"),
    ("impact",         impact,         [{}, {}, {}],                                      "돌발", "낙하/도어 충격"),
    ("airflow_whistle", airflow_whistle, [{"fc": 1200}, {"fc": 1800}, {"fc": 2600}],     "지속", "흡기 차단"),
    ("hdd_click",      hdd_click,      [{"rate": 2.0}, {"rate": 4.0}],                   "돌발", "HDD 시크"),
]


def cmd_gen(args):
    import soundfile as sf

    os.makedirs(SRC_DIR, exist_ok=True)
    rows = []
    for name, fn, variants, kind, note in GENERATORS:
        for i, kw in enumerate(variants, 1):
            for db in args.snr_ladder:
                x = fn(**kw) * (10 ** (db / 20.0))
                # 충격형(impact/hdd_click)은 crest factor가 커서 PCM16 클리핑 발생 -> 피크 제한
                peak = float(np.abs(x).max())
                limited = peak > 0.9
                if limited:
                    x = x * (0.9 / peak)
                fname = f"{name}_{i:02d}_{db:+d}dB.wav"
                path = os.path.join(SRC_DIR, fname)
                sf.write(path, x.astype(np.float32), SR, subtype="FLOAT")
                rows.append({
                    "file": fname,
                    "type": name,
                    "kind": kind,
                    "duration_sec": round(len(x) / SR, 2),
                    "gain_db": db,
                    "rms": round(float(np.sqrt(np.mean(x**2))), 5),
                    "peak_limited": int(limited),
                    "params": str(kw),
                    "note": note,
                })
            print(f"  {name}_{i:02d} ({kind}) x{len(args.snr_ladder)} levels")

    manifest = os.path.join(SRC_DIR, "manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)}개 생성 -> {SRC_DIR}")
    print(f"manifest -> {manifest}")


# ─────────────────────────────────────────────────────────
# 재생 + 자동 라벨링
# ─────────────────────────────────────────────────────────
def _play_blocking(path):
    """sounddevice 우선, 없으면 aplay 폴백"""
    try:
        import soundfile as sf
        import sounddevice as sd
        data, sr = sf.read(path, dtype="float32")
        sd.play(data, sr)
        sd.wait()
        return True
    except Exception:
        try:
            subprocess.run(["aplay", "-q", path], check=True)
            return True
        except Exception as e:
            print(f"  재생 실패: {e}", file=sys.stderr)
            return False


def _log(scenario_id, start, end, note):
    os.makedirs(os.path.dirname(LABEL_CSV), exist_ok=True)
    new = not os.path.exists(LABEL_CSV)
    with open(LABEL_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["scenario_id", "start_ts", "end_ts", "note"])
        w.writerow([scenario_id, start.isoformat(), end.isoformat(), note])


def cmd_play(args):
    files = sorted(f for f in os.listdir(SRC_DIR) if f.endswith(".wav"))
    if not files:
        sys.exit(f"음원이 없습니다. 먼저 'gen'을 실행하세요: {SRC_DIR}")

    if args.once:
        files = [args.once]
        deadline = None
    else:
        deadline = time.time() + args.hours * 3600

    n = 0
    while True:
        target = random.choice(files)
        path = os.path.join(SRC_DIR, target)
        start = datetime.now(KST)
        ok = _play_blocking(path)
        end = datetime.now(KST)
        if ok:
            n += 1
            _log(target.rsplit("_", 1)[0], start, end, f"playback:{target}")
            print(f"[{n:03d}] {start:%H:%M:%S} {target}")

        if deadline is None:
            break
        gap = random.uniform(args.min_gap, args.max_gap)
        if time.time() + gap > deadline:
            break
        time.sleep(gap)

    print(f"\n{n}건 재생, 라벨 기록 -> {LABEL_CSV}")


def main():
    p = argparse.ArgumentParser(description="서버실 이상음 합성 및 자동 라벨링 재생")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="이상음 wav 생성")
    g.add_argument("--snr-ladder", type=int, nargs="+", default=[-12, -6, 0],
                   help="난이도 단계 게인(dB). 작을수록 검출 어려움")
    g.set_defaults(func=cmd_gen)

    pl = sub.add_parser("play", help="무인 재생 + scenarios.csv 자동 기록")
    pl.add_argument("--hours", type=float, default=8.0)
    pl.add_argument("--min-gap", type=float, default=300, help="재생 간 최소 간격(초)")
    pl.add_argument("--max-gap", type=float, default=1800, help="재생 간 최대 간격(초)")
    pl.add_argument("--once", type=str, default=None, help="특정 파일 1회 재생")
    pl.set_defaults(func=cmd_play)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
