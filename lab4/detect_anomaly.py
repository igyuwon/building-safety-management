"""
기계실 소음 환경에서 예상치 못한 소리(이상음)를 검출하는 간이 실험.

설계:
  1) STFT로 오디오를 프레임 단위 스펙트로그램으로 변환한다.
  2) 프레임마다 RMS 에너지(dB), 스펙트럴 중심주파수, 스펙트럴 플럭스(프레임 간 변화량),
     고역대 에너지(dB) 4가지 특징을 뽑는다.
  3) 기계실 소음은 정상 상태에서 통계적으로 안정적(정상성)이라고 가정하고,
     녹음 전체에 대해 각 특징의 중앙값(median)과 MAD(median absolute deviation)를
     구해 "정상 상태"의 강건한(robust) 기준선으로 삼는다. 평균/표준편차 대신
     median/MAD를 쓰는 이유는, 이상음 구간이 섞여 있어도 그 비율이 낮으면
     기준선이 이상음에 오염되지 않기 때문이다.
  4) 각 프레임의 특징을 robust z-score로 변환하고, 4개 특징 중 최댓값을
     이상 점수(anomaly score)로 정의한다. 정상 기계 소음이라도 특징별로
     흔들림의 성격이 다르므로(예: 저역 험은 에너지만 흔들리고, 부딪히는 소리는
     플럭스와 고역이 같이 튐) max를 취해 어떤 종류의 이탈이든 잡아낸다.
  5) 점수가 임계값을 넘는 프레임을 이어 붙여(50ms 이내 간격은 병합) 이상음
     "이벤트"로 정의한다.

사용법:
  python3 detect_anomaly.py <입력.mp3> <출력.json>
"""
import sys
import subprocess
import numpy as np
from scipy.signal import stft


def load_audio_mono(path, target_sr=48000):
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", "1", "-ar", str(target_sr), "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return x, target_sr


def robust_z(v, eps=1e-10):
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    return (v - med) / (1.4826 * mad + eps)


def band_energy_db(power, f, lo, hi, eps=1e-10):
    idx = (f >= lo) & (f < hi)
    e = power[idx, :].sum(axis=0)
    return 10 * np.log10(e + eps)


def downsample_minmax(x, n_cols):
    n = len(x)
    edges = np.linspace(0, n, n_cols + 1).astype(int)
    mins, maxs = np.empty(n_cols), np.empty(n_cols)
    for i in range(n_cols):
        s, e = edges[i], max(edges[i] + 1, edges[i + 1])
        seg = x[s:e]
        mins[i] = seg.min()
        maxs[i] = seg.max()
    return mins, maxs


def log_freq_bins(power_db, f, n_bins, f_min=20.0):
    f_max = f[-1]
    edges = np.geomspace(max(f_min, f[1]), f_max, n_bins + 1)
    out = np.empty((n_bins, power_db.shape[1]))
    for i in range(n_bins):
        idx = (f >= edges[i]) & (f < edges[i + 1])
        if not idx.any():
            idx = np.argmin(np.abs(f - (edges[i] + edges[i + 1]) / 2))
            out[i, :] = power_db[idx, :]
        else:
            out[i, :] = power_db[idx, :].mean(axis=0)
    return out, edges


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "data.mp3"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "result.json"

    x, sr = load_audio_mono(in_path)
    duration = len(x) / sr

    nperseg, hop = 2048, 512
    f, t, Z = stft(x, fs=sr, window="hann", nperseg=nperseg,
                    noverlap=nperseg - hop, boundary=None)
    mag = np.abs(Z)
    power = mag ** 2
    eps = 1e-10

    rms_db = 10 * np.log10(power.mean(axis=0) + eps)
    centroid = (f[:, None] * mag).sum(axis=0) / (mag.sum(axis=0) + eps)
    diff = np.diff(mag, axis=1, prepend=mag[:, [0]])
    flux = np.sqrt((np.maximum(diff, 0) ** 2).sum(axis=0))
    high_db = band_energy_db(power, f, 3000, sr / 2)

    z_rms = robust_z(rms_db)
    z_flux = robust_z(flux)
    z_cent = robust_z(centroid)
    z_high = robust_z(high_db)
    score = np.maximum.reduce([np.abs(z_rms), np.abs(z_flux),
                                np.abs(z_cent), np.abs(z_high)])

    THRESH = 30.0        # 이 이상이면 확실한 이상음으로 판정 (정상 흔들림은 대체로 <20)
    MERGE_GAP_S = 0.1     # 이 시간 이내로 붙어있는 검출 프레임은 하나의 이벤트로 병합
    MIN_DUR_S = 0.03      # 너무 짧은(단일 프레임 근처) 검출은 잡음으로 보고 버림

    flag = score > THRESH
    idxs = np.where(flag)[0]
    events = []
    if len(idxs):
        gap_frames = max(1, int(round(MERGE_GAP_S / (hop / sr))))
        start = prev = idxs[0]
        for i in idxs[1:]:
            if i - prev > gap_frames:
                events.append((start, prev))
                start = i
            prev = i
        events.append((start, prev))

    event_list = []
    for s_i, e_i in events:
        dur = t[e_i] - t[s_i]
        if dur < MIN_DUR_S:
            continue
        seg = slice(s_i, e_i + 1)
        event_list.append({
            "start": round(float(t[s_i]), 3),
            "end": round(float(t[e_i]), 3),
            "duration": round(float(dur), 3),
            "peak_score": round(float(score[seg].max()), 1),
            "peak_db": round(float(rms_db[seg].max()), 1),
        })

    # --- 시각화용 다운샘플 데이터 ---
    wave_cols = 1400
    w_min, w_max = downsample_minmax(x, wave_cols)

    power_db = 10 * np.log10(power + eps)
    n_freq_bins = 80
    spec_db, band_edges = log_freq_bins(power_db, f, n_freq_bins)
    time_stride = 2
    spec_db_ds = spec_db[:, ::time_stride]
    spec_t = t[::time_stride]
    db_p5, db_p99 = np.percentile(spec_db_ds, [5, 99])

    freq_centers = np.sqrt(band_edges[:-1] * band_edges[1:])
    freq_ticks = []
    for target in (100, 300, 1000, 3000, 10000):
        row = int(np.argmin(np.abs(freq_centers - target)))
        freq_ticks.append({"freq": target, "row": row})

    result = {
        "meta": {
            "sr": sr,
            "duration": round(duration, 3),
            "nperseg": nperseg,
            "hop": hop,
            "threshold": THRESH,
            "n_frames": int(len(t)),
            "score_max": round(float(score.max()), 1),
            "spec_db_min": round(float(db_p5), 1),
            "spec_db_max": round(float(db_p99), 1),
            "freq_ticks": freq_ticks,
        },
        "waveform": {
            "min": np.round(w_min, 4).tolist(),
            "max": np.round(w_max, 4).tolist(),
        },
        "score": {
            "t": np.round(t, 3).tolist(),
            "value": np.round(score, 2).tolist(),
        },
        "spectrogram": {
            "t": np.round(spec_t, 3).tolist(),
            "freq_edges": np.round(band_edges, 1).tolist(),
            "db": np.round(spec_db_ds, 1).tolist(),
        },
        "events": event_list,
    }

    import json
    with open(out_path, "w") as fp:
        json.dump(result, fp)

    print(f"duration={duration:.2f}s frames={len(t)} threshold={THRESH}")
    print(f"detected {len(event_list)} anomaly event(s):")
    for i, ev in enumerate(event_list, 1):
        print(f"  [{i}] {ev['start']:.2f}s - {ev['end']:.2f}s "
              f"(dur {ev['duration']:.2f}s, score {ev['peak_score']}, "
              f"peak {ev['peak_db']} dB)")


if __name__ == "__main__":
    main()
