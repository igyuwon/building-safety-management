"""
result.json + 원본 오디오를 이용해 PPT에 넣을 '탐지된 파형' 이미지를 생성한다.

출력:
  waveform_overview.png   : 전체 파형 + 이상음 이벤트 구간 하이라이트
  waveform_events.png     : 검출된 3개 이벤트 각각의 확대 파형(+스펙트로그램)
"""
import json
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
_KO_FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"
fm.fontManager.addfont(_KO_FONT_PATH)
matplotlib.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.signal import stft

IN_MP3 = "data.mp3"
RESULT_JSON = "result.json"


def load_audio_mono(path, target_sr=48000):
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", "1", "-ar", str(target_sr), "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return x, target_sr


with open(RESULT_JSON) as f:
    result = json.load(f)

events = result["events"]
x, sr = load_audio_mono(IN_MP3)
t_axis = np.arange(len(x)) / sr

EVENT_COLOR = "#e2453c"
WAVE_COLOR = "#3b6fa0"

# ---------------------------------------------------------------
# 1) 전체 파형 + 이상음 구간 하이라이트
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4.3), dpi=150)
ax.plot(t_axis, x, color=WAVE_COLOR, linewidth=0.4)

for i, ev in enumerate(events, 1):
    ax.axvspan(ev["start"], ev["end"], color=EVENT_COLOR, alpha=0.35, zorder=3)
    ax.annotate(
        f"이벤트 {i}\n{ev['start']:.2f}s~{ev['end']:.2f}s\nscore {ev['peak_score']:.0f}",
        xy=((ev["start"] + ev["end"]) / 2, 1.0), xycoords=("data", "axes fraction"),
        xytext=(0, 6), textcoords="offset points",
        ha="center", va="bottom", fontsize=8.5, color=EVENT_COLOR, fontweight="bold",
    )

ax.set_xlim(0, t_axis[-1])
ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("시간 (s)")
ax.set_ylabel("진폭")
ax.set_title(f"기계실 소음 파형 및 탐지된 이상음 이벤트 (n={len(events)})",
             fontsize=12, fontweight="bold", pad=48)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("waveform_overview.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------
# 2) 이벤트별 확대 파형 + 스펙트로그램
# ---------------------------------------------------------------
nperseg, hop = 2048, 512
f, t_stft, Z = stft(x, fs=sr, window="hann", nperseg=nperseg,
                     noverlap=nperseg - hop, boundary=None)
power_db = 10 * np.log10(np.abs(Z) ** 2 + 1e-10)

n_ev = len(events)
fig, axes = plt.subplots(2, n_ev, figsize=(4.3 * n_ev, 6), dpi=150,
                          gridspec_kw={"height_ratios": [1, 1.3]})
if n_ev == 1:
    axes = axes.reshape(2, 1)

PAD = 0.4  # 이벤트 앞뒤 여유(초)

for i, ev in enumerate(events):
    s_t, e_t = ev["start"] - PAD, ev["end"] + PAD
    s_i, e_i = int(s_t * sr), int(e_t * sr)
    s_i, e_i = max(0, s_i), min(len(x), e_i)
    seg_t = t_axis[s_i:e_i]
    seg_x = x[s_i:e_i]

    ax_w = axes[0, i]
    ax_w.plot(seg_t, seg_x, color=WAVE_COLOR, linewidth=0.7)
    ax_w.axvspan(ev["start"], ev["end"], color=EVENT_COLOR, alpha=0.3)
    ax_w.set_title(f"이벤트 {i+1}: {ev['start']:.2f}–{ev['end']:.2f}s\n"
                    f"score {ev['peak_score']:.0f} / peak {ev['peak_db']:.1f} dB",
                    fontsize=10, fontweight="bold")
    ax_w.set_xlim(seg_t[0], seg_t[-1])
    ax_w.set_ylim(-1.05, 1.05)
    ax_w.set_xticklabels([])
    ax_w.spines[["top", "right"]].set_visible(False)
    if i == 0:
        ax_w.set_ylabel("진폭")

    ax_s = axes[1, i]
    mask = (t_stft >= s_t) & (t_stft <= e_t)
    ax_s.pcolormesh(t_stft[mask], f, power_db[:, mask], shading="auto",
                     cmap="magma", vmin=result["meta"]["spec_db_min"],
                     vmax=result["meta"]["spec_db_max"])
    ax_s.axvline(ev["start"], color=EVENT_COLOR, linewidth=1, linestyle="--")
    ax_s.axvline(ev["end"], color=EVENT_COLOR, linewidth=1, linestyle="--")
    ax_s.set_ylim(0, sr / 2)
    ax_s.set_xlabel("시간 (s)")
    if i == 0:
        ax_s.set_ylabel("주파수 (Hz)")

fig.suptitle("탐지된 이상음 이벤트 확대 (파형 / 스펙트로그램)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig("waveform_events.png", facecolor="white", bbox_inches="tight")
plt.close(fig)

print("saved: waveform_overview.png, waveform_events.png")
