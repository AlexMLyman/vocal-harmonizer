"""Generate a synthetic 'sung' vowel melody + a chord MIDI file for testing."""
import sys
from pathlib import Path

import mido
import numpy as np
import pyworld as pw
import soundfile as sf

out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_input")
out_dir.mkdir(parents=True, exist_ok=True)

fs, fp = 44100, 5.0
dur = 8.0
n = int(dur * 1000 / fp)
t = np.arange(n) * fp / 1000

# melody: one sung note per 0.5 s, with vibrato and short unvoiced "consonants"
melody = [60, 62, 64, 62, 60, 64, 67, 65, 64, 62, 60, 62, 64, 65, 64, 60]
f0 = np.zeros(n)
for i, m in enumerate(melody):
    a, b = int(i * 0.5 * 1000 / fp), int((i + 1) * 0.5 * 1000 / fp)
    hz = 440 * 2 ** ((m - 69) / 12)
    f0[a:b] = hz * 2 ** (0.3 * np.sin(2 * np.pi * 5.5 * t[a:b]) / 12)
    f0[a:a + 12] = 0  # 60 ms consonant at each note start

fft = pw.get_cheaptrick_fft_size(fs, 70.0)
freqs = np.linspace(0, fs / 2, fft // 2 + 1)
env = np.zeros_like(freqs)
for fc, bw, amp in [(700, 110, 1.0), (1200, 120, 0.5), (2600, 160, 0.25)]:  # "ah"
    env += amp * np.exp(-0.5 * ((freqs - fc) / bw) ** 2)
env = (env + 0.01) / (1 + freqs / 3000) ** 2
sp = np.tile(env ** 2 * 1e-3, (n, 1))
ap = np.full_like(sp, 0.05)
cons = f0 == 0
sp[cons] = np.tile(((freqs / (fs / 2)) ** 2 * 1e-4 + 1e-9), (cons.sum(), 1))
ap[cons] = 1.0

y = pw.synthesize(f0, sp, ap, fs, fp)
y *= 0.5 / np.max(np.abs(y))
sf.write(out_dir / "vocal.wav", y, fs, subtype="PCM_24")

# chords: C, Am, F, G — 2 s each at 120 bpm (one bar)
mid = mido.MidiFile(ticks_per_beat=480)
tr = mido.MidiTrack()
mid.tracks.append(tr)
tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120)))
chords = [[48, 55, 64, 67], [45, 57, 60, 64], [41, 57, 60, 65], [43, 55, 59, 67]]
bar = 480 * 4
for ch in chords:
    for p in ch:
        tr.append(mido.Message("note_on", note=p, velocity=100, time=0))
    for i, p in enumerate(ch):
        tr.append(mido.Message("note_off", note=p, velocity=0, time=bar if i == 0 else 0))
mid.save(out_dir / "chords.mid")
print(f"wrote {out_dir / 'vocal.wav'} and {out_dir / 'chords.mid'}")
