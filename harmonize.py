#!/usr/bin/env python
"""
Vocal Harmonizer: offline, MIDI-driven vocal harmonies (the "Hide and Seek" / "Woods" effect).

You give it:
  * a dry vocal recording (WAV/FLAC/AIFF)
  * a MIDI file with the chords you drew in a piano roll
  * a settings file (settings.toml) with all the knobs

It analyses your voice once (cached), then for every MIDI note re-synthesises
your own voice at that note's pitch, keeping your words, consonants and timing.
The voices are panned, mixed with your lead, and written to a WAV (+ stems).

Usage:
  python harmonize.py vocal.wav chords.mid
  python harmonize.py vocal.wav chords.mid -c my_settings.toml -o out.wav
  python harmonize.py vocal.wav chords.mid -p "Studio Stack" # use a preset
  python harmonize.py vocal.wav chords.mid --list-notes     # check MIDI timing
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import tomllib
from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np
import pyworld as pw
import soundfile as sf
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent

DEFAULTS: dict = {
    "analysis": {
        "frame_period_ms": 5.0,
        "f0_floor_hz": 70.0,
        "f0_ceil_hz": 1000.0,
    },
    "midi": {
        "offset_seconds": 0.0,
        "transpose": 0,
        "harmony_channels": "all",
        "lead_channel": 0,
    },
    "lead": {
        "mode": "dry",
        "gain_db": 0.0,
        "pan": 0.0,
        "tune_amount": 1.0,
        "retune_ms": 60.0,
        "keep_vibrato": 1.0,
        "breathiness": 1.0,
        "formant_shift_semitones": 0.0,
        "buzz_cutoff_hz": 0.0,
        "pitch_life_cents": 0.0,
        "quiet_filter_db": 0.0,       # sounds this far below your singing (breaths, room noise) aren't pitched (0 = off)
    },
    "harmony": {
        "gain_db": -6.0,
        "velocity_sensitivity": 1.0,
        "attack_ms": 30.0,
        "release_ms": 120.0,
        "glide_ms": 40.0,
        "keep_vibrato": 0.5,
        "vibrato_window_ms": 200.0,
        "consonants": 0.3,
        "breathiness": 1.0,
        "formant_shift_semitones": 0.0,
        "formant_follow": 0.0,
        "doubles": 1,
        "detune_cents": 6.0,
        "timing_spread_ms": 10.0,
        "stereo_width": 0.7,
        "pan_mode": "pitch",
        # per-track character (usually set per track; these are the neutral defaults)
        "pan": None,                  # fixed position -1..1; None = use pan_mode
        "detune_offset_cents": 0.0,   # constant sharp/flat for this voice
        "timing_offset_ms": 0.0,      # constant lag (+) or push (-) for this voice
        "vibrato_depth_cents": 0.0,   # this voice's own vibrato
        "vibrato_rate_hz": 5.5,
        "vibrato_delay_ms": 250.0,
        "drift_cents": 0.0,           # slow random pitch wander, like an analog oscillator
        "brightness_db_oct": 0.0,     # tone tilt around 1 kHz: + brighter, - darker
        "buzz_cutoff_hz": 0.0,        # above this the voice turns to breath, not buzz (0 = off)
        "pitch_life_cents": 0.0,      # tiny fast random pitch wobble so steady notes sound sung
        "choke_tails": False,         # cut a note's release when the track's next note starts
        "quiet_filter_db": 0.0,       # leave out sounds this far below your singing, e.g. -35 (0 = off)
    },
    "channel": {},
    "reverb": {
        "enabled": False,
        "mix": 0.12,            # how loud the room is (0-1)
        "decay_s": 1.3,         # room size: seconds for the tail to die away
        "predelay_ms": 25.0,    # gap before the room answers (keeps words clear)
        "lead_send": 0.3,       # how much of the lead goes into the room
        "harmony_send": 0.8,    # how much of the harmonies go into the room
        "tone": 0.5,            # 0 = dark, 1 = bright
        "duck": 0.0,            # turn the room down while voices sing (0-1), so tails don't smear chords
    },
    # mix bus: tone, evenness and clean silence on the finished mix (off = untouched)
    "master": {
        "enabled": False,
        "low_cut_hz": 0.0,      # remove rumble below this (0 = off)
        "warmth_db": 0.0,       # body around 250 Hz
        "mud_db": 0.0,          # boxiness around 500 Hz
        "presence_db": 0.0,     # bite around 3 kHz
        "air_db": 0.0,          # shimmer above 9 kHz
        "deess": 0.0,           # tame stacked "s"/"sh" sounds: 0 = off, 1 = strong
        "compress": 0.0,        # 0 = natural dynamics, 1 = very even, held-out chords
        "gate_db": 0.0,         # silence anything this far below the peak (0 = off, e.g. -50)
    },
    "output": {
        "bit_depth": 24,
        "stems": True,
        "peak_ceiling_db": -1.0,
        "seed": 1,
    },
}


# --------------------------------------------------------------------------- #
# config / io
# --------------------------------------------------------------------------- #
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None) -> dict:
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path, "rb") as f:
        user = tomllib.load(f)
    return deep_merge(DEFAULTS, user)


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    return np.ascontiguousarray(x), fs


def db(v: float) -> float:
    return 10.0 ** (v / 20.0)


# --------------------------------------------------------------------------- #
# analysis (WORLD vocoder), cached on disk
# --------------------------------------------------------------------------- #
ANALYSIS_VERSION = 3  # bump to invalidate cached analyses


def spectral_frames(x: np.ndarray, fs: int, n: int, fp_ms: float):
    """Per-frame loudness (dB) and share of energy above 3 kHz, frames centred at i*fp."""
    nfft = 1024 if fs <= 48000 else 2048
    pad = np.pad(x, (nfft // 2, nfft))
    win = np.hanning(nfft)
    k_hf = int(3000 / fs * nfft)
    centers = np.round(np.arange(n) * fp_ms / 1000.0 * fs).astype(int)
    tot, hf = np.empty(n), np.empty(n)
    for a in range(0, n, 512):
        b = min(n, a + 512)
        fr = np.stack([pad[c:c + nfft] for c in centers[a:b]]) * win
        p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        tot[a:b] = p.sum(1) + 1e-12
        hf[a:b] = p[:, k_hf:].sum(1)
    return 10 * np.log10(tot), hf / tot


def _cache_path(x: np.ndarray, fs: int, acfg: dict, cache_dir: Path) -> Path:
    key_src = x.tobytes() + json.dumps([fs, acfg, ANALYSIS_VERSION], sort_keys=True).encode()
    return cache_dir / f"{hashlib.sha1(key_src).hexdigest()[:16]}.npz"


def _load_cache(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k].astype(np.float64) for k in ("f0", "sp", "ap")}


def _save_cache(path: Path, an: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, f0=an["f0"], sp=an["sp"].astype(np.float32), ap=an["ap"].astype(np.float32))


def analyze_array(x: np.ndarray, fs: int, acfg: dict) -> dict:
    """Run the WORLD analysis on audio (no caching)."""
    fp = acfg["frame_period_ms"]
    f0, t = pw.harvest(x, fs, f0_floor=acfg["f0_floor_hz"],
                       f0_ceil=acfg["f0_ceil_hz"], frame_period=fp)
    # harvest often calls noisy consonants (s, t, sh...) "voiced" with a junk pitch.
    # A sung vowel almost never has most of its energy above 3 kHz, so unvoice those.
    _, hfr = spectral_frames(x, fs, len(f0), fp)
    f0[hfr > 0.6] = 0.0
    # both must use the same FFT size or synthesis fails (their defaults differ at 48 kHz)
    fft_size = pw.get_cheaptrick_fft_size(fs, acfg["f0_floor_hz"])
    sp = pw.cheaptrick(x, f0, t, fs, f0_floor=acfg["f0_floor_hz"], fft_size=fft_size)
    ap = pw.d4c(x, f0, t, fs, fft_size=fft_size)
    return {"f0": f0, "sp": sp, "ap": ap}


def analyze(x: np.ndarray, fs: int, acfg: dict, cache_dir: Path) -> dict:
    cache = _cache_path(x, fs, acfg, cache_dir)
    if cache.exists():
        print(f"  analysis: loaded from cache ({cache.name})")
        return _load_cache(cache)
    t0 = time.time()
    print("  analysis: pitch, spectral envelope, aperiodicity...", flush=True)
    an = analyze_array(x, fs, acfg)
    print(f"  analysis: done in {time.time() - t0:.1f}s (cached for next time)")
    _save_cache(cache, an)
    return an


def analyze_regions(old_x: np.ndarray, new_x: np.ndarray, fs: int, acfg: dict,
                    cache_dir: Path, regions: list[tuple[float, float]],
                    margin: float = 0.3, keep: float = 0.15) -> bool:
    """
    After an edit that changed only `regions` ([(t0, t1), ...] seconds) of the vocal
    and left every other sample where it was (the file may have grown at the end),
    build the new vocal's analysis from the old vocal's cached analysis plus a fresh
    analysis of just the changed regions. Each region is analysed with `margin`
    seconds of context either side; only out to `keep` seconds past its edges is
    used, so analysis edge effects are thrown away.
    Returns False (and does nothing) if it can't, e.g. no cached old analysis;
    the full analysis then simply runs the next time it's needed.
    """
    old_path = _cache_path(old_x, fs, acfg, cache_dir)
    new_path = _cache_path(new_x, fs, acfg, cache_dir)
    if new_path.exists():
        return True
    if not old_path.exists() or not regions:
        return False
    old = _load_cache(old_path)
    fp = acfg["frame_period_ms"]
    spf = fs * fp / 1000.0                       # samples per frame (may be fractional)
    n_new = int(1000.0 * len(new_x) / fs / fp) + 1
    n_old = len(old["f0"])

    # merge regions whose analysis windows would overlap
    groups: list[list[float]] = []
    for t0, t1 in sorted((max(0.0, a), max(0.0, b)) for a, b in regions):
        if groups and t0 - margin <= groups[-1][1] + margin:
            groups[-1][1] = max(groups[-1][1], t1)
        else:
            groups.append([t0, t1])

    out = {}
    m = min(n_new, n_old)
    for k in ("f0", "sp", "ap"):
        out[k] = np.zeros((n_new,) + old[k].shape[1:])
        out[k][:m] = old[k][:m]
    covered = np.zeros(n_new, bool)
    covered[:m] = True

    for t0, t1 in groups:
        # segment start on a frame that falls exactly on a sample, so frames line up
        fa = max(0, int((t0 - margin) * 1000.0 / fp))
        while fa > 0 and abs(fa * spf - round(fa * spf)) > 1e-6:
            fa -= 1
        a = int(round(fa * spf))
        b = min(len(new_x), int(np.ceil((t1 + margin) * fs)))
        if b - a < int(0.05 * fs):
            continue
        seg = analyze_array(new_x[a:b], fs, acfg)
        r0 = fa if fa == 0 else max(fa, int((t0 - keep) * 1000.0 / fp))
        r1 = n_new if b >= len(new_x) else min(n_new, int(np.ceil((t1 + keep) * 1000.0 / fp)))
        if r1 > fa + len(seg["f0"]) or r0 >= r1:
            return False                          # doesn't line up: let the full analysis run
        for k in ("f0", "sp", "ap"):
            out[k][r0:r1] = seg[k][r0 - fa:r1 - fa]
        covered[r0:r1] = True

    if not covered.all():
        return False
    _save_cache(new_path, out)
    return True


def analyze_punch(old_x, new_x, fs, acfg, cache_dir, t0: float, t1: float) -> bool:
    """Quick re-analysis after a punch-in that replaced [t0, t1] seconds."""
    return analyze_regions(old_x, new_x, fs, acfg, cache_dir, [(t0, t1)])


# --------------------------------------------------------------------------- #
# MIDI
# --------------------------------------------------------------------------- #
@dataclass
class Note:
    start: float   # seconds
    end: float     # seconds
    pitch: int     # MIDI note number
    velocity: int
    channel: int   # 1..16
    gain_db: float = 0.0   # per-note level change, on top of track level and velocity


def parse_midi(path, offset: float = 0.0, transpose: int = 0) -> list[Note]:
    """path may be a filename or a binary file-like object."""
    mid = mido.MidiFile(file=path) if hasattr(path, "read") else mido.MidiFile(str(path))
    now = 0.0
    open_notes: dict[tuple[int, int], list[tuple[float, int]]] = {}
    notes: list[Note] = []
    for msg in mid:  # merged tracks, msg.time = delta seconds (tempo-aware)
        now += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        k = (msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault(k, []).append((now, msg.velocity))
        elif open_notes.get(k):
            st, vel = open_notes[k].pop(0)
            if now > st:
                notes.append(Note(st + offset, now + offset,
                                  msg.note + transpose, vel, msg.channel + 1))
    for (ch, n), lst in open_notes.items():  # hanging notes -> end of file
        for st, vel in lst:
            notes.append(Note(st + offset, now + offset, n + transpose, vel, ch + 1))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


def hz_to_midi(f):
    return 69.0 + 12.0 * np.log2(np.asarray(f, dtype=np.float64) / 440.0)


def note_name(p: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[p % 12]}{p // 12 - 1}"


# --------------------------------------------------------------------------- #
# DSP helpers
# --------------------------------------------------------------------------- #
def pitch_contour(f0: np.ndarray, fp_ms: float, window_ms: float):
    """Return (smoothed log-f0 over all frames, vibrato ratio per frame)."""
    voiced = f0 > 0
    n = len(f0)
    if voiced.sum() < 2:
        return np.zeros(n), np.ones(n)
    idx = np.arange(n)
    logf = np.interp(idx, idx[voiced], np.log(f0[voiced]))
    size = max(1, int(round(window_ms / fp_ms)))
    smooth = uniform_filter1d(logf, size=size, mode="nearest")
    ratio = np.ones(n)
    # anything beyond ~1 semitone is the melody moving, not vibrato: don't copy it
    lim = np.log(2.0) / 12.0
    ratio[voiced] = np.exp(np.clip(logf[voiced] - smooth[voiced], -lim, lim))
    return smooth, ratio


def warp_formants(sp: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """Scale the spectral envelope along frequency. ratio>1 = formants up."""
    if np.allclose(ratios, 1.0):
        return sp
    k = np.arange(sp.shape[1], dtype=np.float64)
    out = np.empty_like(sp)
    for i in range(sp.shape[0]):
        r = ratios[i]
        out[i] = sp[i] if abs(r - 1.0) < 1e-4 else np.interp(k / r, k, sp[i])
    return out


def apply_breathiness(ap: np.ndarray, f0: np.ndarray, amount: float,
                      buzz_cutoff_hz: float = 0.0, fs: int = 0) -> np.ndarray:
    """
    amount scales the noise in voiced frames (lower = buzzier). buzz_cutoff_hz
    turns the overtones above it into breath: perfectly regular high overtones
    are what sounds buzzy, so the voice stays tonal below the cutoff and fades
    to noise over about an octave above it.
    """
    cut = float(buzz_cutoff_hz or 0)
    if amount == 1.0 and cut <= 0:
        return ap
    ap = ap.copy()
    v = f0 > 0
    if amount != 1.0:
        ap[v] = np.clip(ap[v] * amount, 0.0, 1.0)
    if cut > 0 and fs:
        freqs = np.linspace(0, fs / 2, ap.shape[1])
        octs = np.log2(np.maximum(freqs, 1.0) / cut)
        w = smoothstep(np.clip(octs, 0.0, 1.0)) * 0.85          # never fully noise
        ap[v] = np.maximum(ap[v], np.sqrt(w)[None, :])           # ap is an amplitude ratio
    return ap


_quiet_cache: dict = {}


def quiet_gain(sp: np.ndarray, thresh_db: float) -> np.ndarray | None:
    """
    Per-frame 0..1: 0 for sounds more than |thresh_db| below the singing level
    (breaths, room noise), 1 for singing, a 6 dB fade between. Forcing a breath
    or hiss to a pitch makes a buzz, so these get left out instead.
    """
    if not thresh_db or thresh_db >= 0:
        return None
    key = (id(sp), float(thresh_db))
    if key not in _quiet_cache:
        e = 10 * np.log10(sp.sum(axis=1) + 1e-20)
        e = uniform_filter1d(e, 5)                           # ~25 ms
        ref = np.percentile(e, 95)
        _quiet_cache.clear()
        _quiet_cache[key] = smoothstep((e - (ref + thresh_db)) / 6.0)
    return _quiet_cache[key]


def pitch_life(n: int, fp_ms: float, cents: float, rng) -> np.ndarray:
    """Tiny fast random pitch wobble (cents), well below vibrato: the life in a real held note."""
    if cents <= 0 or n < 2:
        return np.zeros(n)
    w = rng.standard_normal(n + 40)
    size = max(1, int(round(35.0 / fp_ms)))        # ~30 ms smoothing: flutter around 5-15 Hz
    for _ in range(2):
        w = uniform_filter1d(w, size=size, mode="nearest")
    w = w[20:20 + n]
    return cents * w / (w.std() + 1e-9)


# WORLD synthesis is most of a render. Each result is kept (keyed on its exact inputs),
# so a re-render only re-synthesizes the notes that changed. WORLD runs outside
# Python's lock, so notes are synthesized on several cores at once.
_SYNTH_CACHE: OrderedDict = OrderedDict()
_SYNTH_CACHE_MAX = 1_500_000_000          # bytes of audio kept (about an hour of mono at 48 kHz)
_synth_bytes = 0
_synth_lock = threading.Lock()
SYNTH_STATS = {"hits": 0, "misses": 0}
_POOL = ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1))


def synth(f0, sp, ap, fs, fp_ms) -> np.ndarray:
    global _synth_bytes
    f0 = np.ascontiguousarray(f0, dtype=np.float64)
    sp = np.ascontiguousarray(sp, dtype=np.float64)
    ap = np.ascontiguousarray(ap, dtype=np.float64)
    h = hashlib.blake2b(f"{fs},{fp_ms},{sp.shape}".encode(), digest_size=20)
    for a in (f0, sp, ap):
        h.update(a.data)
    key = h.digest()
    with _synth_lock:
        y = _SYNTH_CACHE.get(key)
        if y is not None:
            _SYNTH_CACHE.move_to_end(key)
            SYNTH_STATS["hits"] += 1
            return y.copy()
    y = pw.synthesize(f0, sp, ap, fs, fp_ms)
    with _synth_lock:
        SYNTH_STATS["misses"] += 1
        if key not in _SYNTH_CACHE:
            _SYNTH_CACHE[key] = y.copy()
            _synth_bytes += y.nbytes
        while _synth_bytes > _SYNTH_CACHE_MAX and len(_SYNTH_CACHE) > 1:
            _synth_bytes -= _SYNTH_CACHE.popitem(last=False)[1].nbytes
    return y


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def pan_gains(pan: float) -> tuple[float, float]:
    pan = float(np.clip(pan, -1.0, 1.0))
    a = (pan + 1.0) * np.pi / 4.0
    return float(np.cos(a)), float(np.sin(a))


# --------------------------------------------------------------------------- #
# lead
# --------------------------------------------------------------------------- #
def render_lead(x, fs, an, notes, cfg) -> np.ndarray | None:
    L = cfg["lead"]
    mode = L["mode"]
    if mode == "off":
        return None
    if mode == "dry":
        return x.copy()

    fp = cfg["analysis"]["frame_period_ms"]
    f0, sp, ap = an["f0"], an["sp"], an["ap"]
    n = len(f0)
    voiced = f0 > 0
    smooth_log, _ = pitch_contour(f0, fp, cfg["harmony"]["vibrato_window_ms"])
    m_raw = np.where(voiced, hz_to_midi(np.where(voiced, f0, 1.0)), 0.0)
    m_smooth = hz_to_midi(np.exp(smooth_log))
    times = np.arange(n) * fp / 1000.0

    lead_ch = int(cfg["midi"]["lead_channel"])
    if mode == "midi":
        pool = [nt for nt in notes if nt.channel == lead_ch]
        if not pool:
            print("  lead: mode='midi' but no notes on lead_channel; snapping to the chords instead")
    elif mode == "snap":
        pool = notes
    else:
        raise SystemExit(f"Unknown lead.mode '{mode}' (use dry, snap, midi, off)")

    target = np.full(n, np.nan)
    for i in range(n):
        if not voiced[i]:
            continue
        t = times[i]
        active = [nt.pitch for nt in pool if nt.start <= t < nt.end]
        ms = m_smooth[i]
        if mode == "midi" and active:
            target[i] = max(active)
            continue
        if mode == "midi":              # no lead note here: snap to the chords, like "snap" mode
            active = [nt.pitch for nt in notes if nt.start <= t < nt.end]
        if not active:
            continue
        # snap to nearest pitch class among sounding notes, any octave
        cands = [p + 12 * round((ms - p) / 12.0) for p in active]
        target[i] = min(cands, key=lambda c: abs(c - ms))

    corr = np.where(np.isnan(target), 0.0, target - m_smooth) * L["tune_amount"]
    size = max(1, int(round(L["retune_ms"] / fp)))
    corr = uniform_filter1d(corr, size=size, mode="nearest")
    m_new = m_smooth + corr + L["keep_vibrato"] * (m_raw - m_smooth)
    m_new = m_new + pitch_life(n, fp, float(L.get("pitch_life_cents", 0)),
                               np.random.default_rng(int(cfg["output"]["seed"]) + 7)) / 100.0
    f0_new = np.where(voiced, midi_to_hz(m_new), 0.0)
    q = quiet_gain(sp, float(L.get("quiet_filter_db", 0)))
    if q is not None:
        f0_new[q < 0.5] = 0.0

    sp2 = warp_formants(sp, np.full(n, 2.0 ** (L["formant_shift_semitones"] / 12.0)))
    ap2 = apply_breathiness(ap, f0_new, L["breathiness"], L.get("buzz_cutoff_hz", 0), fs)
    y = synth(f0_new, sp2, ap2, fs, fp)
    out = np.zeros(len(x))
    m = min(len(x), len(y))
    out[:m] = y[:m]
    return out


# --------------------------------------------------------------------------- #
# harmony
# --------------------------------------------------------------------------- #
def channel_params(cfg: dict, ch: int) -> dict:
    p = dict(cfg["harmony"])
    p.update(cfg.get("channel", {}).get(str(ch), {}))
    return p


def note_gain_curve(notes, n: int, fs: int, ramp_s: float = 0.02):
    """Sample-by-sample gain from notes' gain_db (0 dB outside them), with short
    ramps so level changes don't click. None if no note changes the level."""
    if not any(nt.gain_db for nt in notes):
        return None
    g = np.zeros(n)
    for nt in notes:
        if nt.gain_db:
            g[max(0, int(nt.start * fs)):min(n, int(nt.end * fs))] = nt.gain_db
    g = uniform_filter1d(g, size=max(1, int(ramp_s * fs)), mode="nearest")
    return 10.0 ** (g / 20.0)


def reverb_ir(fs: int, rcfg: dict) -> np.ndarray:
    """
    A synthetic stereo room impulse response, shape (n, 2):
    a few early reflections, then a dense noise tail that decays over decay_s
    (RT60) and gets darker as it fades, the way real rooms absorb highs.
    Deterministic (fixed seed) so the same settings always sound the same.
    """
    from scipy.signal import butter, sosfilt
    decay = max(0.2, float(rcfg["decay_s"]))
    pre = max(0.0, float(rcfg["predelay_ms"])) / 1000.0
    tone = float(np.clip(rcfg.get("tone", 0.5), 0.0, 1.0))
    rng = np.random.default_rng(12345)
    n = int(fs * (decay * 1.25))
    t = np.arange(n) / fs
    # -60 dB at decay_s (x1.12: the darkening tail otherwise loses energy ~10% faster)
    env = np.exp(-6.91 * t / (decay * 1.12))
    cutoff = 2500.0 + 6500.0 * tone                       # where the tail ends up
    lp = butter(2, min(cutoff, fs * 0.45), "low", fs=fs, output="sos")
    hp = butter(2, 160.0, "high", fs=fs, output="sos")     # keep the low end clean
    bright_frac = np.exp(-t / (0.25 * decay))             # highs fade faster than lows
    ir = np.zeros((n, 2))
    for c in range(2):                                    # independent L/R = wide image
        noise = rng.standard_normal(n)
        dark = sosfilt(lp, noise)
        tail = env * (bright_frac * noise + (1 - bright_frac) * dark)
        tail *= smoothstep(t / 0.012)                     # soft onset, no click
        # early reflections: a handful of distinct taps in the first ~50 ms
        for k in range(6):
            d = int(fs * rng.uniform(0.007, 0.05))
            tail[d] += rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) * np.exp(-6.91 * d / fs / decay)
        ir[:, c] = sosfilt(hp, tail)
    ir /= np.sqrt((ir ** 2).sum(axis=0).mean())           # unit energy: "mix" means the same at any size
    if pre > 0:
        ir = np.concatenate([np.zeros((int(pre * fs), 2)), ir])
    return ir


def reverb_duck_curve(send: np.ndarray, n_out: int, fs: int, amount: float) -> np.ndarray:
    """Gain for the reverb: down while the voices sing, back up in the gaps (sidechain ducking)."""
    hop = max(1, int(fs * 0.001))
    m = np.zeros(n_out); m[:len(send)] = (send ** 2).mean(axis=1)
    n = n_out // hop + 1
    pad = np.zeros(n * hop); pad[:n_out] = m
    lvl = 10 * np.log10(uniform_filter1d(pad.reshape(n, hop).mean(axis=1), 20) + 1e-14)
    peak = lvl.max()
    d = np.clip((lvl - (peak - 35)) / 20, 0, 1)           # 0 in silence, 1 when singing out
    target = -18.0 * amount * d
    a_att, a_rel = np.exp(-1 / 15.0), np.exp(-1 / 250.0)  # duck in 15 ms, recover over ~250 ms
    g = np.zeros(n); cur = 0.0
    for i in range(n):
        t = target[i]
        cur = a_att * cur + (1 - a_att) * t if t < cur else a_rel * cur + (1 - a_rel) * t
        g[i] = cur
    return np.interp(np.arange(n_out), np.arange(n) * hop + hop / 2, 10 ** (g / 20))


def apply_reverb(send: np.ndarray, fs: int, rcfg: dict) -> np.ndarray:
    """Run a stereo send (n, 2) through the room. Returns (n + tail, 2)."""
    from scipy.signal import fftconvolve
    ir = reverb_ir(fs, rcfg)
    mono = send.mean(axis=1)                              # one room, fed by everything
    wet = np.stack([fftconvolve(mono, ir[:, c]) for c in range(2)], axis=1)
    # trim the inaudible end of the tail
    level = np.abs(wet).max(axis=1)
    above = np.flatnonzero(level > 10 ** (-80 / 20) * (level.max() + 1e-12))
    end = max(len(send), (above[-1] + 1) if len(above) else len(send))
    return wet[:end]


def _biquad(kind: str, f0: float, fs: int, gain_db: float = 0.0, q: float = 0.707):
    """RBJ cookbook biquad as a second-order section."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * min(f0, fs * 0.45) / fs
    cw, sw = np.cos(w), np.sin(w)
    al = sw / (2 * q)
    if kind == "hp":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    elif kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "highshelf":
        sa = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    else:
        raise ValueError(kind)
    return np.array(b + a) / a[0]


def master_eq(mcfg: dict, fs: int):
    """The mix-bus EQ as second-order sections, or None if flat."""
    sos = []
    if float(mcfg.get("low_cut_hz", 0)) > 0:
        sos.append(_biquad("hp", float(mcfg["low_cut_hz"]), fs))
    for key, f0, q in (("warmth_db", 250, 0.8), ("mud_db", 500, 1.0), ("presence_db", 3000, 0.8)):
        if float(mcfg.get(key, 0)):
            sos.append(_biquad("peak", f0, fs, float(mcfg[key]), q))
    if float(mcfg.get("air_db", 0)):
        sos.append(_biquad("highshelf", 9000, fs, float(mcfg["air_db"]), 0.7))
    return np.array(sos) if sos else None


def master_gain(mix: np.ndarray, fs: int, mcfg: dict) -> np.ndarray | None:
    """
    One gain curve for the whole mix (applied to every stem too, so stems still
    sum to the mix): a compressor that evens out the level, then a gate that
    turns room noise between phrases into true silence.
    """
    amount = float(mcfg.get("compress", 0))
    gate = float(mcfg.get("gate_db", 0))
    if amount <= 0 and gate >= 0:
        return None
    hop = max(1, int(fs * 0.001))                          # 1 ms control rate
    n = len(mix) // hop + 1
    pad = np.zeros(n * hop); pad[:len(mix)] = (mix ** 2).mean(axis=1)
    ms = uniform_filter1d(pad.reshape(n, hop).mean(axis=1), 20)   # 20 ms RMS
    lvl = 10 * np.log10(ms + 1e-14)
    peak = lvl.max()
    g_db = np.zeros(n)
    if amount > 0:
        loud = lvl[lvl > peak - 30]
        thr = np.percentile(loud, 90) - 3 - 15 * amount
        ratio = 1 + 5 * amount
        target = np.where(lvl > thr, (thr - lvl) * (1 - 1 / ratio), 0.0)
        a_att, a_rel = np.exp(-1 / 10.0), np.exp(-1 / 200.0)   # 10 ms attack, 200 ms release
        cur = 0.0
        for i in range(n):
            t = target[i]
            cur = a_att * cur + (1 - a_att) * t if t < cur else a_rel * cur + (1 - a_rel) * t
            g_db[i] = cur
        g_db -= g_db[lvl > peak - 6].mean() if np.any(lvl > peak - 6) else 0.0   # makeup
    if gate < 0:
        open_ = lvl > peak + gate
        hold = int(150)                                    # stay open 150 ms after the voice stops
        idx = np.flatnonzero(open_)
        held = np.zeros(n, bool)
        for i in idx:
            held[i:i + hold] = True
        gl = np.zeros(n); cur = 0.0
        a_open, a_close = np.exp(-1 / 3.0), np.exp(-1 / 60.0)
        for i in range(n):
            t = 1.0 if held[i] else 0.0
            cur = a_open * cur + (1 - a_open) * t if t > cur else a_close * cur + (1 - a_close) * t
            gl[i] = cur
        gl[gl < 1e-4] = 0.0
        g = 10 ** (g_db / 20) * gl
    else:
        g = 10 ** (g_db / 20)
    return np.interp(np.arange(len(mix)), np.arange(n) * hop + hop / 2, g)


def deess_band(x: np.ndarray, fs: int) -> np.ndarray:
    """The sibilance band (about 4.5-11 kHz), zero-phase so x - band is exactly the rest."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [4500 / (fs / 2), min(11000, fs * 0.45) / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def deess_gain(mix: np.ndarray, fs: int, amount: float) -> np.ndarray | None:
    """
    Gain (0..1, per sample) for the sibilance band: when "s" energy jumps up
    relative to the whole mix, turn just that band down. Vowels are untouched.
    """
    if amount <= 0:
        return None
    band = deess_band(mix, fs)
    hop = max(1, int(fs * 0.001))
    n = len(mix) // hop + 1
    def lvl(a):
        pad = np.zeros(n * hop); pad[:len(a)] = (a ** 2).mean(axis=1)
        return 10 * np.log10(uniform_filter1d(pad.reshape(n, hop).mean(axis=1), 5) + 1e-14)
    full, sib = lvl(mix), lvl(band)
    # vowels sit ~25-35 dB under the full level in this band; "s" sounds come within ~10 dB of it
    over = np.clip(sib - full + 16.0, 0.0, None)
    target = -np.minimum(over * 1.2, 18.0) * amount
    target[sib < full.max() - 60] = 0.0
    a_att, a_rel = np.exp(-1 / 2.0), np.exp(-1 / 50.0)    # 2 ms down, 50 ms back up
    g = np.zeros(n); cur = 0.0
    for i in range(n):
        t = target[i]
        cur = a_att * cur + (1 - a_att) * t if t < cur else a_rel * cur + (1 - a_rel) * t
        g[i] = cur
    if g.min() > -0.1:
        return None
    return np.interp(np.arange(len(mix)), np.arange(n) * hop + hop / 2, 10 ** (g / 20))


_tilt_cache: dict = {}


def brightness_curve(n_bins: int, fs: int, db_per_oct: float):
    """
    Power-spectrum gain for a tilt of db_per_oct around 1 kHz (None if flat).
    The tilt only acts across the voice's range (150 Hz - 6 kHz) and stays flat
    beyond it, so "brighter" doesn't turn into boosted hiss at 10-20 kHz.
    """
    if abs(db_per_oct) < 1e-3:
        return None
    key = (n_bins, fs, round(db_per_oct, 3))
    if key not in _tilt_cache:
        f = np.arange(n_bins) * (fs / 2.0) / (n_bins - 1)
        octs = np.log2(np.clip(f, 150.0, 6000.0) / 1000.0)
        gain_db = np.clip(db_per_oct * octs, -12.0, 12.0)
        _tilt_cache[key] = 10.0 ** (gain_db / 10.0)  # power spectrum -> /10
    return _tilt_cache[key]


def voice_motion(n: int, fp_ms: float, note_on_s: float, p: dict, rng) -> np.ndarray:
    """
    This voice's own pitch movement in cents, frame by frame:
    an independent vibrato (fades in after vibrato_delay_ms, slightly random rate
    and phase per voice) plus a slow random drift like an analog oscillator.
    """
    t = np.arange(n) * fp_ms / 1000.0 - note_on_s   # seconds since note start
    out = np.zeros(n)
    depth = float(p["vibrato_depth_cents"])
    if depth > 0:
        rate = float(p["vibrato_rate_hz"]) * (1.0 + rng.uniform(-0.06, 0.06))
        delay = float(p["vibrato_delay_ms"]) / 1000.0
        fade = smoothstep((t - delay) / 0.35)          # singers ease into vibrato
        out += depth * fade * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))
    drift = float(p["drift_cents"])
    if drift > 0 and n > 4:
        w = rng.standard_normal(n + 400)
        size = max(1, int(round(250.0 / fp_ms)))       # wander over ~1/4 s and slower
        for _ in range(3):
            w = uniform_filter1d(w, size=size, mode="nearest")
        w = w[200:200 + n]
        out += drift * w / (w.std() + 1e-9) if w.std() > 0 else 0.0
    return out


def render_harmony(fs, an, notes, cfg, total_len, rng):
    fp = cfg["analysis"]["frame_period_ms"]
    fp_s = fp / 1000.0
    f0, sp, ap = an["f0"], an["sp"], an["ap"]
    n_frames = len(f0)

    stems: dict[int, np.ndarray] = {}
    if not notes:
        return stems

    contours = {}  # per vibrato window
    # pan_mode "pitch": each track keeps one place, lowest part left, highest right,
    # spaced evenly by the track's median pitch (so a part doesn't wander as it moves)
    by_track: dict[int, list[int]] = {}
    for nt in notes:
        by_track.setdefault(nt.channel, []).append(nt.pitch)
    order = sorted(by_track, key=lambda c: (float(np.median(by_track[c])), c))
    track_place = {c: (2.0 * i / (len(order) - 1) - 1.0) if len(order) > 1 else 0.0
                   for i, c in enumerate(order)}

    # for choke_tails: when does the next note on the same track begin?
    by_ch: dict[int, list[float]] = {}
    for nt in notes:
        by_ch.setdefault(nt.channel, []).append(nt.start)
    for v in by_ch.values():
        v.sort()

    def next_start(nt):
        later = [t for t in by_ch[nt.channel] if t >= nt.end - 0.03 and t > nt.start + 1e-6]
        return later[0] if later else None

    # synthesis runs on the pool; finished notes are mixed in the order they were queued
    jobs = []

    def place_all():
        for fut, (seg_t0, start, end, rel, att, gain, pan, toff, buf) in jobs:
            y = fut.result()
            # amplitude envelope (attack at note start, release after note end)
            t = seg_t0 + np.arange(len(y)) / fs
            env = smoothstep((t - start) / att) * smoothstep((end + rel - t) / max(rel, 1e-3))
            y *= env * gain
            gl, gr = pan_gains(pan)
            s0 = int(round((seg_t0 + toff) * fs))
            if s0 < 0:                            # pushed before the start of the song
                y, s0 = y[-s0:], 0
            m = min(len(y), total_len - s0)
            if m <= 0:
                continue
            buf[s0:s0 + m, 0] += y[:m] * gl
            buf[s0:s0 + m, 1] += y[:m] * gr
        jobs.clear()

    seed = int(cfg["output"]["seed"])
    for ni, nt in enumerate(notes):
        p = channel_params(cfg, nt.channel)
        # each note draws its own randomness (from its track, start and pitch), so editing
        # one note never changes how the others wobble, and unchanged notes can be re-used
        rng = np.random.default_rng([seed, nt.channel, int(round(max(0.0, nt.start) * 1000)), nt.pitch])
        win = float(p["vibrato_window_ms"])
        if win not in contours:
            contours[win] = pitch_contour(f0, fp, win)
        _, vib_ratio = contours[win]

        width = float(p["stereo_width"])
        mode = p["pan_mode"]
        if p.get("pan") is not None:              # fixed per-track position wins
            base_pan = float(p["pan"])
        elif mode == "pitch":
            base_pan = width * track_place[nt.channel]
        elif mode == "alternate":
            base_pan = width * (1.0 if ni % 2 else -1.0)
        elif mode == "left":
            base_pan = -width
        elif mode == "right":
            base_pan = width
        elif isinstance(mode, (int, float)):
            base_pan = float(mode)
        else:
            base_pan = 0.0

        doubles = max(1, int(p["doubles"]))
        gain = db(p["gain_db"] + nt.gain_db) * (nt.velocity / 127.0) ** p["velocity_sensitivity"]
        gain /= np.sqrt(doubles)
        buf = stems.setdefault(nt.channel, np.zeros((total_len, 2)))
        tilt = brightness_curve(sp.shape[1], fs, float(p["brightness_db_oct"]))

        for d in range(doubles):
            # detune = this track's fixed offset + (stacked voices spread evenly
            # across +/-detune_cents, like a supersaw) + a little per-note jitter
            spread = (2.0 * d / (doubles - 1) - 1.0) if doubles > 1 else 0.0
            jitter = rng.uniform(-1, 1) * (0.25 if doubles > 1 else 1.0)
            detune = p["detune_offset_cents"] + p["detune_cents"] * (spread + jitter)
            # timing: the whole voice (its syllables, not just its fades) is placed
            # toff seconds late (+) or early (-) when it's mixed in, below
            toff = (p["timing_offset_ms"] + rng.uniform(-1, 1) * p["timing_spread_ms"]) / 1000.0
            start, end = nt.start, nt.end
            rel = p["release_ms"] / 1000.0
            if p.get("choke_tails"):
                nxt = next_start(nt)
                if nxt is not None:      # fade out by the next note (40 ms crossfade), not over it
                    rel = max(0.04, min(rel, nxt - end + 0.04))
            i0 = max(0, int(np.floor(start / fp_s)) - 1)
            i1 = min(n_frames, int(np.ceil((end + rel) / fp_s)) + 2)
            if i1 - i0 < 3:
                continue

            f0o = f0[i0:i1]
            voiced = f0o > 0
            tgt = midi_to_hz(nt.pitch) * 2.0 ** (detune / 1200.0)
            tf = np.full(i1 - i0, tgt) * vib_ratio[i0:i1] ** p["keep_vibrato"]
            tf *= 2.0 ** ((voice_motion(i1 - i0, fp, start - i0 * fp_s, p, rng)
                           + pitch_life(i1 - i0, fp, float(p["pitch_life_cents"]), rng)) / 1200.0)

            # glide in from the sung pitch (folded to the nearest octave)
            g = int(round(p["glide_ms"] / fp))
            j_on = max(0, int(round(start / fp_s)) - i0)
            if g > 0:
                for j in range(j_on, min(len(tf), j_on + g)):
                    if voiced[j]:
                        src = np.log(f0o[j])
                        dst = np.log(tf[j])
                        src += np.log(2.0) * round((dst - src) / np.log(2.0))
                        w = smoothstep((j - j_on) / g)
                        tf[j] = np.exp((1 - w) * src + w * dst)
            q = quiet_gain(sp, float(p.get("quiet_filter_db", 0)))
            if q is not None:
                q = q[i0:i1]
                voiced = voiced & (q > 0.5)
            tf[~voiced] = 0.0

            sps = sp[i0:i1].copy()
            sps[~voiced] *= max(p["consonants"] ** 2, 1e-6)  # never 0: WORLD blows up on an all-zero envelope
            if q is not None:
                sps *= np.maximum(q ** 2, 1e-6)[:, None]  # sp is power; floor at -60 dB (WORLD needs > 0)
            fr = np.full(i1 - i0, 2.0 ** (p["formant_shift_semitones"] / 12.0))
            if p["formant_follow"]:
                fr[voiced] *= (tf[voiced] / f0o[voiced]) ** p["formant_follow"]
            sps = warp_formants(sps, fr)
            if tilt is not None:
                sps = sps * tilt
            aps = apply_breathiness(ap[i0:i1], tf, p["breathiness"], p["buzz_cutoff_hz"], fs)

            pan = base_pan
            if doubles > 1:
                pan += width * 0.3 * (1 if d % 2 else -1) * ((d + 1) // 2) / doubles
            jobs.append((_POOL.submit(synth, tf, sps, aps, fs, fp),
                         (i0 * fp_s, start, end, rel, max(p["attack_ms"] / 1000.0, 1e-3), gain, pan, toff, buf)))
            if len(jobs) >= 48:
                place_all()

        if (ni + 1) % 10 == 0 or ni + 1 == len(notes):
            print(f"  harmony: {ni + 1}/{len(notes)} notes", end="\r", flush=True)
    place_all()
    print()
    return stems


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap_ = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("vocal", type=Path)
    ap_.add_argument("midi", type=Path)
    ap_.add_argument("-c", "--config", type=Path, default=None,
                     help="settings TOML (default: settings.toml next to this script)")
    ap_.add_argument("-o", "--out", type=Path, default=None,
                     help="output WAV (default: renders/<vocal>_harmonized.wav)")
    ap_.add_argument("-p", "--preset", default=None,
                     help='apply a preset from presets.json / user_presets.json, e.g. "Studio Stack"')
    ap_.add_argument("--list-notes", action="store_true",
                     help="print the parsed MIDI notes and exit")
    args = ap_.parse_args(argv)

    cfg_path = args.config or (HERE / "settings.toml")
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    if args.preset:
        import presets as P
        allp = P.load()
        if args.preset not in allp:
            raise SystemExit(f"No preset called {args.preset!r}. Presets: {', '.join(allp)}")
        cfg = deep_merge(cfg, P.apply_preset({"channel": cfg.get("channel", {})}, allp[args.preset], cfg))
    mcfg = cfg["midi"]

    notes = parse_midi(args.midi, float(mcfg["offset_seconds"]), int(mcfg["transpose"]))
    if args.list_notes:
        for nt in notes:
            print(f"ch{nt.channel:<2} {note_name(nt.pitch):<4} "
                  f"{nt.start:8.3f}s -> {nt.end:8.3f}s  vel {nt.velocity}")
        print(f"{len(notes)} notes")
        return

    print(f"vocal : {args.vocal}")
    print(f"midi  : {args.midi}")
    print(f"config: {cfg_path if cfg_path.exists() else '(built-in defaults)'}"
          f"{f'  + preset {args.preset!r}' if args.preset else ''}")
    out = args.out or (HERE / "renders" / f"{args.vocal.stem}_harmonized.wav")
    render(args.vocal, notes, cfg, out)


def render(vocal: Path, notes: list[Note], cfg: dict, out: Path) -> dict:
    """Render vocal + notes with cfg. Returns {'mix': Path, 'stems': [Path, ...]}."""
    mcfg = cfg["midi"]
    lead_ch = int(mcfg["lead_channel"])
    hch = mcfg["harmony_channels"]
    harm_notes = [nt for nt in notes
                  if nt.channel != lead_ch and (hch == "all" or nt.channel in hch)]
    print(f"  {len(harm_notes)} harmony notes"
          f"{f', lead steered by ch{lead_ch}' if lead_ch else ''}")

    t_start = time.time()
    x, fs = load_audio(vocal)
    an = analyze(x, fs, cfg["analysis"], HERE / ".cache")

    rel_max = max([channel_params(cfg, nt.channel)["release_ms"] for nt in harm_notes] + [0])
    lag_max = max([max(0.0, channel_params(cfg, nt.channel)["timing_offset_ms"])
                   + channel_params(cfg, nt.channel)["timing_spread_ms"] for nt in harm_notes] + [0])
    end_t = max([nt.end for nt in harm_notes] + [0.0]) + (rel_max + lag_max) / 1000.0 + 0.1
    total_len = max(len(x), int(np.ceil(end_t * fs)))

    rng = np.random.default_rng(int(cfg["output"]["seed"]))

    print("  rendering lead and harmonies...", flush=True)
    hits0, miss0 = SYNTH_STATS["hits"], SYNTH_STATS["misses"]
    with ThreadPoolExecutor(1) as lead_pool:           # the lead renders alongside the harmonies
        lead_job = lead_pool.submit(render_lead, x, fs, an, notes, cfg)
        stems = render_harmony(fs, an, harm_notes, cfg, total_len, rng)
        lead = lead_job.result()
    hits, miss = SYNTH_STATS["hits"] - hits0, SYNTH_STATS["misses"] - miss0
    if hits:
        print(f"  re-used {hits} of {hits + miss} unchanged voices")
    if lead is not None and lead_ch:
        # per-note levels on the lead-guide track raise/lower the lead during those notes
        curve = note_gain_curve([nt for nt in notes if nt.channel == lead_ch], len(lead), fs)
        if curve is not None:
            lead = lead * curve

    lead_st = None
    if lead is not None:
        gl, gr = pan_gains(cfg["lead"]["pan"])
        lead_st = np.zeros((total_len, 2))
        g = db(cfg["lead"]["gain_db"])
        lead_st[:len(lead), 0] = lead * g * gl
        lead_st[:len(lead), 1] = lead * g * gr
    harm_total = np.zeros((total_len, 2))
    for s in stems.values():
        harm_total += s

    # shared room: lead + harmonies are sent into one reverb; its tail lengthens the mix
    wet = None
    rcfg = cfg.get("reverb", {})
    if rcfg.get("enabled"):
        print("  adding reverb...", flush=True)
        send = harm_total * float(rcfg["harmony_send"])
        if lead_st is not None:
            send = send + lead_st * float(rcfg["lead_send"])
        wet = apply_reverb(send, fs, rcfg) * float(rcfg["mix"])
        duck = float(rcfg.get("duck", 0))
        if duck > 0:
            wet = wet * reverb_duck_curve(send, len(wet), fs, duck)[:, None]
        pad = len(wet) - total_len
        if pad > 0:
            grow = lambda a: np.concatenate([a, np.zeros((pad, 2))])
            harm_total = grow(harm_total)
            stems = {ch: grow(s) for ch, s in stems.items()}
            if lead_st is not None:
                lead_st = grow(lead_st)
            total_len += pad

    mix = harm_total.copy()
    if lead_st is not None:
        mix += lead_st
    if wet is not None:
        mix += wet

    # mix bus: the same EQ and gain curve go on every stem, so stems still add up to the mix
    mcfg = cfg.get("master", {})
    if mcfg.get("enabled"):
        from scipy.signal import sosfilt
        sos = master_eq(mcfg, fs)
        if sos is not None:
            eq = lambda a: sosfilt(sos, a, axis=0)
        else:
            eq = lambda a: a
        mix = eq(mix)
        dg = deess_gain(mix, fs, float(mcfg.get("deess", 0)))
        if dg is not None:
            # same band reduction on every stem, so they still add up to the mix
            eq0 = eq
            eq = lambda a: (lambda e: e - deess_band(e, fs) * (1 - dg[:, None]))(eq0(a))
            mix = mix - deess_band(mix, fs) * (1 - dg[:, None])
            print(f"  de-ess: up to {-20 * np.log10(dg.min()):.1f} dB off the 's' sounds")
        gcurve = master_gain(mix, fs, mcfg)
        proc = (lambda a: eq(a) * gcurve[:, None]) if gcurve is not None else eq
        if gcurve is not None:
            mix = mix * gcurve[:, None]
        harm_total = proc(harm_total)
        stems = {ch: proc(s) for ch, s in stems.items()}
        if lead_st is not None:
            lead_st = proc(lead_st)
        if wet is not None:
            wet = proc(wet)

    # peak ceiling (same scale applied to stems so they still sum to the mix)
    ceiling = db(cfg["output"]["peak_ceiling_db"])
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    scale = 1.0
    if peak > ceiling:
        scale = ceiling / peak
        print(f"  mix peaked at {20 * np.log10(peak):+.1f} dBFS; "
              f"scaled down {20 * np.log10(scale):.1f} dB")

    out.parent.mkdir(parents=True, exist_ok=True)
    subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[int(cfg["output"]["bit_depth"])]
    sf.write(str(out), mix * scale, fs, subtype=subtype)
    print(f"wrote {out}")

    written = []
    if cfg["output"]["stems"]:
        sdir = out.with_name(out.stem + "_stems")
        sdir.mkdir(exist_ok=True)
        for old in sdir.glob("*.wav"):
            old.unlink()
        parts = []
        if lead_st is not None:
            parts.append(("lead.wav", lead_st))
        parts.append(("harmony.wav", harm_total))
        if len(stems) > 1:
            parts += [(f"harmony_ch{ch}.wav", s) for ch, s in sorted(stems.items())]
        if wet is not None:
            parts.append(("reverb.wav", wet))
        for name, s in parts:
            sf.write(str(sdir / name), s * scale, fs, subtype=subtype)
            written.append(sdir / name)
        print(f"wrote stems to {sdir}")
    print(f"done in {time.time() - t_start:.1f}s")
    return {"mix": out, "stems": written}


if __name__ == "__main__":
    main()
