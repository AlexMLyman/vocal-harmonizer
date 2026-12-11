#!/usr/bin/env python
r"""
Local GUI server for the harmonizer.

  .venv\Scripts\python server.py          (or double-click start.bat)

Opens http://127.0.0.1:8765 in your browser. Only listens on this computer.
Projects are stored in ./projects/<name>/ (project.json, vocal.wav, takes/, renders/).
"""

from __future__ import annotations

import contextlib
import io
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import mido
import numpy as np
import soundfile as sf

import harmonize as H
import presets as P

ROOT = Path(__file__).resolve().parent
GUI = ROOT / "gui"
PROJECTS = ROOT / "projects"
PORT = 8765
render_lock = threading.Lock()


def base_config() -> dict:
    p = ROOT / "settings.toml"
    return H.load_config(p if p.exists() else None)


NAME_RE = r"[A-Za-z0-9 _\-]{1,64}"


def proj_dir(name: str, create: bool = True) -> Path:
    if not re.fullmatch(NAME_RE, name or ""):
        raise ValueError("Project names may use letters, numbers, spaces, - and _")
    d = PROJECTS / name
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def make_shortcut() -> str:
    """Put a "Vocal Harmonizer" shortcut on the desktop that runs start.bat. Returns its path."""
    import subprocess
    ps = r"""
$desk = if ($env:VH_DESKTOP) { $env:VH_DESKTOP } else { [Environment]::GetFolderPath('Desktop') }
$lnk = Join-Path $desk 'Vocal Harmonizer.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $env:VH_START
$s.WorkingDirectory = $env:VH_DIR
$s.IconLocation = $env:VH_ICON
$s.WindowStyle = 7
$s.Description = 'Open Vocal Harmonizer'
$s.Save()
$lnk
"""
    env = dict(os.environ, VH_START=str(ROOT / "start.bat"), VH_DIR=str(ROOT), VH_ICON=str(GUI / "icon.ico") + ",0")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                       capture_output=True, text=True, env=env, timeout=60)
    if r.returncode or not r.stdout.strip():
        raise RuntimeError("Couldn't make the shortcut: " + (r.stderr.strip() or "unknown error"))
    return r.stdout.strip().splitlines()[-1]


def unique_path(folder: Path, prefix: str) -> Path:
    """folder/prefix_YYYYmmdd_HHMMSS[_n].wav that doesn't exist yet."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    p, n = folder / f"{prefix}_{stamp}.wav", 1
    while p.exists():
        p, n = folder / f"{prefix}_{stamp}_{n}.wav", n + 1
    return p


def file_url(path: Path) -> str:
    rel = path.relative_to(PROJECTS).as_posix()
    return "/projects/" + quote(rel) + f"?t={int(time.time() * 1000)}"


def load_project(d: Path) -> dict:
    pj = d / "project.json"
    data = json.loads(pj.read_text("utf-8")) if pj.exists() else {
        # a new project: Track 1 is the lead, and the lead is tuned to its notes
        "settings": {"midi": {"lead_channel": 1}, "lead": {"mode": "midi"}},
        "tracks": [{"name": "Lead", "mute": False, "solo": False, "hidden": False}],
    }
    data.setdefault("bpm", 90)
    data.setdefault("snap", "0.5")  # grid size in beats (0.5 = 1/8 note)
    data.setdefault("notes", [])
    data.setdefault("settings", {})
    data["has_vocal"] = (d / "vocal.wav").exists()
    data["undo_takes"] = len(list((d / "takes").glob("take_*.wav"))) if (d / "takes").exists() else 0
    mix = d / "renders" / "mix.wav"
    data["render"] = render_info(mix) if mix.exists() else None
    return data


def render_info(mix: Path) -> dict:
    sdir = mix.with_name(mix.stem + "_stems")
    stems = sorted(sdir.glob("*.wav")) if sdir.exists() else []
    return {"mix": file_url(mix),
            "stems": [{"name": s.stem, "url": file_url(s)} for s in stems]}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def syllable_features(x: np.ndarray, fs: int, f0: np.ndarray, fp_s: float) -> dict:
    """
    Find consonants and syllable breaks on the same frame grid as f0.
      cons: [[start_s, end_s], ...]  unvoiced noisy regions (s, t, k, sh, f, breaths)
      dips: [t_s, ...]               loudness dips inside sung regions (m, n, l, w...)
    """
    from scipy.ndimage import uniform_filter1d
    n = len(f0)
    edb, hfr = H.spectral_frames(x, fs, n, fp_s * 1000.0)
    ref = np.percentile(edb, 99)
    voiced = f0 > 0

    # consonants: unvoiced, audible, and noisy (lots of energy above 3 kHz)
    cmask = (~voiced) & (edb > ref - 38) & (hfr > 0.25)
    for s, e in _runs(~cmask):                 # close 1-2 frame gaps
        if 0 < s and e < n and e - s <= 2:
            cmask[s:e] = True
    cons = [[round(s * fp_s, 3), round(e * fp_s, 3)]
            for s, e in _runs(cmask) if e - s >= 2]

    # syllable dips: a local loudness minimum >= 6 dB below both neighbours
    es = uniform_filter1d(edb, 3)
    w = max(3, int(round(0.15 / fp_s)))
    loc = max(2, int(round(0.08 / fp_s)))
    dips, last = [], -1e9
    for i in range(w, n - w):
        if not voiced[i] or es[i] < ref - 50:
            continue
        if es[i] > es[i - loc:i + loc + 1].min():
            continue
        depth = min(es[i - w:i].max(), es[i + 1:i + w + 1].max()) - es[i]
        if depth >= 6 and (i * fp_s - last) >= 0.1:
            dips.append(round(i * fp_s, 3))
            last = i * fp_s
    return {"cons": cons, "dips": dips}


def notes_from_json(items) -> list[H.Note]:
    out = []
    for n in items:
        st, dur = float(n["start"]), float(n["dur"])
        if dur <= 0:
            continue
        out.append(H.Note(st, st + dur, int(n["pitch"]),
                          int(n.get("vel", 100)), int(n.get("ch", 1)),
                          float(n.get("gain_db", 0) or 0)))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def write_midi(notes: list[H.Note], bpm: float, path: Path):
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ev = []
    to_ticks = lambda s: int(round(s * bpm / 60.0 * tpb))
    for n in notes:
        ch = max(0, min(15, n.channel - 1))
        ev.append((to_ticks(n.start), 1, mido.Message("note_on", note=n.pitch,
                                                       velocity=n.velocity, channel=ch)))
        ev.append((to_ticks(n.end), 0, mido.Message("note_off", note=n.pitch,
                                                     velocity=0, channel=ch)))
    ev.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for tick, _, msg in ev:
        msg.time = tick - last
        last = tick
        tr.append(msg)
    mid.save(str(path))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        if "/api/" in self.path and not self.path.startswith("/api/project?"):
            sys.stderr.write("  " + fmt % args + "\n")

    # ---- helpers ----
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        if not path.is_file():
            return self.send_error(404)
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n) if n else b""

    def route(self, method):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = unquote(url.path)
        try:
            if method == "GET":
                if path in ("/", "/index.html"):
                    return self.send_file(GUI / "index.html")
                if path in ("/icon.ico", "/favicon.ico"):
                    return self.send_file(GUI / "icon.ico")
                if path.startswith("/projects/"):
                    f = (PROJECTS / path[len("/projects/"):]).resolve()
                    if PROJECTS.resolve() not in f.parents:
                        return self.send_error(403)
                    return self.send_file(f)
                if path == "/api/projects":
                    PROJECTS.mkdir(exist_ok=True)
                    names = sorted((p.name for p in PROJECTS.iterdir()
                                    if p.is_dir() and re.fullmatch(NAME_RE, p.name)), key=str.lower)
                    return self.send_json({"projects": names})
                if path == "/api/defaults":
                    return self.send_json(base_config())
                if path == "/api/presets":
                    return self.send_json({"presets": P.load(), "builtin": list(P.load_builtin())})
                if path == "/api/project":
                    return self.send_json(load_project(proj_dir(q["p"])))
                if path == "/api/analysis":
                    return self.api_analysis(proj_dir(q["p"]))
            elif method == "POST":
                if path == "/api/project":
                    d = proj_dir(q["p"])
                    data = json.loads(self.body())
                    keep = {k: data[k] for k in
                            ("bpm", "snap", "notes", "settings", "latency_ms", "tracks") if k in data}
                    (d / "project.json").write_text(json.dumps(keep, indent=1), "utf-8")
                    return self.send_json({"ok": True})
                if path == "/api/presets":
                    data = json.loads(self.body())
                    P.save_user(data.get("name"), data.get("settings"))
                    return self.send_json({"ok": True})
                if path == "/api/vocal":
                    at = float(q["at"]) if "at" in q else None
                    return self.api_vocal(proj_dir(q["p"]), at)
                if path == "/api/vocal_edit":
                    return self.api_vocal_edit(proj_dir(q["p"]))
                if path == "/api/vocal_undo":
                    return self.api_vocal_undo(proj_dir(q["p"]))
                if path == "/api/render":
                    return self.api_render(proj_dir(q["p"]))
                if path in ("/api/project_rename", "/api/project_copy"):
                    src, dst = proj_dir(q["p"], create=False), proj_dir(q["to"], create=False)
                    if not src.is_dir():
                        return self.send_json({"error": f"There's no project called {src.name}."}, 404)
                    if dst.exists() and dst.resolve() != src.resolve():
                        return self.send_json({"error": f"There's already a project called {dst.name}."}, 409)
                    if path == "/api/project_rename":
                        src.rename(dst)          # also handles a change of capitals only
                    else:                        # a copy leaves out old takes and videos
                        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("takes", "video"))
                    return self.send_json({"ok": True, "name": dst.name})
                if path == "/api/project_delete":
                    d = proj_dir(q["p"], create=False)
                    if d.is_dir():               # kept in projects/.deleted, not erased
                        bin_ = PROJECTS / ".deleted"
                        bin_.mkdir(exist_ok=True)
                        d.rename(bin_ / f"{d.name} {time.strftime('%Y-%m-%d %H%M%S')}")
                    return self.send_json({"ok": True})
                if path == "/api/shortcut":
                    return self.send_json({"ok": True, "path": make_shortcut()})
                if path == "/api/open_folder":
                    d = proj_dir(q["p"])
                    os.startfile(d) if hasattr(os, "startfile") else webbrowser.open(d.as_uri())
                    return self.send_json({"ok": True})
                if path == "/api/import_midi":
                    notes = H.parse_midi(io.BytesIO(self.body()))
                    return self.send_json({"notes": [
                        {"start": n.start, "dur": n.end - n.start, "pitch": n.pitch,
                         "vel": n.velocity, "ch": n.channel} for n in notes]})
                if path == "/api/export_midi":
                    d = proj_dir(q["p"])
                    data = json.loads(self.body())
                    out = d / "chords.mid"
                    write_midi(notes_from_json(data["notes"]), float(data["bpm"]), out)
                    return self.send_json({"url": file_url(out)})
            self.send_error(404)
        except Exception as e:  # report to the GUI
            traceback.print_exc()
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    # ---- endpoints ----
    def api_vocal(self, d: Path, at: float | None):
        """
        Save a vocal. at=None replaces the whole vocal; at=<seconds> punches the
        new audio in at that position, keeping everything before and after it.
        The previous vocal is always kept in takes/ so it can be restored.
        """
        new, fs_new = sf.read(io.BytesIO(self.body()), dtype="float64", always_2d=True)
        new = new.mean(axis=1)
        voc = d / "vocal.wav"
        old = backup = None
        if voc.exists():
            if at is not None:
                old, fs = sf.read(str(voc), dtype="float64", always_2d=True)
                old = old.mean(axis=1)
            backup = unique_path(d / "takes", "take")
            voc.rename(backup)
        if old is None:
            out, fs = new, fs_new
            if at:  # punch-in with no existing vocal: pad silence before it
                out = np.concatenate([np.zeros(int(round(at * fs))), new])
        else:
            if fs_new != fs:  # match the existing vocal's sample rate
                from math import gcd
                from scipy.signal import resample_poly
                g = gcd(int(fs), int(fs_new))
                new = resample_poly(new, int(fs) // g, int(fs_new) // g)
            s0 = int(round(at * fs))
            end = s0 + len(new)
            out = np.zeros(max(len(old), end))
            out[:len(old)] = old
            w = np.ones(len(new))
            fade = min(int(0.012 * fs), len(new) // 2)
            if fade > 0:
                ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
                w[:fade] = ramp
                if end < len(old):  # only fade back to the old audio if there is some
                    w[-fade:] = ramp[::-1]
            out[s0:end] = out[s0:end] * (1 - w) + new * w
        sf.write(str(voc), out, fs, subtype="PCM_24")
        quick = False
        if old is not None:
            # re-analyse only the punched region (reusing the old vocal's analysis)
            try:
                t_start = time.time()
                old_x, _ = H.load_audio(backup)   # read back exactly as analysis sees them
                new_x, _ = H.load_audio(voc)
                with render_lock:
                    quick = H.analyze_punch(old_x, new_x, fs, base_config()["analysis"],
                                            ROOT / ".cache", at, at + len(new) / fs)
                if quick:
                    print(f"  quick re-analysis of {len(new) / fs:.1f}s punch "
                          f"in {time.time() - t_start:.1f}s")
            except Exception:
                traceback.print_exc()
        self.send_json({"ok": True, "duration": len(out) / fs, "sr": fs, "quick_analysis": quick})

    def api_vocal_edit(self, d: Path):
        """
        Edit the vocal in place. JSON body:
          {"op": "move" | "copy" | "silence", "start": s, "end": s, "to": s}
        move: cut [start, end] and place it at `to` (leaving silence behind)
        copy: place a copy of [start, end] at `to`
        silence: silence [start, end]
        Placed audio overwrites what's there, with short crossfades at the edges.
        """
        voc = d / "vocal.wav"
        if not voc.exists():
            return self.send_json({"error": "There's no vocal to edit yet."}, 400)
        data = json.loads(self.body())
        op = data["op"]
        x, fs = sf.read(str(voc), dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        i0 = max(0, int(round(float(data["start"]) * fs)))
        i1 = min(len(x), int(round(float(data["end"]) * fs)))
        if i1 - i0 < int(0.02 * fs):
            return self.send_json({"error": "Select a longer stretch of audio."}, 400)
        piece = x[i0:i1].copy()
        out = x.copy()
        fade = min(int(0.012 * fs), (i1 - i0) // 2)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade)) if fade else np.zeros(0)
        regions = []

        if op in ("move", "silence"):
            g = np.zeros(i1 - i0)                 # fade the old audio out/in at the edges
            if fade:
                g[:fade] = ramp[::-1]
                g[-fade:] = ramp
            out[i0:i1] *= g
            regions.append((i0 / fs, i1 / fs))
        if op in ("move", "copy"):
            s0 = max(0, int(round(float(data["to"]) * fs)))
            end = s0 + len(piece)
            orig_len = len(out)
            if end > len(out):
                out = np.concatenate([out, np.zeros(end - len(out))])
            w = np.ones(len(piece))
            if fade:
                w[:fade] = ramp
                if end < orig_len:
                    w[-fade:] = ramp[::-1]
            out[s0:end] = out[s0:end] * (1 - w) + piece * w
            regions.append((s0 / fs, end / fs))
        elif op != "silence":
            return self.send_json({"error": f"Unknown edit '{op}'"}, 400)

        backup = unique_path(d / "takes", "take")
        voc.rename(backup)
        sf.write(str(voc), out, fs, subtype="PCM_24")
        quick = False
        try:
            old_x, _ = H.load_audio(backup)
            new_x, _ = H.load_audio(voc)
            with render_lock:
                quick = H.analyze_regions(old_x, new_x, fs, base_config()["analysis"],
                                          ROOT / ".cache", regions)
        except Exception:
            traceback.print_exc()
        self.send_json({"ok": True, "duration": len(out) / fs, "quick_analysis": quick})

    def api_vocal_undo(self, d: Path):
        takes = (sorted((d / "takes").glob("take_*.wav"), key=lambda p: p.stat().st_mtime)
                 if (d / "takes").exists() else [])
        if not takes:
            return self.send_json({"error": "No earlier version to go back to."}, 400)
        voc = d / "vocal.wav"
        if voc.exists():
            voc.rename(unique_path(d / "takes", "undone"))
        takes[-1].rename(voc)
        self.send_json({"ok": True, "remaining": len(takes) - 1})

    def api_analysis(self, d: Path):
        voc = d / "vocal.wav"
        if not voc.exists():
            return self.send_json({"f0": [], "fp": 10})
        cfg = base_config()
        x, fs = H.load_audio(voc)
        with render_lock:
            an = H.analyze(x, fs, cfg["analysis"], ROOT / ".cache")
        f0 = an["f0"]
        step = max(1, int(round(10.0 / cfg["analysis"]["frame_period_ms"])))
        f0 = f0[::step]
        m = np.where(f0 > 0, H.hz_to_midi(np.where(f0 > 0, f0, 1.0)), 0.0)
        fp_ms = cfg["analysis"]["frame_period_ms"] * step
        feats = syllable_features(x, fs, f0, fp_ms / 1000.0)
        self.send_json({"fp": fp_ms, "f0": [round(float(v), 2) for v in m], **feats})

    def api_render(self, d: Path):
        voc = d / "vocal.wav"
        if not voc.exists():
            return self.send_json({"error": "Record or import a vocal first."}, 400)
        data = json.loads(self.body())
        cfg = H.deep_merge(base_config(), data.get("settings", {}))
        cfg["midi"]["harmony_channels"] = "all"
        notes = notes_from_json(data.get("notes", []))
        log = io.StringIO()
        with render_lock, contextlib.redirect_stdout(log):
            H.render(voc, notes, cfg, d / "renders" / "mix.wav")
        print(log.getvalue())
        info = render_info(d / "renders" / "mix.wav")
        info["log"] = log.getvalue()
        self.send_json(info)


class Server(ThreadingHTTPServer):
    # on Windows, address reuse would let a second copy share the port silently
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def main():
    if "--make-shortcut" in sys.argv:    # used by setup.bat
        try:
            print("Added a shortcut:", make_shortcut())
        except Exception as e:
            print(e)
            sys.exit(1)
        return
    PROJECTS.mkdir(exist_ok=True)
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else PORT
    url = f"http://127.0.0.1:{port}/"
    try:
        srv = Server(("127.0.0.1", port), Handler)
    except OSError:                      # already running (or the port is taken)
        print(f"Vocal Harmonizer is already running at {url}. Opening it in your browser.")
        print("(If it doesn't open, another program is using that port: run  server.py --port 8770)")
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        sys.exit(3)                      # start.bat closes its window on this
    print(f"Vocal Harmonizer running at {url}  (Ctrl+C to quit)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
