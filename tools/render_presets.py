r"""
Hear every preset on your projects, side by side, without changing the projects.

  .venv\Scripts\python tools\render_presets.py                       # every project, every preset
  .venv\Scripts\python tools\render_presets.py "My song"             # one project
  .venv\Scripts\python tools\render_presets.py "My song" "Vocoder"   # one project, one preset

Writes listening_tests/presets/<project>/<preset>.wav and a listening page,
listening_tests/presets/index.html, with volumes matched between players.
"""
import contextlib, html, io, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "listening_tests" / "presets"
sys.path.insert(0, str(ROOT))
import harmonize as H, presets as P, server

PROJECTS = sorted(p.name for p in (ROOT / "projects").glob("*")
                  if (p / "vocal.wav").exists() and (p / "project.json").exists())


def render(project: str, name: str, preset: dict):
    proj = json.loads((ROOT / "projects" / project / "project.json").read_text("utf-8"))
    base = server.base_config()
    st = P.apply_preset(proj["settings"], preset, base)
    # respect the project's track mute/solo, like the GUI does
    tracks = proj.get("tracks", [])
    solo = any(t.get("solo") for t in tracks)
    keep = {i + 1 for i, t in enumerate(tracks) if (t.get("solo") if solo else not t.get("mute"))} or set(range(1, 9))
    notes = [n for n in proj["notes"] if n.get("ch", 1) in keep]
    cfg = H.deep_merge(base, st)
    cfg["midi"]["harmony_channels"] = "all"
    cfg["output"]["stems"] = False
    out = HERE / project / f"{name}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        H.render(ROOT / "projects" / project / "vocal.wav", server.notes_from_json(notes), cfg, out)
    print(f"  {project} / {name}: {time.time() - t:.0f}s", flush=True)


def loudness_db(path: Path) -> float:
    """Rough loudness: mean power of the louder half of 50 ms blocks (ignores silences)."""
    import numpy as np, soundfile as sf
    x, fs = sf.read(str(path), always_2d=True)
    m = x.mean(axis=1); hop = int(0.05 * fs); n = len(m) // hop
    e = (m[:n * hop].reshape(n, hop) ** 2).mean(axis=1)
    e = np.sort(e)[n // 2:]
    return 10 * np.log10(e.mean() + 1e-12)


def build_index(presets: dict):
    # volume-match every player to the quietest render, so louder presets don't win for being louder
    loud = {(p, n): loudness_db(HERE / p / f"{n}.wav") for p in PROJECTS for n in presets
            if (HERE / p / f"{n}.wav").exists()}
    floor = min(loud.values()) if loud else 0.0
    rows = []
    for name, pr in presets.items():
        cells = "".join(
            f'<td><audio controls preload="none" data-vol="{10 ** ((floor - loud[(p, name)]) / 20):.3f}" '
            f'src="{html.escape(p)}/{html.escape(name)}.wav"></audio></td>'
            if (p, name) in loud else "<td>—</td>" for p in PROJECTS)
        rows.append(f"<tr><th>{html.escape(name)}<div>{html.escape(pr.get('description', ''))}</div></th>{cells}</tr>")
    head = "".join(f"<th>{html.escape(p)}</th>" for p in PROJECTS)
    (HERE / "index.html").write_text(f"""<!DOCTYPE html><meta charset="utf-8"><title>Preset listening</title>
<style>body{{font:14px system-ui;background:#16181d;color:#ddd;margin:24px}} table{{border-collapse:collapse}}
td,th{{border-bottom:1px solid #333;padding:10px;text-align:left;vertical-align:middle}}
th div{{font-weight:normal;color:#999;max-width:380px;margin-top:4px}} audio{{width:330px}}</style>
<h2>Presets × projects</h2><p style="color:#999">Each row is one preset, applied to each project's own notes and track layout.
Volumes are matched, so you're comparing sound, not loudness. Starting one player stops the others.</p>
<table><tr><th></th>{head}</tr>{''.join(rows)}</table>
<script>document.querySelectorAll('audio').forEach(a=>a.volume=+a.dataset.vol);
document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>a!==e.target&&a.pause()),true)</script>
""", "utf-8")


if __name__ == "__main__":
    presets = P.load()
    projects = [sys.argv[1]] if len(sys.argv) > 1 else PROJECTS
    if not projects:
        raise SystemExit("No projects with a vocal yet: record or import one in the app first.")
    names = [sys.argv[2]] if len(sys.argv) > 2 else list(presets)
    for proj in projects:
        for name in names:
            render(proj, name, presets[name])
    build_index(presets)
    print("wrote", HERE / "index.html")
