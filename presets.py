"""
Sound presets: reproducible "sounds" you can apply to any project.

A preset carries the overall sound (lead, shared harmony, reverb, mix bus) and,
optionally, rules applied to every track's own voice. It never copies a
song's track layout (which track is panned where, track levels), because
track numbers mean different things in different songs.

Format (presets.json maps name -> preset):
{
  "description": "what it sounds like",
  "sections": {              # each section given REPLACES the project's section,
    "lead": {...},           # so the result doesn't depend on leftovers;
    "harmony": {...},        # anything not listed uses the defaults
    "reverb": {...},
    "master": {...}
  },
  "tracks": {                # optional, applied to each track that has its own voice
    "set":   {"key": value},          # set this value
    "scale": {"key": factor},         # multiply the track's value (default if unset)
    "max":   {"key": limit},          # cap the track's value
    "drop":  ["key", ...]             # remove, so the shared harmony value applies
  }
}
The GUI (gui/index.html, applyPreset) applies presets the same way.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

SECTIONS = ("lead", "harmony", "reverb", "master")
ROOT = Path(__file__).resolve().parent
FILE = ROOT / "presets.json"            # built-in sounds that ship with the app
USER_FILE = ROOT / "user_presets.json"  # presets you save (kept out of git)


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def load_builtin() -> dict:
    return _read(FILE)


def load_user() -> dict:
    return _read(USER_FILE)


def load() -> dict:
    """Built-in presets, then yours (one of yours with the same name wins)."""
    return {**load_builtin(), **load_user()}


def save_user(name: str, preset: dict | None):
    """Store (or with preset=None, delete) one of your presets."""
    name = (name or "").strip()
    if not (1 <= len(name) <= 64) or any(c in name for c in "\r\n"):
        raise ValueError("Preset names must be 1-64 characters")
    user = load_user()
    if preset is None:
        if name not in user:
            raise ValueError(f"“{name}” is a built-in preset (edit presets.json to change it)")
        user.pop(name)
    else:
        if not isinstance(preset, dict):
            raise ValueError("A preset must be an object")
        user[name] = preset
    tmp = USER_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(user, indent=1), "utf-8")
    tmp.replace(USER_FILE)


def apply_preset(settings: dict, preset: dict, defaults: dict) -> dict:
    """Return a copy of a project's settings with the preset applied."""
    s = copy.deepcopy(settings)
    for sec, vals in preset.get("sections", {}).items():
        if sec in SECTIONS:
            s[sec] = copy.deepcopy(vals)
    # a lead track is part of the song, not the sound: keep the lead following it
    lead_ch = s.get("midi", {}).get("lead_channel", defaults.get("midi", {}).get("lead_channel", 0))
    if lead_ch and s.get("lead", {}).get("mode") == "snap":
        s["lead"]["mode"] = "midi"
    ops = preset.get("tracks") or {}
    for ch in s.get("channel", {}).values():
        for k in ops.get("drop", []):
            ch.pop(k, None)
        shared = {**defaults.get("harmony", {}), **s.get("harmony", {})}
        for k, f in ops.get("scale", {}).items():
            v = ch.get(k, shared.get(k))
            if isinstance(v, (int, float)):
                ch[k] = round(v * f, 3)
        for k, lim in ops.get("max", {}).items():
            v = ch.get(k, shared.get(k))
            if isinstance(v, (int, float)) and v > lim:
                ch[k] = lim
        ch.update(copy.deepcopy(ops.get("set", {})))
    return s


def from_settings(settings: dict, description: str = "") -> dict:
    """Capture a project's overall sound as a preset (track voices stay with the project)."""
    return {"description": description,
            "sections": {sec: copy.deepcopy(settings.get(sec, {})) for sec in SECTIONS}}
