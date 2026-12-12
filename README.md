# Vocal Harmonizer

Turn a take of your voice into a stack of harmonies, the effect behind songs like Imogen Heap's "Hide and Seek" and Bon Iver's "Woods". Draw the chords on a piano roll and every note becomes a copy of *your own voice* singing that pitch, with your words and timing. It runs entirely on your computer.

![The Vocal Harmonizer app: harmony notes drawn on a piano roll above and below the sung melody, with the track list and sound settings on the right](docs/screenshot.jpg)


## Install

Vocal Harmonizer runs on Windows with Python 3.11, 3.12 or 3.13 (setup offers to install Python if you don't have it). Apart from Python itself, everything stays inside the app's folder, and deleting the folder removes it all.

### If you're comfortable with git

```
git clone https://github.com/AlexMLyman/vocal-harmonizer.git
cd vocal-harmonizer
start.bat
```

On first run, `start.bat` calls `setup.bat`. That creates a `.venv` and installs the pinned `requirements.txt` (numpy, scipy, soundfile, pyworld, mido; about 50 MB, binary wheels only). Then it starts `server.py` and opens `http://127.0.0.1:8765`, which listens on localhost only.

To do it by hand instead:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python server.py            # --port 8770, --no-browser
```

For offline installs, `tools\download_wheels.bat` fills a `wheels\` folder; when that folder exists, `setup.bat` installs from it with `--no-index`. macOS and Linux are untested. The manual steps above should be a starting point, though pyworld may have to build from source, which needs a C compiler.

### Step by step (no coding experience needed)

1. **Download Vocal Harmonizer.** On this project's GitHub page, click the green **Code** button, then **Download ZIP**.
2. **Unzip it.** Right-click the downloaded file, choose **Extract All…**, and put the folder somewhere easy to find, like Documents. Don't run it from inside the ZIP.
3. **Double-click `start.bat`** in that folder. If Windows shows a "Windows protected your PC" warning, click **More info**, then **Run anyway**.

The first time, a black window appears. If Python isn't installed, it offers to install it for you: press **Y**. (If that doesn't work, install Python 3.13 from [python.org](https://www.python.org/downloads/windows/), ticking **"Add python.exe to PATH"** on the installer's first screen, then double-click `start.bat` again.) Then it spends a minute or two downloading what the app needs. At the end it asks whether you'd like a desktop shortcut (you can also add one later from the app's **⋯** menu). After that, the app opens in your web browser. Leave the black window open while you use the app, and close it when you're done. Next time, double-click `start.bat` again; it opens straight away. If the app is already running, `start.bat` just opens it in your browser again.

## Making your first stack

1. **Record** with **● Rec**, or import a recording from the **⋯** menu. Use headphones, so the chord preview doesn't bleed into the mic. Your vocal appears as a waveform along the top, and your sung pitch as a white line across the roll. Your first take also fills the **Lead** track (Track 1) with the notes you sang.
2. **Check the Lead track.** In a new project, Track 1 is the lead: your voice is tuned to its notes, and it doesn't become a harmony. If you sang a wrong note (say, the bass part instead of the melody), move that note on the Lead track and the lead follows. Where the Lead track has no note, your voice snaps to the nearest note in the chords. **Lead vocal**, under the track list, picks a different track to follow, or lets your voice snap to the chords, stay as you sang it, or drop out.
3. **Clean up the silences.** Breaths and room noise can turn into buzzes once they're harmonized. Drag across a breath in the waveform strip and press <kbd>Delete</kbd>.
4. **Draw notes.** Click in the grid to place a note, or pick a chord shape (Major, Min7, …) next to the track name and click to place the whole chord. Drag to move, drag the right edge to resize, right-click to delete. Note edges snap to where you actually start and stop singing. For a head start, **Notes from your vocal** in the sidebar can transcribe your melody or add a third or fifth above it.
5. **Use tracks.** Each of the 8 tracks is a "singer" with its own pan, detune, timing and tone (**Track voice**). **✦ Auto-spread voices** gives every track a complementary character in one click.
6. **Pick a sound** under **Sound → Apply a preset**, then **Render**. Playback switches to the result (the **Mix** toggle at the top). Re-rendering after a small edit is quick: only the notes you changed are rebuilt.

To set a slider exactly, click its number and type a value; double-click the slider (or click **×**) to reset it. Hover over a setting's name for what it does.

| Preset | Sounds like |
|---|---|
| **Virtual Choir** | a handful of virtual backup singers: bright and up front, a little loose like real people |
| **Cathedral** | singing in a big stone hall |
| **Studio Stack** | polished, perfectly tight studio harmonies, airy, with a small room behind them |
| **Vocoder** | classic robotic vocoder: dry, buzzy, punchy |

A preset sets the overall sound (lead, harmonies, reverb, mix bus). Your song's track layout stays as it is, and so does the Lead track: the lead keeps following it. **Save as preset…** keeps your own sounds in `user_presets.json`. Before any preset is applied, your exact settings are saved as "(before last preset)", so you can always go back.

Projects save automatically to `projects\<name>\`: `vocal.wav`, the notes, earlier takes in `takes\`, and the latest render plus separate stems in `renders\`. The **✎** button next to the project name renames, copies or deletes a project, or opens its folder. Deleted projects go to `projects\.deleted`, so you can get them back. To get your song out, use **⋯ → Download the mix (WAV)**. The **Shortcuts** section of the sidebar lists every key.

## Tips

- **Pitchy landings are fine.** The lead is tuned to the Lead track, or snapped to the chords where there's no lead note, which pulls in big jumps.
- **Tight harmonies:** turn on *Cut tails at next note* so each note's fade doesn't overlap the next one.
- **Punch-in:** put the playhead where you want and hit Rec. Only what you sing over is replaced, and every earlier version is kept in `takes\`.


## Command line

Everything the app does is also available as a script, if you'd rather draw the chords in your own DAW:

```
.venv\Scripts\python harmonize.py my_vocal.wav my_chords.mid -p "Studio Stack" -o out.wav
```

Export the MIDI from the very start of your project; timing is read in seconds. `-p` picks a preset; `-c` points at a settings file (default `settings.toml`, which documents every setting). `--list-notes` prints the MIDI notes with their times, to check alignment.

`tools\render_presets.py` renders every preset on every project and builds a side-by-side listening page in `listening_tests\presets\index.html`. `tools\make_test_input.py` writes a synthetic test vocal for checking that things work.

## How it works

The vocal is analysed once (cached) with the [WORLD vocoder](https://github.com/mmorise/World), via [pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder). WORLD separates your voice into pitch, the shape of your vowels (spectral envelope) and breathiness (aperiodicity). Each harmony note re-synthesises that voice at a new pitch while keeping your vowel shapes, consonants and timing. Per-track detune, timing, vibrato, drift and pan make the voices sound like separate singers. The result goes through a shared reverb and an optional mix bus (EQ, de-esser, compressor, gate).

| File | What it is |
|---|---|
| `start.bat`, `setup.bat` | launch / one-time setup |
| `server.py` | the local web server behind the app |
| `gui/index.html` | the whole app interface (no internet needed) |
| `harmonize.py` | analysis and rendering engine, and the command-line tool |
| `presets.py`, `presets.json` | how presets apply, and the built-in sounds |
| `settings.toml` | default settings, all documented |

## Troubleshooting

- **"Python 3.11, 3.12 or 3.13 is needed"**: install Python from python.org with "Add python.exe to PATH" ticked, then run `start.bat` again.
- **The page doesn't open**: browse to `http://127.0.0.1:8765` yourself. If something else uses that port, run `.venv\Scripts\python server.py --port 8770`.
- **Setup failed partway**: delete the `.venv` folder and run `setup.bat` again.


## AI Disclosure

The code in this repository including this README was written with extensive assistance from Claude Opus 5.5

## License

MIT, see [LICENSE](LICENSE). It builds on the [WORLD vocoder](https://github.com/mmorise/World) (modified BSD license) and [pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder) (MIT).
