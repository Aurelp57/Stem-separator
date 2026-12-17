# Stem Separator

Split a song into separate instrument tracks (stems), then drop them into
Ableton Live (or any DAW) to mute a part and play it yourself.

![The Stem Separator window](docs/images/screenshot.png)

- **6 stems**: vocals, drums, bass, guitar, piano and "other" (everything else).
- **Backing tracks**: one click gives you the song *without* the instruments you
  want to play, e.g. "Backing (no Piano).wav".
- **Ableton-ready WAV files**: same length, sample rate and start as the original,
  so they line up sample for sample. 16-bit, 24-bit or 32-bit float.
- **Drag and drop both ways**: drop songs onto the window, drag the stems out of it
  into Ableton's Arrangement view.
- **Runs locally** on Windows (NVIDIA GPU or CPU), macOS (Apple Silicon or Intel) and
  Linux. Nothing is uploaded anywhere.
- **Command line** too, for batches and scripts.

Separation is done by [Demucs](https://github.com/adefossez/demucs) (Hybrid
Transformer Demucs), the state-of-the-art open-source model from Meta AI research.

> **Status: early version (0.1).** It works, but expect rough edges. Bug reports and
> contributions are very welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Installation

You need [uv](https://docs.astral.sh/uv/), a tool that installs the right Python
and dependencies for your machine (including the GPU build of PyTorch on Windows),
and [git](https://git-scm.com/downloads).

**macOS** (Terminal):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/aurelp57/stem-separator.git
cd stem-separator
uv sync
```

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/aurelp57/stem-separator.git
cd stem-separator
uv sync
```

The first `uv sync` downloads Python, PyTorch and Qt: about 300 MB on macOS, around
3 GB on Windows (PyTorch with CUDA). The separation model itself (55 MB) is downloaded the first time
you separate a song; after that everything works offline.

To update later: `git pull` then `uv sync`.

## Usage

### Desktop app

```sh
uv run stem-separator-gui
```

1. Drop one or more songs on the window (or click **Add songs…**).
   WAV, AIFF, FLAC, MP3 and OGG work out of the box; M4A/AAC need
   [ffmpeg](https://ffmpeg.org/download.html) to be installed.
2. Untick the stems you don't need. Under **Backing track without**, tick the
   instrument(s) you want to play: you also get a file with everything else.
3. Click **Separate**.
4. Drag **Drag all stems** (or files of the list) into Ableton Live.

### Command line

```sh
# Every stem of a song, in ./stems/<song name>/
uv run stem-separator "My Song.mp3"

# Only drums and bass, plus a backing track without the piano, as 32-bit float
uv run stem-separator "My Song.mp3" --stems drums,bass --without piano --bit-depth 32f

# A whole folder, into a chosen place
uv run stem-separator ~/Music/to-learn/*.mp3 -o ~/Music/Stems
```

`uv run stem-separator --help` lists every option, `--list-models` and
`--list-devices` show what is available.

## Using the stems in Ableton Live

Files are written as:

```
Stems/
└── My Song/
    ├── Vocals.wav
    ├── Drums.wav
    ├── Bass.wav
    ├── Guitar.wav
    ├── Piano.wav
    ├── Other.wav
    └── Backing (no Piano).wav   (if you asked for one)
```

- Drop them all at once into the **Arrangement view**, at the start of the song:
  each file gets its own track, named after the instrument, and they are aligned.
- **Watch out for Warp.** Ableton analyses every long clip on its own and may guess
  a slightly different tempo for each stem, which makes them drift apart. Either
  turn **Warp off** on the clips, or turn off *Auto-Warp Long Samples* in
  *Settings (Preferences) → Record, Warp & Launch* before importing. If you want to change the
  tempo, warp one stem, then copy its warp markers to the others (or group them
  and warp the group).
- No level change is applied: unmuting every stem sounds like the original song
  (their sum is very close to the original mix, not bit-identical). With 16 or
  24-bit files, rare peaks above 0 dBFS are clipped and you get a warning; 32-bit
  float keeps them.
- 24-bit stereo WAV takes about 16 MB per minute and per file: a 4 minute song gives
  about 450 MB for the 6 stems and a backing track.
- Separation is not perfect: you will hear some bleed between stems (the piano
  stem is the weakest). Two guitars, or a lead and a rhythm guitar, end up in the
  same stem.

## Speed and hardware

| Machine | Runs on | Time for a 4 minute song (estimate) |
| --- | --- | --- |
| PC with a recent NVIDIA GPU (e.g. RTX 4080) | CUDA | 10 to 30 seconds |
| Mac with Apple Silicon (M1 and later) | Metal (MPS) | about a minute |
| Intel Mac, or a PC without NVIDIA GPU | CPU | 2 to 6 minutes |

Measured: a 4-core cloud server (CPU only) separates one minute of music in about
20 seconds. The other figures are estimates: please report yours in an issue!

The **Run on** menu (or `--device`) lets you force a device. On Intel Macs with an
AMD GPU, the Metal option is offered but experimental; the CPU is the default there.
The "4 stems, high quality" model is about 4 times slower than the others.

## Troubleshooting

- **"Cannot read … This format needs ffmpeg"**: install ffmpeg (`brew install ffmpeg`
  on macOS, `winget install --id Gyan.FFmpeg` on Windows), or convert the file to WAV/FLAC/MP3.
- **My NVIDIA GPU is not used** (`uv run stem-separator --list-devices` shows no
  CUDA device): the PyTorch build installed on Windows uses CUDA 13.2, which needs an
  up-to-date NVIDIA driver. Update it (NVIDIA App or nvidia.com), then try again.
- **The first separation fails with a network error**: the model is downloaded on
  first use, so the first run needs internet access.
- **macOS refuses to start the interface**: the Qt version used needs macOS 14
  (Sonoma) or later.

## Contributing

Ideas, bug reports and pull requests are welcome. Start with
[CONTRIBUTING.md](CONTRIBUTING.md); the design is explained in
[docs/architecture.md](docs/architecture.md) and planned work in
[docs/roadmap.md](docs/roadmap.md).

## License and credits

Stem Separator is released under the [MIT license](LICENSE).

It stands on the shoulders of [Demucs](https://github.com/adefossez/demucs) by
Alexandre Défossez et al. (Meta AI research, MIT license), [PyTorch](https://pytorch.org),
[Qt for Python](https://doc.qt.io/qtforpython-6/) and
[libsndfile](https://libsndfile.github.io/libsndfile/). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Only separate music you have the right to use.
