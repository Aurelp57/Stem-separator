# Architecture

This document explains how Stem Separator is built and why. Read it before a large
contribution; small fixes don't need it.

## Goals

1. Turn a song into stems a musician can use right away in Ableton Live (or any DAW):
   mute an instrument and play it, or loop a part to learn it.
2. Run locally on the machines musicians actually own: Windows PCs with or without an
   NVIDIA GPU, Apple Silicon Macs **and Intel Macs**, Linux.
3. Be simple to use (a small window) and to automate (a command line).
4. Be easy to contribute to.

Non-goals for now: playing, time-stretching or transcribing audio inside the app
(the DAW does that well), training models, a web service.

## Overview

```mermaid
flowchart LR
    subgraph Interfaces
        GUI["gui/ (Qt window)"]
        CLI["cli.py"]
    end
    GUI --> W["gui/worker.py<br/>background thread"]
    W --> P
    CLI --> P["pipeline.py<br/>separate_file()"]
    P --> A["audio.py<br/>read / resample / write"]
    P --> S["separator.py<br/>Separator"]
    P --> E["export.py<br/>file layout, backing track"]
    S --> M["models.py<br/>catalogue, loading"]
    S --> D["devices.py<br/>CUDA / MPS / CPU"]
    M --> DM[("Demucs<br/>pretrained models")]
    S --> T[("PyTorch")]
```

| Module | Role |
| --- | --- |
| `audio.py` | Reads files with libsndfile (ffmpeg as a fallback), converts channels, resamples (sinc, via `julius`), writes WAV files with explicit clipping. |
| `models.py` | Catalogue of the supported models (name, stems, description) usable without loading anything; loads a model through Demucs. |
| `devices.py` | Lists devices and resolves `auto` to CUDA, then Apple Silicon MPS, then CPU. |
| `separator.py` | `Separator`: loads a model once, separates `Audio` into a dict of stems, reports progress, supports cancel, falls back to the CPU if the GPU fails. |
| `export.py` | Chooses file names and folders, writes the stems and the optional backing track. |
| `pipeline.py` | `separate_file()`: read → separate → write, with a single progress callback. Shared by both interfaces. |
| `cli.py` | `stem-separator` command. |
| `gui/` | `stem-separator-gui`: the Qt window (`app.py`), a worker running jobs in a `QThread` (`worker.py`), the drop zone and draggable result list (`widgets.py`). |

Heavy libraries (PyTorch, Demucs) are imported lazily, so the window and `--help`
appear instantly.

## What happens to a song

1. **Read** the file as float32 `(channels, frames)` at its own sample rate.
2. **Adapt** it to the model: mono is duplicated to stereo, extra channels are dropped,
   and it is resampled to 44.1 kHz if needed.
3. **Normalise** it (mean and standard deviation of the mono mix), exactly like
   `demucs.api.Separator`.
4. **Separate** with `demucs.apply.apply_model`: the song is cut in ~8 second windows
   overlapping by 25 %, each window goes through the network (on the GPU if available),
   and the outputs are cross-faded back together. With `shifts > 0` the whole process
   runs on randomly shifted copies that are averaged.
5. **Undo** the normalisation, then resample each stem back to the **original sample
   rate and exact frame count**: stems line up sample for sample with the source.
6. **Write** the WAV files. No gain change is applied, so the stems keep the levels
   they have in the mix (their sum is very close to the original, about 30 dB SNR);
   in 16/24-bit, samples beyond full scale are clipped and reported.

## Key decisions

### Python + PyTorch rather than Rust + ONNX Runtime

A native Rust application running an ONNX export of the model was considered: one
small executable, no Python. It was rejected for now because:

- **ONNX Runtime no longer ships builds for Intel Macs** (neither on PyPI nor in the
  prebuilt binaries used by the Rust `ort` crate), and Intel Macs are a target.
  PyTorch 2.2 still runs there.
- The heavy work happens inside PyTorch/ONNX Runtime kernels either way: Rust would
  not make the separation faster.
- Exporting Hybrid Transformer Demucs to ONNX needs the STFT moved out of the graph
  and the pre/post-processing re-implemented, which is a source of subtle bugs.
  Using Demucs directly gives the reference output.
- Most people who know source separation write Python.

The core is UI-agnostic, so a Rust (or other) front-end, or an ONNX backend, can be
added later without touching the separation logic.

### Demucs as a dependency, not a copy

We depend on the `demucs` package (≥ 4.1, maintained by its original author) and only
use its stable building blocks: `demucs.pretrained.get_model` and
`demucs.apply.apply_model`. We don't import `demucs.api` because it pulls `sphn`,
which has no Intel Mac build; `pyproject.toml` tells uv to skip `sphn` there.

### uv for installation

PyTorch must be installed differently per platform: CUDA build from the PyTorch index
on Windows, PyTorch 2.2 + NumPy 1.x on Intel Macs, regular wheels elsewhere. Platform
markers and `[tool.uv.sources]` in `pyproject.toml` encode this once; `uv.lock` pins
every version for reproducible installs; `uv sync` downloads the right Python too.

### Qt (PySide6) for the window

Native look on macOS and Windows, real drag and drop in both directions (dropping
songs in, dragging stems into Ableton), threads, settings storage. Tkinter can't drag
files out; web UIs can't either.

### Output layout tailored for DAWs

One folder per song, one file per stem named after the instrument (Ableton names the
track after the file), same length/rate as the source, no normalisation or rescaling. 24-bit WAV by
default; 32-bit float available when no clipping is acceptable.

## Supported platforms

| Platform | Python | PyTorch | Device |
| --- | --- | --- | --- |
| Windows x64 | 3.12 | latest, CUDA 13.2 build | NVIDIA GPU (CUDA) or CPU |
| macOS Apple Silicon | 3.12 | latest | Metal (MPS) or CPU |
| macOS Intel | 3.12 | 2.2.x (last release for Intel Macs), NumPy < 2 | CPU (Metal experimental) |
| Linux x64 | 3.12 | latest (PyPI build includes CUDA) | NVIDIA GPU or CPU |

Python is pinned to 3.12 (`.python-version`) because it is the newest version PyTorch
2.2 supports. The desktop app needs macOS 14 or later (Qt 6.12 requirement).

## Testing

- `tests/` run with `uv run pytest`. They use a **tiny randomly initialised Hybrid
  Transformer Demucs** with the real interface: fast (seconds), no download, and they
  check what our code is responsible for (lengths, rates, files, progress, cancel,
  device fallback, CLI and GUI behaviour). One test checks that our wrapper returns
  exactly what Demucs computes.
- Tests marked `real_model` download the real model and run it on a short signal:
  `uv run pytest -m real_model`.
- The GUI tests run with Qt's `offscreen` platform, so they work in CI.
- CI runs lint and tests on Linux, Windows, macOS Apple Silicon and macOS Intel.

## Extension points

- **Another model** (e.g. a RoFormer model): add a `ModelInfo` to `models.MODELS` and,
  if it isn't a Demucs model, a loader plus a separation backend behind the same
  `Separator.separate(audio) -> dict[str, np.ndarray]` contract.
- **Another output format** (FLAC, MP3): `audio.save_*` plus an option in
  `ExportOptions`, the CLI and the window.
- **Another interface**: build on `pipeline.separate_file` or `Separator`.
