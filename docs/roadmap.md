# Roadmap

What exists, and what could come next. Items marked **good first issue** are small
and self-contained: a good way to start contributing.

## 0.1 (current)

- [x] 6-stem separation (Hybrid Transformer Demucs `htdemucs_6s`), plus 4-stem models
- [x] WAV export 16 / 24 / 32-bit float, aligned with the source, one folder per song
- [x] Backing track "without" any set of instruments
- [x] Desktop window: drag songs in, drag stems out, progress, cancel, batch
- [x] Command line
- [x] Windows (CUDA), macOS Apple Silicon (MPS), macOS Intel (CPU), Linux
- [x] Tests and CI on all four platforms

## Next

- [ ] **FLAC export** (lossless, about half the size of WAV). **good first issue**
- [ ] **Generate an Ableton Live Set (`.als`)** with one track per stem, aligned and with
      Warp off, so the song opens ready to play.
- [ ] **Listen before exporting**: preview each stem (and solo/mute) inside the window.
- [ ] **One-click installers** (macOS `.app`, Windows `.exe`) so musicians don't need a
      terminal.
- [ ] **Remember the last results** and offer to open them again after a restart.
      **good first issue**
- [ ] **Show the estimated remaining time** in the progress bar. **good first issue**
- [ ] **Translations** of the interface, starting with French. **good first issue**

## Later / ideas

- More models, e.g. Band-Split / Mel-Band RoFormer models for cleaner vocals, or
  dedicated models for single instruments (if their licenses allow redistribution).
- "Two stems" mode: one instrument and everything else, with a model specialised for it.
- An ONNX Runtime backend and a native front-end (Rust?) for a smaller, Python-free
  app, once Intel Macs no longer matter. See the decision record in
  [architecture.md](architecture.md).
- A VST/AU plugin.

Have an idea? Open an issue with the "Feature request" template.
