"""High level entry point shared by the command line and the desktop interface."""

from __future__ import annotations

import typing as tp
from pathlib import Path

from stem_separator.audio import load_audio
from stem_separator.export import ExportOptions, ExportResult, export_stems, song_name
from stem_separator.separator import CancelCheck, Separator

#: Called with the overall progress of a song (0..1) and a short status message.
StageCallback = tp.Callable[[float, str], None]

# Share of the progress bar given to each stage.
_LOAD_END = 0.03
_SEPARATE_END = 0.95


def separate_file(
    path: str | Path,
    separator: Separator,
    options: ExportOptions,
    progress: StageCallback | None = None,
    should_cancel: CancelCheck | None = None,
) -> ExportResult:
    """Read ``path``, separate it and write its stems as described by ``options``."""
    path = Path(path)

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    report(0.0, f"Reading {path.name}")
    audio = load_audio(path)

    if not separator.is_loaded:
        report(_LOAD_END, "Loading the model (downloaded on first use)…")
        separator.load()

    def on_separation_progress(fraction: float) -> None:
        report(_LOAD_END + fraction * (_SEPARATE_END - _LOAD_END), "Separating…")

    report(_LOAD_END, "Separating…")
    stems = separator.separate(audio, progress=on_separation_progress, should_cancel=should_cancel)

    report(_SEPARATE_END, "Writing the stems…")
    result = export_stems(stems, audio.sample_rate, song_name(path), options)
    report(1.0, "Done")
    return result
