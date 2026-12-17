"""Writing stems to disk in a layout that drops straight into Ableton Live.

Default layout, one folder per song::

    <output_dir>/<song name>/Vocals.wav
                            /Drums.wav
                            /...
                            /Backing (no Piano).wav   (optional)

Every file starts at the same instant, has the same length and sample rate as the
source, so dragging the whole folder into the Arrangement view lines the tracks up.
Ableton names each track after its file, hence the short stem names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from stem_separator.audio import BitDepth, save_wav
from stem_separator.models import ordered_stems, stem_label

_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_WINDOWS_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{device}{i}" for device in ("COM", "LPT") for i in range(1, 10)
}


@dataclass
class ExportOptions:
    """Where and how to write the stems.

    Args:
        output_dir: parent folder of the exported files.
        stems: stems to write; ``None`` writes all of them.
        without: if not empty, also write a backing track made of every stem except
            these (e.g. ``["piano"]`` to play the piano part yourself).
        bit_depth: sample format of the WAV files.
        folder_per_song: put each song in its own sub-folder (recommended). When
            False, files are named ``<song> - <Stem>.wav`` directly in ``output_dir``.
    """

    output_dir: Path
    stems: list[str] | None = None
    without: list[str] = field(default_factory=list)
    bit_depth: BitDepth = BitDepth.PCM24
    folder_per_song: bool = True

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir).expanduser()
        self.bit_depth = BitDepth(self.bit_depth)


@dataclass
class ExportResult:
    folder: Path
    files: list[Path]
    #: Number of clipped samples per written file, only for files that clipped.
    clipped: dict[Path, int] = field(default_factory=dict)


def safe_filename(name: str, fallback: str = "untitled") -> str:
    """Make ``name`` usable as a file or folder name on Windows, macOS and Linux."""
    cleaned = _FORBIDDEN.sub("_", name).strip().rstrip(". ")
    if not cleaned:
        return fallback
    if cleaned.split(".")[0].upper() in _RESERVED_WINDOWS_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:150]


def song_name(path: str | Path) -> str:
    return safe_filename(Path(path).stem)


def backing_track_label(without: list[str]) -> str:
    removed = ", ".join(stem_label(name) for name in ordered_stems(without))
    return f"Backing (no {removed})"


def _check_names(names: list[str], available: list[str], what: str) -> None:
    unknown = [n for n in names if n not in available]
    if unknown:
        raise ValueError(
            f"Unknown {what} {', '.join(unknown)}; this model provides {', '.join(available)}."
        )


def export_stems(
    stems: dict[str, np.ndarray],
    sample_rate: int,
    song: str,
    options: ExportOptions,
) -> ExportResult:
    """Write the selected stems (and the optional backing track) as WAV files."""
    available = list(stems)
    selected = available if options.stems is None else list(options.stems)
    _check_names(selected, available, "stem")
    _check_names(options.without, available, "stem")
    if not selected and not options.without:
        raise ValueError("Nothing to export: select at least one stem or a backing track.")

    song = safe_filename(song)
    if options.folder_per_song:
        folder = options.output_dir / song

        def target(label: str) -> Path:
            return folder / f"{label}.wav"
    else:
        folder = options.output_dir

        def target(label: str) -> Path:
            return folder / f"{song} - {label}.wav"

    files: list[Path] = []
    clipped: dict[Path, int] = {}

    def write(label: str, samples: np.ndarray) -> None:
        path = target(label)
        count = save_wav(path, samples, sample_rate, options.bit_depth)
        files.append(path)
        if count:
            clipped[path] = count

    for name in ordered_stems(selected):
        write(stem_label(name), stems[name])
    if options.without:
        kept = [name for name in available if name not in options.without]
        if not kept:
            raise ValueError("The backing track cannot leave out every stem.")
        backing = np.sum([stems[name] for name in kept], axis=0)
        write(backing_track_label(options.without), backing)
    return ExportResult(folder=folder, files=files, clipped=clipped)
