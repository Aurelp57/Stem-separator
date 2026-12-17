"""Reading, converting and writing audio.

Audio is handled as ``float32`` NumPy arrays shaped ``(channels, frames)``.
Files are read with libsndfile (WAV, AIFF, FLAC, OGG/Vorbis/Opus, MP3); other
formats such as M4A/AAC are decoded with ``ffmpeg`` when it is installed.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import soundfile as sf

#: Extensions offered by the file dialogs. Anything ffmpeg can decode also works.
AUDIO_EXTENSIONS = (
    ".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".mp4", ".wma",
)  # fmt: skip


class AudioLoadError(RuntimeError):
    """The file could not be decoded."""


@dataclass
class Audio:
    samples: np.ndarray  # float32, shape (channels, frames)
    sample_rate: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate


class BitDepth(str, Enum):
    """Sample formats for the WAV files written. All of them open in Ableton Live."""

    PCM16 = "16"
    PCM24 = "24"
    FLOAT32 = "32f"

    @property
    def label(self) -> str:
        return {
            BitDepth.PCM16: "WAV 16-bit",
            BitDepth.PCM24: "WAV 24-bit",
            BitDepth.FLOAT32: "WAV 32-bit float (never clips)",
        }[self]

    @property
    def subtype(self) -> str:
        return {BitDepth.PCM16: "PCM_16", BitDepth.PCM24: "PCM_24", BitDepth.FLOAT32: "FLOAT"}[self]


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def load_audio(path: str | Path) -> Audio:
    """Read an audio file into float32 samples, keeping its sample rate and channels."""
    path = Path(path)
    if not path.is_file():
        raise AudioLoadError(f"File not found: {path}")
    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError) as error:
        ffmpeg = ffmpeg_path()
        if ffmpeg is None:
            raise AudioLoadError(
                f"Cannot read {path.name} ({error}). This format needs ffmpeg: install it "
                "(https://ffmpeg.org) or convert the file to WAV, AIFF, FLAC or MP3."
            ) from error
        data, sample_rate = _read_with_ffmpeg(ffmpeg, path)
    if data.shape[0] == 0:
        raise AudioLoadError(f"{path.name} contains no audio.")
    samples = np.ascontiguousarray(data.T, dtype=np.float32)
    return Audio(samples=samples, sample_rate=int(sample_rate))


def _read_with_ffmpeg(ffmpeg: str, path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="stem-separator-") as tmp:
        decoded = Path(tmp) / "decoded.wav"
        command = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(decoded),
        ]  # fmt: skip
        process = subprocess.run(command, capture_output=True, text=True, check=False)
        if process.returncode != 0 or not decoded.exists():
            message = process.stderr.strip() or "unknown error"
            raise AudioLoadError(f"ffmpeg could not decode {path.name}: {message}")
        data, sample_rate = sf.read(str(decoded), dtype="float32", always_2d=True)
    return data, sample_rate


def to_channels(samples: np.ndarray, channels: int) -> np.ndarray:
    """Adapt the channel count the way Demucs does.

    Mono is duplicated to every channel; extra channels are dropped.
    """
    current = samples.shape[0]
    if current == channels:
        return samples
    if channels == 1:
        return samples.mean(axis=0, keepdims=True)
    if current == 1:
        return np.repeat(samples, channels, axis=0)
    if current > channels:
        return samples[:channels]
    raise ValueError(f"Cannot convert {current} channels to {channels}.")


def resample(
    samples: np.ndarray,
    from_rate: int,
    to_rate: int,
    length: int | None = None,
    full: bool = False,
) -> np.ndarray:
    """High quality (windowed sinc) resampling.

    Returns exactly ``length`` frames if given. ``full=True`` keeps the longest
    possible output, so that resampling back with ``length`` set to the original
    frame count is always possible.
    """
    if from_rate == to_rate and (length is None or length == samples.shape[-1]):
        return samples
    import julius
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
    out = julius.resample_frac(tensor, from_rate, to_rate, output_length=length, full=full)
    return out.numpy()


def save_wav(path: str | Path, samples: np.ndarray, sample_rate: int, bit_depth: BitDepth) -> int:
    """Write a WAV file and return how many samples had to be clipped.

    Integer formats cannot store values outside [-1, 1]: those samples are clipped
    (never rescaled, so that every stem keeps the level it has in the mix).
    32-bit float files keep everything.
    """
    samples = np.asarray(samples, dtype=np.float32)
    clipped = 0
    data: np.ndarray = samples
    if bit_depth is not BitDepth.FLOAT32:
        clipped = int(np.count_nonzero(np.abs(samples) > 1.0))
        # Convert to integers ourselves so that full scale values cannot wrap around.
        if bit_depth is BitDepth.PCM16:
            data = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        else:
            # 24-bit samples go in the upper bytes of int32 values for libsndfile.
            data = np.round(np.clip(samples, -1.0, 1.0) * 8388607.0).astype(np.int32) << 8
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.T, sample_rate, subtype=bit_depth.subtype, format="WAV")
    return clipped
