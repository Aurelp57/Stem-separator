"""The separation engine: runs a Demucs model over a whole song."""

from __future__ import annotations

import logging
import math
import typing as tp
from pathlib import Path

import numpy as np

from stem_separator.audio import Audio, resample, to_channels
from stem_separator.models import DEFAULT_MODEL, load_model, model_info

if tp.TYPE_CHECKING:
    import torch
    from torch import nn

logger = logging.getLogger(__name__)

#: Called with a fraction between 0 and 1.
ProgressCallback = tp.Callable[[float], None]
#: Polled regularly; returning True stops the separation with :class:`Cancelled`.
CancelCheck = tp.Callable[[], bool]


class Cancelled(Exception):
    """Raised when a separation is stopped by the user."""


class Separator:
    """Loads a model once and separates any number of songs with it.

    Args:
        model: name of a pretrained model, see :data:`stem_separator.models.MODELS`.
        device: ``auto``, ``cuda``, ``mps`` or ``cpu``.
        shifts: number of time-shifted passes averaged together. 1 is the Demucs
            default; higher values are slightly cleaner but proportionally slower.
        overlap: overlap between the ~8 second windows the song is cut into.
        model_repo: optional local folder with the model files (offline use).
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str = "auto",
        shifts: int = 1,
        overlap: float = 0.25,
        model_repo: str | Path | None = None,
    ) -> None:
        model_info(model)  # validate the name early
        if shifts < 0:
            raise ValueError("shifts must be >= 0")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        self.model_name = model
        self.requested_device = device
        self.shifts = shifts
        self.overlap = overlap
        self.model_repo = Path(model_repo) if model_repo else None
        self._model: nn.Module | None = None
        self._device: torch.device | None = None

    # -- model -------------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load (and download on first use) the model. Called automatically when needed."""
        if self._model is not None:
            return
        from stem_separator.devices import resolve_device

        self._device = resolve_device(self.requested_device)
        logger.info("Loading model %s", self.model_name)
        self._model = load_model(self.model_name, repo=self.model_repo)

    @property
    def model(self) -> nn.Module:
        self.load()
        assert self._model is not None
        return self._model

    @property
    def device(self) -> torch.device:
        self.load()
        assert self._device is not None
        return self._device

    @property
    def sources(self) -> list[str]:
        """Stem names, in the order the model outputs them."""
        return list(self.model.sources)

    @property
    def samplerate(self) -> int:
        return int(self.model.samplerate)

    @property
    def audio_channels(self) -> int:
        return int(self.model.audio_channels)

    # -- separation --------------------------------------------------------------------------

    def separate(
        self,
        audio: Audio,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> dict[str, np.ndarray]:
        """Separate ``audio`` into stems.

        Returns a dict ``{stem name: samples}``. Every stem has the sample rate and
        exact number of frames of the input, with the model's channel count (stereo),
        so the files line up sample for sample in a DAW.
        """
        import torch

        model = self.model
        model_rate = self.samplerate
        mix = to_channels(audio.samples, self.audio_channels)
        mix = resample(mix, audio.sample_rate, model_rate, full=True)
        wav = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))

        # Same normalisation as `demucs.api.Separator.separate_tensor`.
        ref = wav.mean(0)
        mean = ref.mean()
        std = ref.std() + 1e-8
        normalized = ((wav - mean) / std)[None]

        tracker = _ProgressTracker(
            model, length=wav.shape[-1], shifts=self.shifts, overlap=self.overlap,
            progress=progress, should_cancel=should_cancel,
        )  # fmt: skip
        try:
            out = self._apply(normalized, self.device, tracker)
        except Cancelled:
            raise
        except RuntimeError as error:
            if self.device.type == "cpu":
                raise
            logger.warning(
                "Separation on %s failed (%s); running it again on the CPU.", self.device, error
            )
            self._device = torch.device("cpu")
            tracker.reset()
            out = self._apply(normalized, self._device, tracker)

        out = out[0] * std + mean
        stems = {}
        for name, samples in zip(model.sources, out.numpy(), strict=True):
            stems[name] = resample(samples, model_rate, audio.sample_rate, length=audio.frames)
        if progress:
            progress(1.0)
        return stems

    def _apply(self, mix: torch.Tensor, device: torch.device, tracker: _ProgressTracker):
        import torch
        from demucs.apply import apply_model

        tracker.check_cancel()
        with torch.inference_mode():
            out = apply_model(
                self.model, mix, shifts=self.shifts, split=True, overlap=self.overlap,
                device=device, callback=tracker,
            )  # fmt: skip
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out


class _ProgressTracker:
    """Turns Demucs' per-window callbacks into a 0..1 progress value and handles cancel."""

    def __init__(self, model, length, shifts, overlap, progress, should_cancel):
        self.progress = progress
        self.should_cancel = should_cancel
        submodels = getattr(model, "models", [model])
        total = 0
        for sub in submodels:
            segment_length = int(sub.samplerate * float(sub.segment))
            stride = max(1, int((1 - overlap) * segment_length))
            # Shifting pads the song by up to half a second.
            padded = length + (int(0.5 * sub.samplerate) if shifts else 0)
            total += max(1, shifts) * math.ceil(padded / stride)
        self.total = max(1, total)
        self.done = 0

    def reset(self) -> None:
        self.done = 0

    def check_cancel(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise Cancelled()

    def __call__(self, info: dict) -> None:
        self.check_cancel()
        if info.get("state") == "end":
            self.done += 1
            if self.progress is not None:
                self.progress(min(0.99, self.done / self.total))
