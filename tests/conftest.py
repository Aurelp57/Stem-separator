"""Shared test fixtures.

Most tests use a tiny, randomly initialised Hybrid Transformer Demucs model with
the same interface as the real one: they check the plumbing (lengths, sample
rates, files, progress, cancellation) in a fraction of a second and without
downloading the pretrained weights.
"""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pytest
import soundfile as sf

SIX_STEMS = ["drums", "bass", "other", "vocals", "guitar", "piano"]


def make_tiny_model(sources=SIX_STEMS, seed: int = 0):
    import torch
    from demucs.apply import BagOfModels
    from demucs.htdemucs import HTDemucs

    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HTDemucs(
            sources=list(sources), channels=8, depth=2, nfft=512, t_layers=1, t_heads=2,
            dconv_comp=4, dconv_mode=3, bottom_channels=0, segment=Fraction(1, 2),
            samplerate=44100,
        )  # fmt: skip
    bag = BagOfModels([model])
    bag.eval()
    return bag


@pytest.fixture
def tiny_model(monkeypatch):
    """Make every :class:`Separator` use the tiny model instead of downloading one."""
    model = make_tiny_model()
    loads = []

    def fake_load_model(name, repo=None):
        loads.append(name)
        return model

    monkeypatch.setattr("stem_separator.separator.load_model", fake_load_model)
    model.loads = loads
    return model


def write_test_song(path, seconds=1.5, sample_rate=44100, channels=2, subtype="PCM_16"):
    """A short deterministic signal: a few sine waves and some noise."""
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tones = 0.2 * np.sin(2 * np.pi * 110 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    signal = tones[:, None] + 0.02 * rng.standard_normal((t.size, channels))
    sf.write(str(path), signal.astype(np.float32), sample_rate, subtype=subtype)
    return path


@pytest.fixture
def song(tmp_path):
    return write_test_song(tmp_path / "My Song.wav")
