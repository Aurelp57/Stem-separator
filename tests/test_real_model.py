"""Checks with the real pretrained model. Skipped by default: run ``pytest -m real_model``.

The first run downloads the model (55 MB) and needs internet access.
"""

import numpy as np
import pytest
import soundfile as sf
import torch

from stem_separator.audio import Audio
from stem_separator.export import ExportOptions
from stem_separator.pipeline import separate_file
from stem_separator.separator import Separator
from tests.conftest import write_test_song

pytestmark = pytest.mark.real_model


@pytest.fixture(scope="module")
def separator():
    separator = Separator(model="htdemucs_6s", device="auto", shifts=0)
    separator.load()
    return separator


def synthetic_mix(seconds=12.0, rate=44100):
    """Bass line, a few piano-like chords and noisy hi-hats."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * rate)) / rate
    bass = 0.3 * np.sin(2 * np.pi * 55 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    keys = 0.08 * chord * np.exp(-3 * (t % 1.0))
    hats = 0.2 * rng.standard_normal(t.size) * np.exp(-60 * (t % 0.25))
    mix = bass + keys + hats
    return np.stack([mix, mix]).astype(np.float32)


def test_six_stems_add_up_to_the_mix(separator):
    mix = synthetic_mix()
    stems = separator.separate(Audio(mix, 44100))
    assert sorted(stems) == sorted(["drums", "bass", "other", "vocals", "guitar", "piano"])
    total = np.sum(list(stems.values()), axis=0)
    error = total - mix
    snr = 10 * np.log10(np.sum(mix**2) / np.sum(error**2))
    assert snr > 10, f"stems should roughly sum to the mix (SNR {snr:.1f} dB)"
    # The low sine wave should mostly end up in the bass stem.
    energy = {name: float(np.sum(samples**2)) for name, samples in stems.items()}
    assert max(energy, key=energy.get) in {"bass", "drums"}


def test_same_output_as_demucs_api(separator):
    api = pytest.importorskip("demucs.api", exc_type=ImportError)
    mix = synthetic_mix(seconds=9.0)
    ours = separator.separate(Audio(mix, 44100))
    reference = api.Separator(model="htdemucs_6s", device=str(separator.device), shifts=0)
    _, theirs = reference.separate_tensor(torch.from_numpy(mix), 44100)
    for name, samples in theirs.items():
        np.testing.assert_allclose(ours[name], samples.numpy(), atol=1e-4)


def test_full_pipeline_48k_file(separator, tmp_path):
    song = write_test_song(tmp_path / "Song 48k.flac", seconds=10, sample_rate=48000)
    result = separate_file(song, separator, ExportOptions(tmp_path / "out", without=["piano"]))
    assert len(result.files) == 7
    for path in result.files:
        info = sf.info(str(path))
        assert info.samplerate == 48000
        assert info.frames == 480000
