import numpy as np
import pytest
import soundfile as sf
import torch

from stem_separator.audio import Audio, load_audio
from stem_separator.export import ExportOptions
from stem_separator.pipeline import separate_file
from stem_separator.separator import Cancelled, Separator
from tests.conftest import SIX_STEMS, write_test_song


def test_separate_keeps_length_and_rate(tiny_model, tmp_path):
    path = write_test_song(tmp_path / "s.wav", seconds=1.3, sample_rate=48000, channels=1)
    audio = load_audio(path)
    separator = Separator(device="cpu", shifts=0)
    stems = separator.separate(audio)
    assert list(stems) == SIX_STEMS
    for samples in stems.values():
        assert samples.shape == (2, audio.frames)
        assert samples.dtype == np.float32
        assert np.isfinite(samples).all()


def test_matches_demucs_reference(tiny_model):
    """Our wrapper must give exactly what Demucs' own API computes."""
    from demucs.apply import apply_model

    rng = np.random.default_rng(3)
    samples = (rng.standard_normal((2, 30000)) * 0.1).astype(np.float32)
    stems = Separator(device="cpu", shifts=0).separate(Audio(samples, 44100))

    wav = torch.from_numpy(samples)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    expected = apply_model(tiny_model, ((wav - mean) / std)[None], shifts=0)[0] * std + mean
    for name, reference in zip(tiny_model.sources, expected.numpy(), strict=True):
        np.testing.assert_allclose(stems[name], reference, atol=1e-5)


def test_progress_is_monotonic_and_completes(tiny_model):
    values = []
    audio = Audio(np.zeros((2, 60000), dtype=np.float32), 44100)
    Separator(device="cpu").separate(audio, progress=values.append)
    assert values == sorted(values)
    assert values[-1] == 1.0
    assert len(values) > 3


def test_cancel_stops_separation(tiny_model):
    calls = []

    def should_cancel():
        calls.append(1)
        return len(calls) > 2

    audio = Audio(np.zeros((2, 60000), dtype=np.float32), 44100)
    with pytest.raises(Cancelled):
        Separator(device="cpu").separate(audio, should_cancel=should_cancel)


def test_gpu_failure_falls_back_to_cpu(tiny_model, monkeypatch):
    separator = Separator(device="cpu", shifts=0)
    separator.load()
    separator._device = torch.device("meta")  # any non-CPU device that cannot run the model
    original = Separator._apply

    def flaky_apply(self, mix, device, tracker):
        if device.type != "cpu":
            raise RuntimeError("CUDA out of memory")
        return original(self, mix, device, tracker)

    monkeypatch.setattr(Separator, "_apply", flaky_apply)
    stems = separator.separate(Audio(np.zeros((2, 5000), dtype=np.float32), 44100))
    assert separator.device.type == "cpu"
    assert len(stems) == 6


def test_model_is_loaded_once(tiny_model, song, tmp_path):
    separator = Separator(device="cpu", shifts=0)
    options = ExportOptions(output_dir=tmp_path / "out")
    separate_file(song, separator, options)
    separate_file(song, separator, options)
    assert tiny_model.loads == ["htdemucs_6s"]


def test_separate_file_writes_aligned_stems(tiny_model, song, tmp_path):
    stages = []
    options = ExportOptions(output_dir=tmp_path / "out", without=["piano"])
    result = separate_file(
        song, Separator(device="cpu"), options, progress=lambda f, m: stages.append((f, m))
    )
    assert result.folder == tmp_path / "out" / "My Song"
    assert len(result.files) == 7
    source = sf.info(str(song))
    for path in result.files:
        info = sf.info(str(path))
        assert info.frames == source.frames
        assert info.samplerate == source.samplerate
    fractions = [fraction for fraction, _ in stages]
    assert fractions == sorted(fractions)
    assert stages[-1] == (1.0, "Done")


def test_invalid_settings():
    with pytest.raises(ValueError, match="Unknown model"):
        Separator(model="nope")
    with pytest.raises(ValueError):
        Separator(shifts=-1)
    with pytest.raises(ValueError):
        Separator(overlap=1.0)
