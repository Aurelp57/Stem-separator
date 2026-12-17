import numpy as np
import pytest
import soundfile as sf

from stem_separator.audio import (
    AudioLoadError,
    BitDepth,
    load_audio,
    resample,
    save_wav,
    to_channels,
)
from tests.conftest import write_test_song


def test_load_keeps_rate_channels_and_length(tmp_path):
    path = write_test_song(tmp_path / "a.wav", seconds=0.5, sample_rate=48000, channels=1)
    audio = load_audio(path)
    assert audio.sample_rate == 48000
    assert audio.channels == 1
    assert audio.frames == 24000
    assert audio.samples.dtype == np.float32
    assert audio.duration == pytest.approx(0.5)


def test_load_missing_file(tmp_path):
    with pytest.raises(AudioLoadError, match="not found"):
        load_audio(tmp_path / "nope.wav")


def test_load_unsupported_without_ffmpeg(tmp_path, monkeypatch):
    bogus = tmp_path / "song.m4a"
    bogus.write_bytes(b"not really audio")
    monkeypatch.setattr("stem_separator.audio.ffmpeg_path", lambda: None)
    with pytest.raises(AudioLoadError, match="ffmpeg"):
        load_audio(bogus)


def test_to_channels():
    mono = np.ones((1, 10), dtype=np.float32)
    assert to_channels(mono, 2).shape == (2, 10)
    surround = np.zeros((6, 10), dtype=np.float32)
    assert to_channels(surround, 2).shape == (2, 10)
    stereo = np.stack([np.zeros(10), np.ones(10)]).astype(np.float32)
    assert to_channels(stereo, 1)[0, 0] == pytest.approx(0.5)


def test_resample_round_trip_keeps_exact_length():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((2, 48001)).astype(np.float32) * 0.1
    down = resample(signal, 48000, 44100, full=True)
    back = resample(down, 44100, 48000, length=signal.shape[1])
    assert back.shape == signal.shape


def test_resample_same_rate_is_identity():
    signal = np.zeros((2, 100), dtype=np.float32)
    assert resample(signal, 44100, 44100) is signal


@pytest.mark.parametrize(
    ("bit_depth", "subtype"),
    [(BitDepth.PCM16, "PCM_16"), (BitDepth.PCM24, "PCM_24"), (BitDepth.FLOAT32, "FLOAT")],
)
def test_save_wav_formats(tmp_path, bit_depth, subtype):
    samples = np.array([[0.0, 0.5, -0.5, 0.25], [0.1, -0.1, 0.2, -0.2]], dtype=np.float32)
    path = tmp_path / "out.wav"
    assert save_wav(path, samples, 44100, bit_depth) == 0
    info = sf.info(str(path))
    assert info.format == "WAV"
    assert info.subtype == subtype
    assert info.channels == 2
    assert info.samplerate == 44100
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    tolerance = {BitDepth.PCM16: 1e-4, BitDepth.PCM24: 1e-6, BitDepth.FLOAT32: 0}[bit_depth]
    np.testing.assert_allclose(data.T, samples, atol=tolerance)


def test_save_wav_clips_instead_of_wrapping(tmp_path):
    samples = np.array([[1.5, -1.5, 1.0, -1.0, 0.0]], dtype=np.float32)
    path = tmp_path / "loud.wav"
    assert save_wav(path, samples, 44100, BitDepth.PCM24) == 2
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    assert data[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert data[1, 0] == pytest.approx(-1.0, abs=1e-6)
    assert data[2, 0] > 0.99  # full scale stays positive


def test_save_wav_float_keeps_peaks(tmp_path):
    samples = np.array([[1.5, -2.0]], dtype=np.float32)
    path = tmp_path / "float.wav"
    assert save_wav(path, samples, 44100, BitDepth.FLOAT32) == 0
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    np.testing.assert_array_equal(data.T, samples)


def test_resample_round_trip_keeps_timing():
    """Stems must stay aligned with the original file: no delay from resampling."""
    signal = np.zeros((1, 48000), dtype=np.float32)
    signal[0, 24000] = 1.0
    down = resample(signal, 48000, 44100, full=True)
    back = resample(down, 44100, 48000, length=48000)
    assert int(np.argmax(back[0])) == 24000
