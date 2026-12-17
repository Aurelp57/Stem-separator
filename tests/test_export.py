import numpy as np
import pytest
import soundfile as sf

from stem_separator.audio import BitDepth
from stem_separator.export import (
    ExportOptions,
    backing_track_label,
    export_stems,
    safe_filename,
    song_name,
)


def fake_stems(frames=1000):
    rng = np.random.default_rng(0)
    names = ["drums", "bass", "other", "vocals", "guitar", "piano"]
    return {name: (rng.standard_normal((2, frames)) * 0.05).astype(np.float32) for name in names}


def test_safe_filename():
    assert safe_filename('AC/DC: "Back" <in> Black?') == "AC_DC_ _Back_ _in_ Black_"
    assert safe_filename("  dots...  ") == "dots"
    assert safe_filename("CON") == "_CON"
    assert safe_filename("") == "untitled"
    assert song_name("/music/My Song.final.mp3") == "My Song.final"


def test_backing_track_label_uses_display_order():
    assert backing_track_label(["piano"]) == "Backing (no Piano)"
    assert backing_track_label(["piano", "vocals"]) == "Backing (no Vocals, Piano)"


def test_export_all_stems_in_song_folder(tmp_path):
    stems = fake_stems()
    result = export_stems(stems, 44100, "Song", ExportOptions(output_dir=tmp_path))
    assert result.folder == tmp_path / "Song"
    names = [path.name for path in result.files]
    assert names == [
        "Vocals.wav", "Drums.wav", "Bass.wav", "Guitar.wav", "Piano.wav", "Other.wav",
    ]  # fmt: skip
    for path in result.files:
        info = sf.info(str(path))
        assert info.frames == 1000
        assert info.subtype == "PCM_24"
    assert result.clipped == {}


def test_export_selection_flat_layout(tmp_path):
    options = ExportOptions(
        output_dir=tmp_path, stems=["bass", "drums"], folder_per_song=False, bit_depth="32f"
    )
    result = export_stems(fake_stems(), 48000, "Song", options)
    assert [p.name for p in result.files] == ["Song - Drums.wav", "Song - Bass.wav"]
    assert options.bit_depth is BitDepth.FLOAT32
    assert sf.info(str(result.files[0])).samplerate == 48000


def test_backing_track_is_sum_of_other_stems(tmp_path):
    stems = fake_stems()
    options = ExportOptions(output_dir=tmp_path, stems=[], without=["guitar"], bit_depth="32f")
    result = export_stems(stems, 44100, "Song", options)
    assert [p.name for p in result.files] == ["Backing (no Guitar).wav"]
    data, _ = sf.read(str(result.files[0]), dtype="float32", always_2d=True)
    expected = sum(stems[name] for name in stems if name != "guitar")
    np.testing.assert_allclose(data.T, expected, atol=1e-6)


def test_clipping_is_reported(tmp_path):
    stems = {"drums": np.full((2, 10), 1.2, dtype=np.float32)}
    result = export_stems(stems, 44100, "Loud", ExportOptions(output_dir=tmp_path))
    assert result.clipped == {result.files[0]: 20}


def test_invalid_requests(tmp_path):
    with pytest.raises(ValueError, match="Unknown stem"):
        export_stems(fake_stems(), 44100, "S", ExportOptions(tmp_path, stems=["kazoo"]))
    with pytest.raises(ValueError, match="Nothing to export"):
        export_stems(fake_stems(), 44100, "S", ExportOptions(tmp_path, stems=[]))
    everything = list(fake_stems())
    with pytest.raises(ValueError, match="every stem"):
        export_stems(fake_stems(), 44100, "S", ExportOptions(tmp_path, without=everything))
