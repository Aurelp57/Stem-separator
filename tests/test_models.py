import pytest

from stem_separator.models import DEFAULT_MODEL, MODELS, model_info, ordered_stems, stem_label


def test_default_model_has_six_stems():
    assert len(MODELS[DEFAULT_MODEL].sources) == 6


def test_ordered_stems():
    assert ordered_stems(["drums", "bass", "other", "vocals", "guitar", "piano"]) == [
        "vocals",
        "drums",
        "bass",
        "guitar",
        "piano",
        "other",
    ]
    assert ordered_stems(["x", "bass"]) == ["bass", "x"]


def test_labels():
    assert stem_label("drums") == "Drums"
    assert stem_label("lead_vocals") == "Lead Vocals"


def test_unknown_model():
    with pytest.raises(ValueError, match="htdemucs_6s"):
        model_info("spleeter")
