"""Catalogue of the separation models the application knows about.

Models are the pretrained Hybrid Transformer Demucs networks published by the
Demucs authors. They are downloaded automatically the first time they are used
and cached by Demucs (HuggingFace cache folder), so later runs work offline.
"""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from pathlib import Path

if tp.TYPE_CHECKING:
    from torch import nn

#: Order in which stems are shown in the interface and written to disk.
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")

#: Human readable stem names, also used for file names (Ableton names tracks after files).
STEM_LABELS = {
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "guitar": "Guitar",
    "piano": "Piano",
    "other": "Other",
}


@dataclass(frozen=True)
class ModelInfo:
    """Description of a pretrained model, available without loading it."""

    name: str
    label: str
    sources: tuple[str, ...]
    description: str


MODELS: dict[str, ModelInfo] = {
    info.name: info
    for info in (
        ModelInfo(
            name="htdemucs_6s",
            label="6 stems",
            sources=("drums", "bass", "other", "vocals", "guitar", "piano"),
            description="Vocals, drums, bass, guitar, piano and other. "
            "The piano stem is the least clean one.",
        ),
        ModelInfo(
            name="htdemucs",
            label="4 stems",
            sources=("drums", "bass", "other", "vocals"),
            description="Vocals, drums, bass and other (guitar and piano stay in 'other').",
        ),
        ModelInfo(
            name="htdemucs_ft",
            label="4 stems, high quality",
            sources=("drums", "bass", "other", "vocals"),
            description="Fine-tuned version of the 4 stems model: a bit cleaner, about 4x slower.",
        ),
    )
}

DEFAULT_MODEL = "htdemucs_6s"


def stem_label(name: str) -> str:
    """Display name of a stem, e.g. ``"drums"`` -> ``"Drums"``."""
    return STEM_LABELS.get(name, name.replace("_", " ").title())


def ordered_stems(names: tp.Iterable[str]) -> list[str]:
    """Sort stem names in display order; unknown names keep their order, at the end."""
    names = list(names)
    known = [n for n in STEM_ORDER if n in names]
    return known + [n for n in names if n not in STEM_ORDER]


def model_info(name: str) -> ModelInfo:
    try:
        return MODELS[name]
    except KeyError:
        known = ", ".join(MODELS)
        raise ValueError(f"Unknown model {name!r}. Known models: {known}.") from None


def load_model(name: str, repo: Path | None = None) -> nn.Module:
    """Load a pretrained Demucs model (a ``BagOfModels``), downloading it if needed.

    ``repo`` points to a local folder holding Demucs model files, for offline
    installs; when it is ``None`` the weights come from the Demucs model hub.
    """
    from demucs.pretrained import get_model

    model = get_model(name, repo=repo)
    model.eval()
    return model
