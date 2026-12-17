"""Split songs into instrument stems ready to drop into Ableton Live or any DAW.

The public API is small on purpose::

    from stem_separator import Separator, ExportOptions, separate_file

    separator = Separator(model="htdemucs_6s", device="auto")
    result = separate_file("song.mp3", separator, ExportOptions(output_dir="stems"))
    print(result.files)

Heavy dependencies (PyTorch, Demucs) are only imported when a model is loaded,
so importing this package stays fast.
"""

from stem_separator.audio import BitDepth
from stem_separator.export import ExportOptions, ExportResult
from stem_separator.models import DEFAULT_MODEL, MODELS, ModelInfo
from stem_separator.pipeline import separate_file
from stem_separator.separator import Cancelled, Separator

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "BitDepth",
    "Cancelled",
    "ExportOptions",
    "ExportResult",
    "ModelInfo",
    "Separator",
    "__version__",
    "separate_file",
]
