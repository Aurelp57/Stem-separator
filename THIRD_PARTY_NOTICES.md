# Third-party software

Stem Separator's own code is under the MIT license (see `LICENSE`). It does not copy
third-party code, but it installs and uses the following projects, each under its own
license. The main ones:

| Project | Used for | License |
| --- | --- | --- |
| [Demucs](https://github.com/adefossez/demucs) and its pretrained models, © Meta Platforms, Inc. and affiliates | the separation models | MIT |
| [PyTorch](https://pytorch.org) | running the models | BSD-3-Clause |
| [julius](https://github.com/adefossez/julius) | resampling | MIT |
| [NumPy](https://numpy.org) | audio arrays | BSD-3-Clause |
| [python-soundfile](https://github.com/bastibe/python-soundfile) / [libsndfile](https://libsndfile.github.io/libsndfile/) | reading and writing audio files | BSD-3-Clause / LGPL-2.1 |
| [Qt for Python (PySide6)](https://doc.qt.io/qtforpython-6/) / Qt | desktop interface | LGPL-3.0 |

LGPL libraries (Qt, libsndfile) are used as separate, dynamically loaded libraries
installed by the package manager; you can replace them with your own builds.

The pretrained Demucs models were trained by Meta AI research on MUSDB18-HQ and
internal datasets and are distributed by their authors; they are downloaded on first
use, not bundled with this repository.
