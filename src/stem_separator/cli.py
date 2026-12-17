"""Command line interface: ``stem-separator song.mp3 [options]``."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from stem_separator import __version__
from stem_separator.audio import BitDepth
from stem_separator.devices import DEVICE_CHOICES
from stem_separator.models import DEFAULT_MODEL, MODELS, ordered_stems, stem_label


def _stem_list(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stem-separator",
        description="Split songs into instrument stems (WAV files ready for Ableton Live).",
        epilog="Example: stem-separator song.mp3 --without piano  "
        "(writes every stem plus a backing track without the piano)",
    )
    parser.add_argument("inputs", nargs="*", type=Path, help="audio files to separate")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("stems"),
        help="output folder (default: ./stems); each song gets its own sub-folder",
    )  # fmt: skip
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, choices=list(MODELS),
        help=f"separation model (default: {DEFAULT_MODEL}, 6 stems)",
    )  # fmt: skip
    parser.add_argument(
        "--stems", type=_stem_list, metavar="LIST",
        help="comma separated stems to write, e.g. 'drums,bass' (default: all)",
    )  # fmt: skip
    parser.add_argument(
        "--without", type=_stem_list, default=[], metavar="LIST",
        help="also write a backing track containing every stem except these, e.g. 'piano'",
    )  # fmt: skip
    parser.add_argument(
        "--bit-depth", type=BitDepth, default=BitDepth.PCM24,
        choices=list(BitDepth), metavar="{16,24,32f}",
        help="WAV sample format (default: 24; 32f is 32-bit float and never clips)",
    )  # fmt: skip
    parser.add_argument(
        "--flat", action="store_true",
        help="write '<song> - <Stem>.wav' files directly in the output folder",
    )  # fmt: skip
    parser.add_argument(
        "-d", "--device", default="auto", choices=DEVICE_CHOICES,
        help="compute device (default: auto = NVIDIA GPU, Apple Silicon GPU, else CPU)",
    )  # fmt: skip
    parser.add_argument(
        "--shifts", type=int, default=1,
        help="passes with random time shifts averaged together: slightly better, "
        "proportionally slower (default: 1)",
    )  # fmt: skip
    parser.add_argument(
        "--overlap", type=float, default=0.25, help="overlap between windows (default: 0.25)"
    )
    parser.add_argument(
        "--model-repo", type=Path, metavar="DIR",
        help="local folder with the model files, to work without internet access",
    )  # fmt: skip
    parser.add_argument("--list-models", action="store_true", help="show the models and exit")
    parser.add_argument("--list-devices", action="store_true", help="show the devices and exit")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print errors")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


class _ProgressLine:
    """Single line progress display on stderr."""

    def __init__(self, enabled: bool, prefix: str) -> None:
        self.enabled = enabled and sys.stderr.isatty()
        self.prefix = prefix
        self.last = ""

    def __call__(self, fraction: float, message: str) -> None:
        if not self.enabled:
            return
        width = 30
        filled = int(width * fraction)
        bar = "#" * filled + "-" * (width - filled)
        line = f"\r{self.prefix} [{bar}] {fraction * 100:5.1f}% {message}"
        if line != self.last:
            sys.stderr.write(line.ljust(len(self.last)))
            sys.stderr.flush()
            self.last = line

    def close(self) -> None:
        if self.enabled and self.last:
            sys.stderr.write("\n")


def _list_models() -> None:
    for info in MODELS.values():
        stems = ", ".join(stem_label(s) for s in ordered_stems(info.sources))
        default = " (default)" if info.name == DEFAULT_MODEL else ""
        print(f"{info.name}{default}: {info.label} - {stems}\n    {info.description}")


def _list_devices() -> None:
    from stem_separator.devices import available_devices, resolve_device

    for device in available_devices():
        print(f"{device.name}: {device.label}")
    print(f"auto selects: {resolve_device('auto')}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.ERROR if args.quiet else logging.WARNING, format="%(levelname)s: %(message)s"
    )

    if args.list_models:
        _list_models()
        return 0
    if args.list_devices:
        _list_devices()
        return 0
    if not args.inputs:
        parser.error("give at least one audio file")

    sources = MODELS[args.model].sources
    for name in (args.stems or []) + args.without:
        if name not in sources:
            choices = ", ".join(sources)
            parser.error(f"unknown stem {name!r} for {args.model}; choose from {choices}")

    # Imported here so that --help and --list-models stay instant.
    from stem_separator.export import ExportOptions
    from stem_separator.pipeline import separate_file
    from stem_separator.separator import Separator

    options = ExportOptions(
        output_dir=args.output,
        stems=args.stems,
        without=args.without,
        bit_depth=args.bit_depth,
        folder_per_song=not args.flat,
    )
    separator = Separator(
        model=args.model, device=args.device, shifts=args.shifts, overlap=args.overlap,
        model_repo=args.model_repo,
    )  # fmt: skip

    failures = 0
    for index, path in enumerate(args.inputs, start=1):
        prefix = f"[{index}/{len(args.inputs)}] {path.name}"
        bar = _ProgressLine(enabled=not args.quiet, prefix=prefix)
        start = time.monotonic()
        try:
            result = separate_file(path, separator, options, progress=bar)
        except KeyboardInterrupt:
            bar.close()
            print("Interrupted.", file=sys.stderr)
            return 130
        except Exception as error:
            bar.close()
            logging.debug("Separation failed", exc_info=True)
            print(f"error: {path}: {error}", file=sys.stderr)
            failures += 1
            continue
        bar.close()
        if not args.quiet:
            elapsed = time.monotonic() - start
            print(f"{prefix}: {len(result.files)} files in {result.folder} ({elapsed:.0f} s)")
            for file, count in result.clipped.items():
                print(
                    f"  warning: {file.name} clipped on {count} samples; "
                    "use --bit-depth 32f to keep every peak",
                    file=sys.stderr,
                )
    if not args.quiet and failures == 0:
        print(f"Model running on: {separator.device}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
