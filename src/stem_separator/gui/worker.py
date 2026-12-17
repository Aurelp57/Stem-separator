"""Background worker running separations outside the interface thread."""

from __future__ import annotations

import logging
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from stem_separator.export import ExportOptions
from stem_separator.pipeline import separate_file
from stem_separator.separator import Cancelled, Separator


@dataclass
class Job:
    files: list[Path]
    model: str
    device: str
    options: ExportOptions


class _SignalLogHandler(logging.Handler):
    def __init__(self, signal) -> None:
        super().__init__(level=logging.INFO)
        self.signal = signal

    def emit(self, record: logging.LogRecord) -> None:
        self.signal.emit(self.format(record))


class SeparationWorker(QObject):
    """Lives in its own ``QThread``; keeps the loaded model between jobs."""

    #: file index, progress of that file (0..1), status message
    progress = Signal(int, float, str)
    #: file index, ExportResult
    file_finished = Signal(int, object)
    #: file index, error message
    file_failed = Signal(int, str)
    log = Signal(str)
    #: True if the job was cancelled
    finished = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._separator: Separator | None = None
        self._cancel = threading.Event()
        self._log_handler = _SignalLogHandler(self.log)
        self._log_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger = logging.getLogger("stem_separator")
        logger.addHandler(self._log_handler)
        logger.setLevel(logging.INFO)

    def close(self) -> None:
        """Stop forwarding log messages (call when the window goes away)."""
        logging.getLogger("stem_separator").removeHandler(self._log_handler)

    def cancel(self) -> None:
        """Thread-safe: ask the running job to stop as soon as possible."""
        self._cancel.set()

    def _separator_for(self, job: Job) -> Separator:
        current = self._separator
        if current is None or (current.model_name, current.requested_device) != (
            job.model,
            job.device,
        ):
            self._separator = Separator(model=job.model, device=job.device)
        return self._separator

    @Slot(object)
    def run(self, job: Job) -> None:
        self._cancel.clear()
        cancelled = False
        try:
            separator = self._separator_for(job)
        except Exception as error:  # invalid settings
            for index in range(len(job.files)):
                self.file_failed.emit(index, str(error))
            self.finished.emit(False)
            return
        for index, path in enumerate(job.files):
            if self._cancel.is_set():
                cancelled = True
                break
            try:
                result = separate_file(
                    path,
                    separator,
                    job.options,
                    progress=lambda fraction, message, i=index: self.progress.emit(
                        i, fraction, message
                    ),
                    should_cancel=self._cancel.is_set,
                )
            except Cancelled:
                cancelled = True
                break
            except Exception as error:
                self.log.emit(f"ERROR: {path.name}: {error}")
                self.log.emit(traceback.format_exc().rstrip())
                self.file_failed.emit(index, str(error))
                continue
            for file, count in result.clipped.items():
                self.log.emit(
                    f"WARNING: {file.name} clipped on {count} samples; "
                    "choose 32-bit float to keep every peak."
                )
            if index == 0 or len(job.files) == 1:
                self.log.emit(f"Model running on: {separator.device}")
            self.file_finished.emit(index, result)
        self.finished.emit(cancelled)
