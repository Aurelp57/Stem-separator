"""Desktop interface: pick songs, choose stems, get WAV files ready for Ableton Live."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from stem_separator import __version__
from stem_separator.audio import AUDIO_EXTENSIONS, BitDepth
from stem_separator.export import ExportOptions, ExportResult
from stem_separator.gui.widgets import PATH_ROLE, DragAllButton, DropZone, ResultList
from stem_separator.gui.worker import Job, SeparationWorker
from stem_separator.models import DEFAULT_MODEL, MODELS, ordered_stems, stem_label

APP_NAME = "Stem Separator"

STYLE = """
#dropZone { border: 2px dashed palette(mid); border-radius: 10px; }
#dropZone[active="true"] { border-color: palette(highlight); background: palette(alternate-base); }
#dropTitle { font-size: 15px; font-weight: 600; }
#title { font-size: 20px; font-weight: 700; }
#hint { color: palette(placeholder-text); }
QPushButton#primary { font-weight: 600; padding: 6px 18px; }
"""


def default_output_dir() -> Path:
    music = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MusicLocation)
    return Path(music or Path.home()) / "Stems"


class StemCheckboxes(QWidget):
    """A row of check boxes, one per stem of the current model."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QCheckBox] = {}

    def set_stems(self, stems: list[str], checked: set[str]) -> None:
        for box in self.boxes.values():
            self._layout.removeWidget(box)
            box.deleteLater()
        self.boxes = {}
        for name in ordered_stems(stems):
            box = QCheckBox(stem_label(name))
            box.setChecked(name in checked)
            box.toggled.connect(self.changed)
            self._layout.addWidget(box)
            self.boxes[name] = box
        self._layout.addStretch(1)

    def selected(self) -> list[str]:
        return [name for name, box in self.boxes.items() if box.isChecked()]


class MainWindow(QMainWindow):
    start_job = Signal(object)

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or QSettings("stem-separator", "Stem Separator")
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.running = False
        self.job_files: list[Path] = []
        self.results: list[ExportResult] = []

        self._build_ui()
        self._restore_settings()
        self._start_worker()
        self._update_state()
        # Listing devices imports PyTorch: do it once the window is on screen.
        QTimer.singleShot(0, self._populate_devices)

    # -- construction ------------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        self.setCentralWidget(central)

        title = QLabel(APP_NAME)
        title.setObjectName("title")
        subtitle = QLabel("Split songs into stems: one WAV per instrument, ready for Ableton Live.")
        subtitle.setObjectName("hint")
        root.addWidget(title)
        root.addWidget(subtitle)

        # Songs ------------------------------------------------------------------------------
        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self.add_files)
        self.drop_zone.browse_requested.connect(self.browse_files)
        root.addWidget(self.drop_zone)

        self.queue = QListWidget()
        self.queue.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.queue.setMaximumHeight(72)
        root.addWidget(self.queue)
        queue_buttons = QHBoxLayout()
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear_queue)
        queue_buttons.addWidget(self.remove_button)
        queue_buttons.addWidget(self.clear_button)
        queue_buttons.addStretch(1)
        root.addLayout(queue_buttons)

        # Settings ---------------------------------------------------------------------------
        settings_box = QGroupBox("Settings")
        form = QFormLayout(settings_box)

        self.model_combo = QComboBox()
        for info in MODELS.values():
            self.model_combo.addItem(info.label, info.name)
            self.model_combo.setItemData(
                self.model_combo.count() - 1, info.description, Qt.ItemDataRole.ToolTipRole
            )
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        self.model_description = QLabel()
        self.model_description.setObjectName("hint")
        self.model_description.setWordWrap(True)
        model_column = QVBoxLayout()
        model_column.addWidget(self.model_combo)
        model_column.addWidget(self.model_description)
        form.addRow("Model:", model_column)

        self.stem_boxes = StemCheckboxes()
        self.stem_boxes.changed.connect(self._update_state)
        form.addRow("Stems:", self.stem_boxes)

        self.backing_boxes = StemCheckboxes()
        self.backing_boxes.changed.connect(self._update_state)
        backing_column = QVBoxLayout()
        backing_hint = QLabel(
            "Tick the instruments you want to play yourself: you also get one file with "
            "everything else."
        )
        backing_hint.setObjectName("hint")
        backing_hint.setWordWrap(True)
        backing_column.addWidget(self.backing_boxes)
        backing_column.addWidget(backing_hint)
        form.addRow("Backing track\nwithout:", backing_column)

        self.format_combo = QComboBox()
        for depth in BitDepth:
            self.format_combo.addItem(depth.label, depth.value)
        form.addRow("Format:", self.format_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItem("Automatic (best available)", "auto")
        form.addRow("Run on:", self.device_combo)

        output_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.textChanged.connect(self._update_state)
        browse_output = QPushButton("Change…")
        browse_output.clicked.connect(self.browse_output)
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(browse_output)
        form.addRow("Save to:", output_row)
        root.addWidget(settings_box)

        # Run --------------------------------------------------------------------------------
        run_row = QHBoxLayout()
        self.run_button = QPushButton("Separate")
        self.run_button.setObjectName("primary")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        run_row.addWidget(self.run_button)
        run_row.addWidget(self.cancel_button)
        run_row.addWidget(self.progress_bar, 1)
        root.addLayout(run_row)
        self.status = QLabel("Add one or more songs to begin.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        # Results ----------------------------------------------------------------------------
        results_box = QGroupBox("Stems: drag them into Ableton Live")
        results_layout = QVBoxLayout(results_box)
        self.result_list = ResultList()
        self.result_list.setMinimumHeight(130)
        results_layout.addWidget(self.result_list)
        result_buttons = QHBoxLayout()
        self.drag_all_button = DragAllButton("Drag all stems")
        self.drag_all_button.clicked.connect(
            lambda: self.status.setText(
                "Hold the mouse button on “Drag all stems” and drop it in Ableton's Arrangement "
                "view: each stem lands on its own track."
            )
        )
        self.open_folder_button = QPushButton("Open folder")
        self.open_folder_button.clicked.connect(self.open_result_folder)
        result_buttons.addWidget(self.drag_all_button)
        result_buttons.addWidget(self.open_folder_button)
        result_buttons.addStretch(1)
        results_layout.addLayout(result_buttons)
        root.addWidget(results_box, 1)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(64)
        self.log_view.setPlaceholderText("Messages")
        self.log_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        root.addWidget(self.log_view)

        version = QLabel(f"v{__version__} · models: Demucs (Meta AI, MIT license)")
        version.setObjectName("hint")
        root.addWidget(version)

        self.resize(720, 800)

    def _start_worker(self) -> None:
        self.thread_ = QThread(self)
        self.worker = SeparationWorker()
        self.worker.moveToThread(self.thread_)
        self.start_job.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.file_finished.connect(self._on_file_finished)
        self.worker.file_failed.connect(self._on_file_failed)
        self.worker.log.connect(self.append_log)
        self.worker.finished.connect(self._on_finished)
        self.thread_.start()

    def _populate_devices(self) -> None:
        try:
            from stem_separator.devices import available_devices

            devices = available_devices()
        except Exception as error:  # PyTorch missing or broken
            self.append_log(f"ERROR: cannot list devices: {error}")
            return
        saved = self.settings.value("device", "auto")
        for device in devices:
            self.device_combo.addItem(device.label, device.name)
        index = self.device_combo.findData(saved)
        self.device_combo.setCurrentIndex(max(0, index))

    # -- settings ----------------------------------------------------------------------------

    def _restore_settings(self) -> None:
        model = self.settings.value("model", DEFAULT_MODEL)
        index = self.model_combo.findData(model)
        self.model_combo.setCurrentIndex(max(0, index))
        self._model_changed()
        depth = self.settings.value("bit_depth", BitDepth.PCM24.value)
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(depth)))
        output = self.settings.value("output_dir", "") or str(default_output_dir())
        self.output_edit.setText(output)

    def _save_settings(self) -> None:
        self.settings.setValue("model", self.model_combo.currentData())
        self.settings.setValue("bit_depth", self.format_combo.currentData())
        self.settings.setValue("device", self.device_combo.currentData())
        self.settings.setValue("output_dir", self.output_edit.text())
        self.settings.setValue("stems", self.stem_boxes.selected())
        self.settings.setValue("without", self.backing_boxes.selected())

    def _saved_list(self, key: str, default: list[str]) -> set[str]:
        value = self.settings.value(key, default)
        if value is None:
            return set()
        if isinstance(value, str):  # QSettings returns a bare string for 1-item lists
            return {value}
        return set(value)

    @Slot()
    def _model_changed(self) -> None:
        info = MODELS[self.model_combo.currentData()]
        sources = list(info.sources)
        self.model_description.setText(info.description)
        if self.stem_boxes.boxes:
            # Switching model: keep the current choices; stems the previous model
            # did not have start ticked.
            new_stems = set(sources) - set(self.stem_boxes.boxes)
            stems = set(self.stem_boxes.selected()) | new_stems
            without = set(self.backing_boxes.selected())
        else:
            # First display: restore the previous session.
            stems = self._saved_list("stems", sources)
            without = self._saved_list("without", [])
        self.stem_boxes.set_stems(sources, stems)
        self.backing_boxes.set_stems(sources, without)
        self._update_state()

    # -- queue -------------------------------------------------------------------------------

    def queued_files(self) -> list[Path]:
        return [Path(self.queue.item(i).data(PATH_ROLE)) for i in range(self.queue.count())]

    @Slot(list)
    def add_files(self, files: list[Path]) -> None:
        known = set(self.queued_files())
        for path in files:
            path = Path(path)
            if path in known:
                continue
            known.add(path)
            item = QListWidgetItem(path.name)
            item.setData(PATH_ROLE, str(path))
            item.setToolTip(str(path))
            self.queue.addItem(item)
        self._update_state()

    @Slot()
    def browse_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)
        start = self.settings.value("last_input_dir", str(Path.home()))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose songs", start, f"Audio files ({patterns});;All files (*)"
        )
        if files:
            self.settings.setValue("last_input_dir", str(Path(files[0]).parent))
            self.add_files([Path(f) for f in files])

    @Slot()
    def browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save stems to", self.output_edit.text())
        if folder:
            self.output_edit.setText(folder)

    @Slot()
    def remove_selected(self) -> None:
        for item in self.queue.selectedItems():
            self.queue.takeItem(self.queue.row(item))
        self._update_state()

    @Slot()
    def clear_queue(self) -> None:
        self.queue.clear()
        self._update_state()

    # Dropping songs anywhere on the window works too.
    def dragEnterEvent(self, event) -> None:
        if not self.running and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.drop_zone.dropEvent(event)

    # -- running -----------------------------------------------------------------------------

    def export_options(self) -> ExportOptions:
        return ExportOptions(
            output_dir=Path(self.output_edit.text().strip()),
            stems=self.stem_boxes.selected(),
            without=self.backing_boxes.selected(),
            bit_depth=BitDepth(self.format_combo.currentData()),
        )

    def _update_state(self) -> None:
        has_files = self.queue.count() > 0
        has_output = bool(self.stem_boxes.selected() or self.backing_boxes.selected())
        has_folder = bool(self.output_edit.text().strip())
        self.run_button.setEnabled(not self.running and has_files and has_output and has_folder)
        self.cancel_button.setEnabled(self.running)
        for widget in (
            self.drop_zone, self.remove_button, self.clear_button, self.model_combo,
            self.stem_boxes, self.backing_boxes, self.format_combo, self.device_combo,
            self.output_edit,
        ):  # fmt: skip
            widget.setEnabled(not self.running)
        has_results = self.result_list.count() > 0
        self.drag_all_button.setEnabled(has_results)
        self.open_folder_button.setEnabled(has_results)
        if not self.running and not has_output:
            self.status.setText("Select at least one stem or a backing track.")

    @Slot()
    def start(self) -> None:
        files = self.queued_files()
        if not files or self.running:
            return
        if len(self.backing_boxes.selected()) == len(self.backing_boxes.boxes):
            QMessageBox.warning(
                self, APP_NAME, "The backing track cannot leave out every instrument."
            )
            return
        self._save_settings()
        self.running = True
        self.job_files = files
        self.results = []
        self.result_list.clear()
        self.drag_all_button.paths = []
        for i in range(self.queue.count()):
            self.queue.item(i).setText(files[i].name)
        self.progress_bar.setValue(0)
        self._update_state()
        job = Job(
            files=files,
            model=self.model_combo.currentData(),
            device=self.device_combo.currentData(),
            options=self.export_options(),
        )
        self.start_job.emit(job)

    @Slot()
    def cancel(self) -> None:
        if self.running:
            self.status.setText("Cancelling…")
            self.worker.cancel()

    @Slot(int, float, str)
    def _on_progress(self, index: int, fraction: float, message: str) -> None:
        total = len(self.job_files)
        overall = (index + fraction) / total
        self.progress_bar.setValue(int(overall * 1000))
        name = self.job_files[index].name
        prefix = f"{name} ({index + 1}/{total})" if total > 1 else name
        self.status.setText(f"{prefix}: {message} {fraction * 100:.0f}%")
        self.queue.item(index).setText(f"{name} — {fraction * 100:.0f}%")

    @Slot(int, object)
    def _on_file_finished(self, index: int, result: ExportResult) -> None:
        self.results.append(result)
        self.queue.item(index).setText(f"{self.job_files[index].name} — done")
        multiple = len(self.job_files) > 1
        for path in result.files:
            label = f"{result.folder.name} / {path.name}" if multiple else path.name
            self.result_list.add_file(path, label)
        self.drag_all_button.paths = self.result_list.paths()
        self._update_state()

    @Slot(int, str)
    def _on_file_failed(self, index: int, message: str) -> None:
        if index < self.queue.count():
            self.queue.item(index).setText(f"{self.job_files[index].name} — failed: {message}")

    @Slot(bool)
    def _on_finished(self, cancelled: bool) -> None:
        self.running = False
        done = len(self.results)
        if cancelled:
            self.status.setText(f"Cancelled. {done} song(s) finished.")
        elif done == len(self.job_files):
            self.progress_bar.setValue(1000)
            folder = self.results[-1].folder if self.results else None
            self.status.setText(f"Done: {done} song(s) separated into {folder}.")
        else:
            failed = len(self.job_files) - done
            self.status.setText(f"{done} song(s) separated, {failed} failed: see messages below.")
        self._update_state()

    @Slot(str)
    def append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    @Slot()
    def open_result_folder(self) -> None:
        if self.results:
            folder = self.results[-1].folder
            if len(self.results) > 1:
                folder = folder.parent
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def shutdown(self) -> None:
        """Stop the worker thread; safe to call more than once."""
        if self.thread_.isRunning():
            self.worker.cancel()
            self.thread_.quit()
            self.thread_.wait()
            self.worker.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.running:
            answer = QMessageBox.question(
                self, APP_NAME, "A separation is running. Stop it and quit?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._save_settings()
        self.shutdown()
        event.accept()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    files = [Path(arg) for arg in argv[1:] if Path(arg).is_file()]
    if files:
        window.add_files(files)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
