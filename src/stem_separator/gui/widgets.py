"""Small reusable widgets: the drop zone and the draggable list of results."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl, Signal
from PySide6.QtGui import QDrag, QDragEnterEvent, QDropEvent, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from stem_separator.audio import AUDIO_EXTENSIONS

PATH_ROLE = Qt.ItemDataRole.UserRole


def audio_files_from_urls(urls: list[QUrl]) -> list[Path]:
    """Local audio files among dropped URLs; folders contribute the audio files they hold."""
    files: list[Path] = []
    for url in urls:
        if not url.isLocalFile():
            continue
        path = Path(url.toLocalFile())
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS))
        elif path.is_file():
            files.append(path)
    return files


def file_mime_data(paths: list[Path]) -> QMimeData:
    """Drag payload understood by Finder, Explorer and DAWs such as Ableton Live."""
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    return mime


class DropZone(QFrame):
    """Dashed area accepting dropped songs, with an "Add songs…" button."""

    files_dropped = Signal(list)
    browse_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(84)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label = QLabel("Drop songs here")
        label.setObjectName("dropTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        button = QPushButton("Add songs…")
        button.clicked.connect(self.browse_requested)
        layout.addWidget(label)
        layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignCenter)
        self._set_highlight(False)

    def _set_highlight(self, active: bool) -> None:
        self.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_highlight(True)

    def dragLeaveEvent(self, event) -> None:
        self._set_highlight(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_highlight(False)
        files = audio_files_from_urls(event.mimeData().urls())
        if files:
            event.acceptProposedAction()
            self.files_dropped.emit(files)


class ResultList(QListWidget):
    """List of written files; items can be dragged into a DAW or a file manager."""

    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def add_file(self, path: Path, label: str) -> None:
        item = QListWidgetItem(label)
        item.setData(PATH_ROLE, str(path))
        item.setToolTip(str(path))
        self.addItem(item)

    def paths(self) -> list[Path]:
        return [Path(self.item(i).data(PATH_ROLE)) for i in range(self.count())]

    def mimeTypes(self) -> list[str]:
        return ["text/uri-list"]

    def mimeData(self, items) -> QMimeData:
        return file_mime_data([Path(item.data(PATH_ROLE)) for item in items])

    def supportedDropActions(self) -> Qt.DropAction:
        return Qt.DropAction.CopyAction


class DragAllButton(QPushButton):
    """A button that drags every result file at once (click it to open the folder)."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.paths: list[Path] = []
        self._press: QPoint | None = None
        self.setToolTip("Drag this into Ableton Live to add every stem on its own track")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._press is not None
            and self.paths
            and event.buttons() & Qt.MouseButton.LeftButton
            and (event.position().toPoint() - self._press).manhattanLength()
            >= QApplication.startDragDistance()
        ):
            self._press = None
            self.setDown(False)
            drag = QDrag(self)
            drag.setMimeData(file_mime_data(self.paths))
            drag.exec(Qt.DropAction.CopyAction)
            return
        super().mouseMoveEvent(event)
