"""Smoke tests of the desktop interface, run without a display (offscreen Qt)."""

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from PySide6.QtCore import QSettings  # noqa: E402

from stem_separator.gui.app import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(settings=settings)
    window.output_edit.setText(str(tmp_path / "out"))
    yield window
    window.shutdown()
    window.deleteLater()


def wait_until(app, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met in time")
        app.processEvents()
        time.sleep(0.01)


def test_initial_state(window):
    assert list(window.stem_boxes.boxes) == ["vocals", "drums", "bass", "guitar", "piano", "other"]
    assert not window.run_button.isEnabled()  # no song yet
    assert window.backing_boxes.selected() == []


def test_model_switch_updates_stems(window):
    window.model_combo.setCurrentIndex(window.model_combo.findData("htdemucs"))
    assert list(window.stem_boxes.boxes) == ["vocals", "drums", "bass", "other"]


def test_queue_ignores_duplicates(window, song):
    window.add_files([song, song])
    assert window.queued_files() == [song]
    assert window.run_button.isEnabled()
    window.clear_queue()
    assert not window.run_button.isEnabled()


def test_full_run_and_drag_payload(app, window, tiny_model, song, tmp_path):
    window.add_files([song])
    window.backing_boxes.boxes["piano"].setChecked(True)
    window.start()
    assert window.running
    wait_until(app, lambda: not window.running)
    folder = tmp_path / "out" / "My Song"
    assert window.result_list.count() == 7
    assert all(path.parent == folder and path.is_file() for path in window.result_list.paths())
    assert window.drag_all_button.isEnabled()
    assert "Done" in window.status.text()

    items = [window.result_list.item(i) for i in range(window.result_list.count())]
    urls = window.result_list.mimeData(items).urls()
    assert [Path(url.toLocalFile()) for url in urls] == window.result_list.paths()


def test_cancel(app, window, tiny_model, song):
    window.add_files([song])
    window.start()
    window.cancel()
    wait_until(app, lambda: not window.running)
    assert window.run_button.isEnabled()


def test_model_switch_keeps_choices(window):
    window.stem_boxes.boxes["vocals"].setChecked(False)
    window.backing_boxes.boxes["bass"].setChecked(True)
    window.model_combo.setCurrentIndex(window.model_combo.findData("htdemucs"))
    window.model_combo.setCurrentIndex(window.model_combo.findData("htdemucs_6s"))
    assert window.stem_boxes.selected() == ["drums", "bass", "guitar", "piano", "other"]
    assert window.backing_boxes.selected() == ["bass"]


def test_settings_are_restored(app, window, tmp_path):
    window.stem_boxes.boxes["vocals"].setChecked(False)
    window.backing_boxes.boxes["piano"].setChecked(True)
    window.format_combo.setCurrentIndex(window.format_combo.findData("32f"))
    window._save_settings()
    again = MainWindow(settings=window.settings)
    try:
        assert again.stem_boxes.selected() == ["drums", "bass", "guitar", "piano", "other"]
        assert again.backing_boxes.selected() == ["piano"]
        assert again.format_combo.currentData() == "32f"
        assert again.output_edit.text() == str(tmp_path / "out")
    finally:
        again.shutdown()
