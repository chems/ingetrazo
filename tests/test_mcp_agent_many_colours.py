# SPDX-License-Identifier: GPL-3.0-or-later
"""Fork mcp-agent: a model wearing thousands of colours opens without the
Materials tray freezing the window, and the bridge refuses a call that
lands while a document is still coming in."""
from __future__ import annotations

import threading
import time

import pytest
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from views.main_window import MainWindow
    w = MainWindow()
    yield w
    w._closed = True
    w.deleteLater()
    app.processEvents()


def _paint(scene, n):
    mesh = scene.loose_mesh
    for i in range(n):
        x = float(i)
        f = mesh.add_face([QVector3D(x, 0, 0), QVector3D(x + .5, 0, 0),
                           QVector3D(x + .5, .5, 0), QVector3D(x, .5, 0)])
        f.attrs["color"] = (i % 256 / 255, i // 256 % 256 / 255, .5, 1.0)


def test_thousands_of_colours_show_a_bounded_list(win):
    from views.tray import MaterialsPanel
    panel = win.findChild(MaterialsPanel)
    assert panel is not None
    _paint(win.viewport.scene, 3000)
    t0 = time.monotonic()
    panel._swatch_sig = None
    panel.refresh_in_model()
    for _ in range(5):
        QApplication.processEvents()
    assert time.monotonic() - t0 < 20
    assert panel._in_model_grid.count() == panel.MAX_COLOR_SWATCHES
    assert not panel._in_model_more.isHidden()
    assert str(3000 - panel.MAX_COLOR_SWATCHES) in panel._in_model_more.text()


def test_a_few_colours_are_all_listed(win):
    from views.tray import MaterialsPanel
    panel = win.findChild(MaterialsPanel)
    mesh = win.viewport.scene.loose_mesh
    for f in list(mesh.faces)[5:]:
        mesh.remove_face(f)
    panel._swatch_sig = None
    panel.refresh_in_model()
    assert panel._in_model_grid.count() == 5
    assert panel._in_model_more.isHidden()


def test_the_flow_layout_keeps_its_minimum_size_until_it_changes():
    from PySide6.QtWidgets import QToolButton, QWidget
    from views.tray import FlowLayout
    QApplication.instance() or QApplication([])
    host = QWidget()
    lay = FlowLayout(host)
    for _ in range(3):
        lay.addWidget(QToolButton())
    first = lay.minimumSize()
    assert lay._min is not None and lay.minimumSize() == first
    lay.addWidget(QToolButton())
    assert lay._min is None


def test_the_bridge_refuses_a_call_while_a_document_opens(win):
    from plugins.ai_bridge import _Bridge
    bridge = _Bridge(win.viewport)
    win._open_in_progress = True
    try:
        job = {"req": {"id": 7, "tool": "query_model", "args": {}},
               "done": threading.Event(), "reply": None}
        bridge._run_on_main(job)
        assert job["reply"]["ok"] is False
        assert "opening a document" in job["reply"]["error"]
    finally:
        win._open_in_progress = False
    job = {"req": {"id": 8, "tool": "query_model", "args": {}},
           "done": threading.Event(), "reply": None}
    bridge._run_on_main(job)
    assert job["reply"]["ok"] is True
