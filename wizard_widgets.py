"""
wizard_widgets.py
=================

Widgets of the training setup wizard: the head CoM offset pad and small form helpers. Split out of setup_wizard.py.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


# ============================================================================
# Interactive 2D Top-Down Head CoM Offset Pad
# ============================================================================
class CoMOffsetPad(QtWidgets.QWidget):
    """Interactive top-down target pad for setting nominal Head CoM X/Y offset.

    +X (forward / BB-8 eye side) points UP on screen; +Y (left) points LEFT on screen,
    matching a natural top-down robot view.
    """

    offsetChanged = QtCore.Signal(float, float)  # (dx_m, dy_m)

    def __init__(self, max_offset_m: float = 0.06, parent=None):
        super().__init__(parent)
        self.max_offset_m = float(max_offset_m)
        self.dx_m = 0.0
        self.dy_m = 0.0
        self.rand_std_m = 0.0
        self._dragging = False
        self.setMinimumSize(210, 210)
        self.setMaximumSize(260, 260)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("Click or drag to offset the head unit's centre of mass.\n"
                        "Up = +X (front/eye side), Left = +Y (left side).")

    def set_offset(self, dx_m: float, dy_m: float, rand_std_m: Optional[float] = None) -> None:
        self.dx_m = max(-self.max_offset_m, min(self.max_offset_m, float(dx_m)))
        self.dy_m = max(-self.max_offset_m, min(self.max_offset_m, float(dy_m)))
        if rand_std_m is not None:
            self.rand_std_m = max(0.0, float(rand_std_m))
        self.update()

    def _to_px(self, dx_m: float, dy_m: float) -> Tuple[float, float]:
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = min(w, h) * 0.40
        px = cx - (dy_m / self.max_offset_m) * rad
        py = cy - (dx_m / self.max_offset_m) * rad
        return px, py

    def _from_px(self, px: float, py: float) -> Tuple[float, float]:
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = max(min(w, h) * 0.40, 1.0)
        dy_m = -(px - cx) / rad * self.max_offset_m
        dx_m = -(py - cy) / rad * self.max_offset_m
        # Clamp inside circle of radius max_offset_m
        r = math.hypot(dx_m, dy_m)
        if r > self.max_offset_m:
            dx_m *= self.max_offset_m / r
            dy_m *= self.max_offset_m / r
        return round(dx_m, 4), round(dy_m, 4)

    def mousePressEvent(self, e: QtGui.QMouseEvent):
        if e.button() == Qt.LeftButton:
            self._dragging = True
            self._apply_mouse(e.position())

    def mouseMoveEvent(self, e: QtGui.QMouseEvent):
        if self._dragging:
            self._apply_mouse(e.position())

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent):
        self._dragging = False

    def _apply_mouse(self, pos: QtCore.QPointF):
        dx, dy = self._from_px(pos.x(), pos.y())
        self.dx_m, self.dy_m = dx, dy
        self.update()
        self.offsetChanged.emit(dx, dy)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = min(w, h) * 0.40

        # Background card
        p.fillRect(self.rect(), QtGui.QColor("#141922"))
        p.setPen(QtGui.QPen(QtGui.QColor("#2e3748"), 1.2))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)

        # Reference rings (20 mm, 40 mm, 60 mm)
        for frac, style in ((1.0, Qt.SolidLine), (2 / 3, Qt.DashLine), (1 / 3, Qt.DotLine)):
            p.setPen(QtGui.QPen(QtGui.QColor("#384357"), 1.0, style))
            r = rad * frac
            p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

        # Axes
        p.setPen(QtGui.QPen(QtGui.QColor("#4a566e"), 1.0))
        p.drawLine(int(cx - rad - 8), int(cy), int(cx + rad + 8), int(cy))
        p.drawLine(int(cx), int(cy - rad - 8), int(cx), int(cy + rad + 8))

        # Axis labels
        p.setPen(QtGui.QColor("#8b97ab"))
        fnt = p.font()
        fnt.setPointSize(8)
        p.setFont(fnt)
        p.drawText(QtCore.QRectF(cx - 32, cy - rad - 22, 64, 16), Qt.AlignCenter, "+X Front")
        p.drawText(QtCore.QRectF(cx - 24, cy + rad + 5, 48, 16), Qt.AlignCenter, "-X Back")
        p.drawText(QtCore.QRectF(4, cy - 8, 36, 16), Qt.AlignLeft, "+Y L")
        p.drawText(QtCore.QRectF(w - 40, cy - 8, 36, 16), Qt.AlignRight, "-Y R")

        # Ball vertical axis centre marker
        p.setBrush(QtGui.QColor("#35a7ff"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(cx, cy), 4.0, 4.0)

        # Offset vector & head CoM marker
        px, py = self._to_px(self.dx_m, self.dy_m)
        if self.rand_std_m > 0.0005:
            rr = (self.rand_std_m / self.max_offset_m) * rad
            p.setBrush(QtGui.QColor(255, 138, 31, 40))
            p.setPen(QtGui.QPen(QtGui.QColor(255, 138, 31, 130), 1.0, Qt.DashLine))
            p.drawEllipse(QtCore.QPointF(px, py), rr, rr)

        p.setPen(QtGui.QPen(QtGui.QColor("#ff8a1f"), 2.0))
        p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(px, py))

        p.setBrush(QtGui.QColor("#ff47b6"))
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.5))
        p.drawEllipse(QtCore.QPointF(px, py), 6.5, 6.5)


# ============================================================================
# Helper widgets
# ============================================================================
def _fspin(val: float, lo: float, hi: float, step: float = 0.01, dec: int = 3, suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _ispin(val: int, lo: int, hi: int, step: int = 1, suffix: str = "") -> QtWidgets.QSpinBox:
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(int(val))
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    sa.setWidget(widget)
    return sa


# ============================================================================
# Setup & Training Wizard Dialog
# ============================================================================
def _intro(html: str) -> QtWidgets.QLabel:
    """Step introduction: wraps to the page width (unwrapped rich text made pages scroll sideways)."""
    lbl = QtWidgets.QLabel(html)
    lbl.setWordWrap(True)
    return lbl
