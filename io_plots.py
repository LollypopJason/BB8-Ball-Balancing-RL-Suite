"""
io_plots.py
===========

"Inputs & outputs" tab of the telemetry dock: one small graph for every value that goes into the policy (the full
observation vector, in physical units) and every value that comes out of it (the three motor commands), over the
last seconds of the interactive simulation or of a real-robot run.

Inputs the network does not use (masked off in the Training tab) are still drawn, marked "not used".
With observation memory the network also gets older copies of the same readings; they are not drawn twice.
Graphs only redraw while the tab is visible.
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from config_and_distributions import ACTION_CHANNELS, OBS_GROUPS, PLOT_PENS, active_action_indices, active_obs_indices

ROW_H = 92


class IOPlotsPanel(QtWidgets.QWidget):
    def __init__(self, parent=None, window_s: float = 10.0):
        super().__init__(parent)
        self.window_s = window_s
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(8, 4, 8, 0)
        self.info = QtWidgets.QLabel("Every input the policy gets (physical units) and every output it gives "
                                     "(motor commands, −1…1 = ± max wheel speed).")
        self.info.setWordWrap(True)
        self.info.setObjectName("muted")
        top.addWidget(self.info, 1)
        lay.addLayout(top)
        self.glw = pg.GraphicsLayoutWidget()
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.glw.setMinimumWidth(0)
        self.glw.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        sa.setWidget(self.glw)
        lay.addWidget(sa, 1)
        self.channels: List[tuple] = []            # (name, unit, kind "in"/"out", index)
        for g in OBS_GROUPS:
            for i, ch in enumerate(g.channels):
                self.channels.append((ch, g.units, "in", len([c for c in self.channels if c[2] == "in"])))
        for j, ch in enumerate(ACTION_CHANNELS):
            self.channels.append((f"{ch}_cmd", "−1…1", "out", j))
        self.plots, self.curves = [], []
        prev = None
        n_in = sum(1 for c in self.channels if c[2] == "in")
        for k, (name, unit, kind, _i) in enumerate(self.channels):
            row, col = (k // 2, k % 2) if kind == "in" else ((n_in + 1) // 2 + (k - n_in) // 2 + 1, (k - n_in) % 2)
            if kind == "out" and k == n_in:
                self.glw.addLabel("<b>Outputs (what the policy commands)</b>", row=row - 1, col=0, colspan=2)
            p = self.glw.addPlot(row=row, col=col)
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setMouseEnabled(False, False)
            p.hideButtons()
            p.getAxis("left").setWidth(44)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.getAxis("bottom").enableAutoSIPrefix(False)
            if prev is not None:
                p.setXLink(prev)
            prev = p
            col_ = PLOT_PENS[(k if kind == "in" else 4 + k) % len(PLOT_PENS)]
            self.curves.append(p.plot([], [], pen=pg.mkPen(col_, width=1.3)))
            self.plots.append(p)
        self.glw.setMinimumHeight(ROW_H * ((n_in + 1) // 2 + (len(ACTION_CHANNELS) + 1) // 2 + 1))
        self.buf: collections.deque = collections.deque()
        self.set_masks({}, [True, True, True])

    # ------------------------------------------------------------------ data
    def set_masks(self, obs_mask: Dict[str, bool], action_mask: Sequence[bool]) -> None:
        """Mark the inputs / outputs the network does not see / produce."""
        used_in = set(active_obs_indices(obs_mask))
        used_out = set(active_action_indices(list(action_mask)))
        for p, (name, unit, kind, i) in zip(self.plots, self.channels):
            used = (i in used_in) if kind == "in" else (i in used_out)
            p.setTitle(f"{name} [{unit}]" + ("" if used else "  <span style='color:#8b97ab'>(not used)</span>"),
                       size="8pt")

    def clear(self) -> None:
        self.buf.clear()
        for c in self.curves:
            c.setData([], [])

    def add(self, t: float, obs_full: np.ndarray, action: Optional[np.ndarray]) -> None:
        o = np.asarray(obs_full, dtype=np.float64).ravel()
        n_in = sum(1 for c in self.channels if c[2] == "in")
        if len(o) < n_in:
            return
        a = np.zeros(len(ACTION_CHANNELS)) if action is None else np.asarray(action, dtype=np.float64).ravel()
        a = np.concatenate([a, np.zeros(max(0, len(ACTION_CHANNELS) - len(a)))])[:len(ACTION_CHANNELS)]
        if self.buf and t < self.buf[-1][0]:        # episode reset: time starts again
            self.buf.clear()
        self.buf.append((float(t), np.concatenate([o[:n_in], a])))
        while self.buf and self.buf[-1][0] - self.buf[0][0] > self.window_s:
            self.buf.popleft()

    def refresh(self) -> None:
        if not self.buf or not self.isVisible():
            return
        t = np.fromiter((b[0] for b in self.buf), float, len(self.buf))
        v = np.stack([b[1] for b in self.buf])
        for k, c in enumerate(self.curves):
            c.setData(t, v[:, k])
        self.plots[0].setXRange(max(0.0, t[-1] - self.window_s), t[-1] + 0.02, padding=0)


__all__ = ["IOPlotsPanel"]
